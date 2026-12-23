#include "prepack-file.h"

#if defined(__linux__) && defined(__x86_64__)
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <nmmintrin.h>

#include "numeric.h"
#include "sha256.h"
#include "version.h"

namespace irodori::prepack {

File::~File() { close(fd); }

namespace {

constexpr size_t page = 4096, header = 256, record = 128, chunk = 1 << 20;
constexpr size_t limit = size_t(2) << 30;
constexpr uint32_t schema = 2, pack_version = 2;
// How the model and the executable are told apart, in every group's key. The first (values 0 and 1) hashed only the
// ends of both with fast, which hold no weight of the DiT in the PDD2 Q8_0 file, so a model whose DiT alone differed
// took the other's groups (2026-12-22). A group made under it is never opened again.
constexpr uint32_t identity_scheme = 2;
static_assert(kBlock == 32 && sizeof(float) == 4 && sizeof(off_t) >= 8);

int open_directory(const std::string & path) {
    check(!path.empty() && path.front() == '/');
    constexpr int flags = O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    File parent(open("/", O_PATH | flags));
    for (size_t i = 1; i < path.size();) {
        const size_t end = path.find('/', i);
        const auto name = path.substr(i, end - i);
        if (!name.empty()) {
            check(name != "." && name != "..");
            File child(openat(parent.fd, name.c_str(), O_PATH | flags));
            std::swap(parent.fd, child.fd);
        }
        if (end == path.npos) break;
        i = end + 1;
    }
    return openat(parent.fd, ".", O_RDONLY | flags);
}

struct stat info(int fd) {
    struct stat st{};
    check(fstat(fd, &st) == 0);
    return st;
}

void read_at(int fd, size_t pos, void * dst, size_t size) {
    auto * p = static_cast<uint8_t *>(dst);
    while (size) {
        const ssize_t n = pread(fd, p, size, pos);
        if (n < 0 && errno == EINTR) continue;
        check(n > 0);
        p += n;
        pos += n;
        size -= n;
    }
}

void write_at(int fd, size_t pos, const void * src, size_t size) {
    const auto * p = static_cast<const uint8_t *>(src);
    while (size) {
        const ssize_t n = pwrite(fd, p, size, pos);
        if (n < 0 && errno == EINTR) continue;
        check(n > 0);
        p += n;
        pos += n;
        size -= n;
    }
}

Digest hash_file(int fd, size_t size) {
    Bytes buffer(chunk);
    Sha256 sha;
    for (size_t at = 0; at < size; at += chunk) {
        const size_t n = std::min(chunk, size - at);
        read_at(fd, at, buffer.data(), n);
        sha.update(buffer.data(), n);
    }
    return sha.digest();
}

Digest hash_model(const Gguf & model) {
    Sha256 sha;
    for (size_t at = 0; at < model.file_size(); at += chunk) {
        const auto * p = model.file_data() + at;
        const size_t n = std::min(chunk, model.file_size() - at);
        sha.update(p, n);
        check(madvise(const_cast<uint8_t *>(p), n, MADV_DONTNEED) == 0);
    }
    return sha.digest();
}

uint32_t fp_mode() { return _mm_getcsr() & 0xe040u; }  // rounding, FTZ and DAZ

size_t align_up(size_t n, size_t unit) { return (n + unit - 1) / unit * unit; }

// Little-endian x86-64 only. Never deserialize a C++ object or follow an offset supplied by the file.
void put(Bytes & b, size_t at, uint64_t v, size_t n = 4) {
    for (size_t i = 0; i < n; ++i) b.at(at + i) = uint8_t(v >> (8 * i));
}

void label(Bytes & b, size_t at, size_t width, const std::string & s) {
    check(s.size() < width && s.find('\0') == s.npos);
    std::memcpy(b.data() + at, s.data(), s.size());
}

// Fast checks every byte of a packed group too, by CRC32C where full takes SHA-256. The model and the executable are
// hashed whole by both.
__attribute__((target("sse4.2")))
Digest crc_file(int fd, size_t size) {
    check(size % 8 == 0);
    std::vector<uint64_t> buffer(chunk / 8);
    uint64_t crc = 0xffffffffu;
    for (size_t at = 0; at < size; at += chunk) {
        const size_t n = std::min(chunk, size - at);
        read_at(fd, at, buffer.data(), n);
        for (size_t i = 0; i < n / 8; ++i) crc = _mm_crc32_u64(crc, buffer[i]);
    }
    Digest digest{};
    const uint32_t value = ~uint32_t(crc);
    std::memcpy(digest.data(), &value, sizeof(value));
    return digest;
}

Digest checksum(int fd, size_t end, bool full) {
    return full ? hash_file(fd, end) : crc_file(fd, end);
}

}  // namespace

Store::Store(const Gguf & m, const Kernels & k, const Precisions & precision, const std::string & path, bool full, bool generate)
    : model(m), dir(open_directory(path)), full(full), generate(generate), kernel(k.name), mode(fp_mode()), identity(header) {
    const auto dir_stat = info(dir.fd);
    check(dir_stat.st_uid == geteuid() && (dir_stat.st_mode & 0777) == 0700);
    check(sysconf(_SC_PAGESIZE) == long(page) && (full || __builtin_cpu_supports("sse4.2")));
    check(kernel == "avx512" || kernel == "avx512-vnni" || kernel == "avx512-skx");
    check(precision.dit == k.precision && (precision.dit == Precision::Int8 || precision.codec == Precision::Int8));
    Bytes & b = identity;
    label(b, 0, 8, "IRPK002");
    put(b, 8, schema);
    put(b, 12, pack_version);
    put(b, 20, record);
    put(b, 24, page);
    put(b, 28, header);
    put(b, 32, model.file_size(), 8);
    const File exe(open("/proc/self/exe", O_RDONLY | O_CLOEXEC));
    const auto st = info(exe.fd);
    check(S_ISREG(st.st_mode) && st.st_size > 0 && size_t(st.st_size) <= limit);
    const auto build = hash_file(exe.fd, st.st_size);
    const auto model_id = hash_model(model);
    std::memcpy(b.data() + 48, model_id.data(), 32);
    std::memcpy(b.data() + 80, build.data(), 32);
    label(b, 112, 16, kernel);
    label(b, 128, 32, precisions_name(precision));
    label(b, 160, 32, IRODORI_CPU_VERSION);
    put(b, 192, mode);
    put(b, 196, identity_scheme << 1 | (full ? 1 : 0));  // and the checksum of the groups: 0 CRC32C, 1 SHA-256
}

bool Store::matches(const Gguf & m, const Kernels & k) const {
    return &m == &model && k.precision == Precision::Int8 && kernel == k.name && mode == fp_mode();
}

void Plan::add(const Store & store, const Tensor & t, const std::string & suffix, int64_t in, int64_t out, int64_t k) {
    check(in > 0 && in <= 32768 && out > 0 && out <= 32768 && k > 0 && k <= 256);
    check(entries.size() < 4096 && format_for(Precision::Int8, t.type, t.name) == Format::Int8);
    const size_t source = static_cast<const uint8_t *>(t.data) - store.model.file_data();
    check(source <= store.model.file_size() && t.bytes <= store.model.file_size() - source);
    entries.push_back({t.name + suffix, t.type, source, in, out, k});
}

void Plan::layout(const Store & store) {
    check(!entries.empty());
    directory = store.identity;
    Bytes & b = directory;
    b.resize(header + record * entries.size());
    size_t side = b.size();
    for (Entry & e : entries) {
        e.rows = e.k * align_up(e.out, 48);
        e.length = e.rows * align_up(e.in, kBlock);
        e.span = align_up(e.length, page);
        e.side = side;
        side += 8 * e.rows;
    }
    size = align_up(side, page);
    size_t at = header;
    for (Entry & e : entries) {
        check(size <= limit && e.span <= limit - size);
        e.offset = size;
        size += e.span;
        label(b, at, 64, e.name);
        put(b, at + 64, uint32_t(e.type));
        put(b, at + 68, 1);  // wire format 1 = int8, 48 columns, 32-input blocks
        put(b, at + 72, e.in);
        put(b, at + 76, e.out);
        put(b, at + 80, e.k);
        put(b, at + 84, e.rows);
        put(b, at + 88, e.offset, 8);
        put(b, at + 96, e.length, 8);
        put(b, at + 104, e.side, 8);
        put(b, at + 112, e.span, 8);
        put(b, at + 120, e.source, 8);
        at += record;
    }
    size += Digest{}.size();
    put(b, 16, entries.size());
    put(b, 40, size, 8);
    label(b, 200, 56, group);
    Sha256 key;
    key.update(b.data(), b.size());
    file = key.hex() + ".ird";
}

namespace {

void build(int dir, const Plan & plan, bool full, const Generate & generate) {
    // Store's directory fd lives across lazy opens. Take the lock on a fresh
    // description so even an exception releases it before another group builds.
    const File lock(openat(dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    check(flock(lock.fd, LOCK_EX | LOCK_NB) == 0);
    struct stat st{};
    if (fstatat(dir, plan.file.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) return;
    check(errno == ENOENT);
    const std::string tmp = plan.file + ".tmp." + std::to_string(getpid());
    const File out(openat(dir, tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
    try {
        check(ftruncate(out.fd, plan.size) == 0);
        write_at(out.fd, 0, plan.directory.data(), plan.directory.size());
        size_t index = 0;
        generate([&](const Packed & p) {
            const Entry & e = plan.entries.at(index++);
            check(p.format == Format::Int8 && p.in == e.in && p.out == e.out && p.k == e.k);
            check(p.store && p.values == p.store.get() && p.store.get_deleter().bytes == e.length);
            check(p.scales.size() == e.rows && p.sums.size() == e.rows);
            write_at(out.fd, e.side, p.scales.data(), 4 * e.rows);
            write_at(out.fd, e.side + 4 * e.rows, p.sums.data(), 4 * e.rows);
            write_at(out.fd, e.offset, p.values, e.length);
        });
        check(index == plan.entries.size());
        const size_t end = plan.size - Digest{}.size();
        const Digest digest = checksum(out.fd, end, full);
        write_at(out.fd, end, digest.data(), digest.size());
        check(fchmod(out.fd, 0400) == 0 && fsync(out.fd) == 0);
        check(renameat(dir, tmp.c_str(), dir, plan.file.c_str()) == 0);
    } catch (...) {
        unlinkat(dir, tmp.c_str(), 0);
        throw;
    }
    check(fsync(dir) == 0);
}

bool same(const struct stat & a, const struct stat & b) {
    return a.st_size == b.st_size && a.st_dev == b.st_dev && a.st_ino == b.st_ino &&
           a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
           a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

int open_group(const Store & store, const Plan & plan, const Generate & generate) {
    struct stat found{};
    const int dir = store.dir.fd;
    if (fstatat(dir, plan.file.c_str(), &found, AT_SYMLINK_NOFOLLOW) != 0) {
        check(errno == ENOENT && store.generate);
        build(dir, plan, store.full, generate);
    } else {
        check(S_ISREG(found.st_mode));
    }
    return openat(dir, plan.file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
}

std::shared_ptr<const void> map_values(int fd, size_t offset, size_t span) {
    void * base = mmap(nullptr, span, PROT_READ, MAP_PRIVATE, fd, offset);
    check(base != MAP_FAILED);
    return std::shared_ptr<const void>(base, [span](void * ptr) noexcept {
        madvise(ptr, span, MADV_DONTNEED);
        munmap(ptr, span);
    });
}

Packed packed(const Entry & e, const uint8_t * side, const std::shared_ptr<const void> & owner, size_t offset) {
    check(bool(owner));
    Packed p;
    p.format = Format::Int8;
    p.in = e.in;
    p.out = e.out;
    p.k = e.k;
    p.scales.resize(e.rows);
    p.sums.resize(e.rows);
    std::memcpy(p.scales.data(), side, 4 * e.rows);
    std::memcpy(p.sums.data(), side + 4 * e.rows, 4 * e.rows);
    p.mapping = owner;
    p.values = static_cast<const uint8_t *>(owner.get()) + offset;
    p.mapped_bytes = e.span;
    return p;
}

}  // namespace

Group::Group(const Store & store, Plan plan, const Generate & generate)
    : plan_(std::move(plan)), file_(open_group(store, plan_, generate)) {
    check(flock(file_.fd, LOCK_SH | LOCK_NB) == 0);
    st_ = info(file_.fd);
    check(S_ISREG(st_.st_mode) && st_.st_uid == geteuid() && st_.st_nlink == 1 && (st_.st_mode & 07777) == 0400);
    check(st_.st_size == off_t(plan_.size));
    Bytes b(plan_.directory.size());
    read_at(file_.fd, 0, b.data(), b.size());
    check(b == plan_.directory);
    Digest saved{};
    const size_t end = plan_.size - saved.size();
    read_at(file_.fd, end, saved.data(), saved.size());
    check(saved == checksum(file_.fd, end, store.full));
    check(same(st_, info(file_.fd)));
    std::fprintf(stderr, "prepack: verified %s %s (%zu entries, %zu bytes)\n",
                 plan_.group.c_str(), plan_.file.c_str(), plan_.entries.size(), plan_.size);
}

Packed Group::load(size_t index) const {
    check(same(st_, info(file_.fd)));
    const Entry & e = plan_.entries.at(index);
    Bytes side(8 * e.rows);
    read_at(file_.fd, e.side, side.data(), side.size());
    auto p = packed(e, side.data(), map_values(file_.fd, e.offset, e.span), 0);
    check(same(st_, info(file_.fd)));
    return p;
}

void Group::load_decoder(const std::vector<Packed *> & dest) const {
    // Decoders are evicted whole. One mapping covers all bins, products and taps.
    check(dest.size() == plan_.entries.size() && same(st_, info(file_.fd)));
    const Entry & first = plan_.entries.front();
    Bytes side(first.offset - first.side);
    read_at(file_.fd, first.side, side.data(), side.size());
    const auto owner = map_values(file_.fd, first.offset, plan_.size - Digest{}.size() - first.offset);
    for (size_t i = 0; i < dest.size(); ++i) {
        const Entry & e = plan_.entries[i];
        Packed & p = *dest[i];
        check(p.format == Format::Int8 && p.in == e.in && p.out == e.out && p.k == e.k);
        p = packed(e, side.data() + (e.side - first.side), owner, e.offset - first.offset);
    }
    check(same(st_, info(file_.fd)));
}

}  // namespace irodori::prepack
#endif
