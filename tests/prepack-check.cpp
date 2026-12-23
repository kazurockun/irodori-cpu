// The prepack's key tells models apart by every byte: two files of one size that differ in the middle alone, where a
// model file has its DiT and a hash of the ends does not look, take groups of their own, with fast and full alike.

#include "../tools/prepack-file.h"

#include <cstdio>

#if defined(__linux__) && defined(__x86_64__)
#include <filesystem>
#include <unistd.h>

#include "gguf-fixture.h"

using namespace irodori;
using namespace irodori::prepack;

int main() {
    const Precisions precision{Precision::Int8, Precision::Int8, Precision::F32};
    const Kernels set = select_kernels(precision);
    if (std::string(set.name).rfind("avx512", 0) != 0) {
        std::printf("skipped: the prepack takes the AVX-512 sets, not %s\n", set.name);
        return 0;
    }
    const Kernels k = kernels_at(set, Precision::Int8);
    int errors = 0;
    const auto expect = [&](bool ok, const char * what) {
        if (ok) return;
        errors++;
        std::fprintf(stderr, "wrong: %s\n", what);
    };
    const std::filesystem::path root = std::filesystem::temp_directory_path() / ("prepack-check-" + std::to_string(getpid()));
    try {
        std::filesystem::create_directory(root);
        std::filesystem::permissions(root, std::filesystem::perms::owner_all);
        const std::string name = "dit.blk.0.attn_q";
        // 2 MiB on each side of the weight.
        const std::vector<float> ends(512 << 10, 0.25f);
        std::vector<float> weight(64 * 48);
        for (size_t i = 0; i < weight.size(); i++) weight[i] = (float) (i % 13) - 6;
        const std::string a_path = root / "a.gguf", b_path = root / "b.gguf";
        write_fixture(a_path, {{"first", {(int64_t) ends.size()}, ends}, {name, {64, 48}, weight}, {"last", {(int64_t) ends.size()}, ends}});
        weight[1000] += 1;
        write_fixture(b_path, {{"first", {(int64_t) ends.size()}, ends}, {name, {64, 48}, weight}, {"last", {(int64_t) ends.size()}, ends}});
        const Gguf a(a_path), b(b_path);
        expect(a.file_size() == b.file_size(), "the two files differ in size");

        const auto plan = [&](const Store & store) {
            Plan p("dit");
            p.add(store, store.model.tensor(name), "", 64, 48, 1);
            p.layout(store);
            return p;
        };
        int generated = 0;
        const auto open = [&](const Store & store) {
            return Group(store, plan(store), [&](const Emit & emit) {
                generated++;
                const Tensor & t = store.model.tensor(name);
                Packed p;
                k.pack({t.type, t.data, 64, 48, 1}, Format::Int8, p);
                emit(p);
            });
        };
        const auto opens = [&](const Store & store) {
            try {
                open(store);
                return true;
            } catch (const std::exception &) {
                return false;
            }
        };
        std::string files[2];
        for (const bool full : {false, true}) {
            const std::string dir = root / (full ? "full" : "fast");
            std::filesystem::create_directory(dir);
            std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
            const Store a_auto(a, k, precision, dir, full, true), a_read(a, k, precision, dir, full, false);
            const Store b_auto(b, k, precision, dir, full, true), b_read(b, k, precision, dir, full, false);
            files[full] = plan(a_auto).file;
            expect(plan(a_auto).file == plan(a_read).file, "auto and read make different keys of one model");
            expect(plan(a_auto).file != plan(b_auto).file, "models that differ in the middle alone share a key");
            generated = 0;
            expect(!opens(a_read), "read opens a group nothing made");
            expect(opens(a_auto) && generated == 1, "auto does not make the group");
            expect(opens(a_read) && opens(a_auto) && generated == 1, "a group made is not read again");
            expect(!opens(b_read), "read gives one model the other's group");
            expect(opens(b_auto) && generated == 2 && opens(b_read), "auto does not make the other model's group");
        }
        expect(files[0] != files[1], "fast and full share a key");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        errors++;
    }
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
    std::printf("%s\n", errors ? "FAILED" : "ok");
    return errors ? 1 : 0;
}
#else
int main() { std::printf("skipped: the prepack is for Linux on x86-64\n"); }
#endif
