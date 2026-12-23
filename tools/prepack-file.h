#pragma once

#if defined(__linux__) && defined(__x86_64__)
#include <array>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>

#include "kernels.h"

namespace irodori::prepack {

inline void check(bool ok) {
    if (!ok) throw std::runtime_error("unavailable prepack");
}

struct File {
    explicit File(int f) : fd(f) { check(f >= 0); }
    ~File();
    File(const File &) = delete;
    File & operator=(const File &) = delete;
    int fd;
};

using Digest = std::array<uint8_t, 32>;
using Bytes = std::vector<uint8_t>;

struct Store {
    Store(const Gguf & model, const Kernels & k, const Precisions & precision, const std::string & path, bool full, bool generate);
    bool matches(const Gguf & model, const Kernels & k) const;
    const Gguf & model;
    File dir;
    bool full, generate;
    std::string kernel;
    uint32_t mode;
    Bytes identity;
};

struct Entry {
    std::string name;
    DType type;
    size_t source;
    int64_t in, out, k;
    size_t rows = 0, length = 0, side = 0, offset = 0, span = 0;
};

struct Plan {
    explicit Plan(std::string group) : group(std::move(group)) {}
    void add(const Store & store, const Tensor & t, const std::string & suffix, int64_t in, int64_t out, int64_t k);
    void layout(const Store & store);
    std::string group, file;
    Bytes directory;
    std::vector<Entry> entries;
    size_t size = 0;
};

using Emit = std::function<void(const Packed &)>;
using Generate = std::function<void(const Emit &)>;

class Group {
public:
    Group(const Store & store, Plan plan, const Generate & generate);
    Packed load(size_t index) const;
    void load_decoder(const std::vector<Packed *> & dest) const;

private:
    Plan plan_;
    File file_;
    struct stat st_{};
};

}  // namespace irodori::prepack
#endif
