#pragma once

// A GGUF file of tensors alone, for the checks that need no model.

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct FixtureTensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<float> values;
};

inline void write_fixture(const std::string & path, const std::vector<FixtureTensor> & tensors) {
    std::string out = "GGUF";
    const auto put = [&](auto v) { out.append(reinterpret_cast<const char *>(&v), sizeof v); };
    const auto pad = [&] { out.append((32 - out.size() % 32) % 32, '\0'); };
    put((uint32_t) 3);
    put((int64_t) tensors.size());
    put((int64_t) 0);
    uint64_t offset = 0;
    for (const FixtureTensor & t : tensors) {
        put((uint64_t) t.name.size());
        out += t.name;
        put((uint32_t) t.ne.size());
        for (const int64_t n : t.ne) put(n);
        put((uint32_t) 0);  // F32
        put(offset);
        offset += (t.values.size() * sizeof(float) + 31) / 32 * 32;
    }
    pad();
    for (const FixtureTensor & t : tensors) {
        out.append(reinterpret_cast<const char *>(t.values.data()), t.values.size() * sizeof(float));
        pad();
    }
    std::ofstream f(path, std::ios::binary);
    if (!f || !f.write(out.data(), (std::streamsize) out.size())) throw std::runtime_error("cannot write " + path);
}
