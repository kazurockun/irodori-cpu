#pragma once

#include <map>
#include <utility>

#include "codec-conv.h"

namespace irodori {

class WeightCache {
public:
    using Convolutions = std::vector<std::pair<std::string, CodecConv::Use>>;
    virtual ~WeightCache() = default;
    // Publish only a complete layer or decoder. A miss leaves the destination untouched.
    virtual bool load(const Gguf & model, const Kernels & kernels, const Tensor & w, Format format, Packed & p) const noexcept = 0;
    virtual bool load_decoder(const Gguf & model, const Kernels & kernels, const std::string & decoder,
                              const Convolutions & layers, std::map<std::string, CodecConv> & dest) const noexcept = 0;
};

}  // namespace irodori
