#pragma once

#include "weight-cache.h"

namespace irodori {

struct CommandLine;

std::shared_ptr<const WeightCache> open_prepack(const Gguf & model, const Kernels & kernels, const CommandLine & options);

}  // namespace irodori
