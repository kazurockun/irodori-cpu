#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "http.h"
#include "options.h"

namespace irodori {

struct CommandLine {
    std::string model, text, out, voice, original_audio;
    std::map<std::string, std::string> voices;
    std::vector<std::pair<std::string, std::string>> flags;
    int threads = 0;
    int parallel = 1;  // syntheses at once (--parallel), each on threads() / parallel threads
    bool low_memory = false;
    bool parallel_pack = false;
    std::string prepack = "off", prepack_dir, prepack_verify = "fast";
    double linger = 0;  // seconds a low-memory synthesizer keeps its stages after a request (--linger)
    int idle_budget_mib = 0;  // Adaptive Low's idle RSS budget in MiB (--idle-budget-mib); implies low memory
    bool transpose_on_use = false;  // low memory's Q8_0 text and duration weights read in the file's blocks
    bool release_condition_projections = false;  // low memory's condition projections dropped before the sampling
    bool precompute_modulations = false;  // low memory's AdaLN modulations made before the DiT is built
    Precisions precision{Precision::Int8, Precision::Int8, Precision::F32};

    http::Config http;
    std::string second_model, voices_dir, key_file;
    std::map<std::string, std::string> aliases;
};

/** The request options among the command line's flags; `defaults` for those of every request of worker and serve. */
Values flag_values(const CommandLine & o, const Options & options, bool defaults);

/** Throws where the command line asks of `synth` what its model has not. */
void check_model_flags(const CommandLine & o, const Synthesizer & synth);

/** The threads each of `parallel` syntheses at once runs on: the run's threads shared among them, one at least. */
inline int lane_threads(int parallel) { return std::max(1, threads() / parallel); }
int run_server(CommandLine & o, const Kernels & kernels);

}  // namespace irodori
