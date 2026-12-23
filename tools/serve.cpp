// The commands worker, say and serve.
//
//   irodori-cpu worker MODEL [--add-voice NAME=FILE]... [--low-memory] [--threads N] [--precision P[,PART=P]...] [request options]
//   irodori-cpu say MODEL --text TEXT -o OUT.wav [--voice FILE|none] [--original-audio FILE --original-text TEXT] [--low-memory]
//                   [--threads N] [--precision P] [request options]
//   irodori-cpu options MODEL [--json]
//
// The worker's protocol is in worker.cpp. The options are speech.cpp's, by its names
// (src/options.cpp lists them); given as flags in kebab-case (--cfg-scale-text 4) they are the default of every
// request. The voice files are those `speech voice` writes. --precision chooses what the DiT's and the codec's matrix
// products multiply, f32|bf16|int8, int8 by default, then each part set apart (src/kernels.h's Precisions). MODEL is a .gguf file or a model's name, fetched the first time (tools/models.h).
// `options` lists the options a request and the command line take, as the worker's `info` gives them. Messages about
// the run go to stderr.

#include <algorithm>
#include <charconv>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "error.h"
#include "models.h"
#include "serve.h"
#include "server.h"
#include "speaking.h"
#include "json.h"
#include "options.h"
#include "parallel.h"
#include "prepack.h"
#include "synthesizer.h"
#include "wav.h"
#include "worker.h"

namespace irodori {

namespace {

CommandLine parse(int argc, char ** argv) {
    const bool server = std::string(argv[1]) == "serve";
    if (argc < 3) throw std::runtime_error(server ? "usage: irodori-cpu serve MODEL [MODEL] [options]" : "usage: irodori-cpu worker|say|options MODEL [options]");
    CommandLine o;
    o.model = argv[2];
    int i = 3;
    if (server && i < argc && argv[i][0] != '-') o.second_model = argv[i++];
    for (; i < argc; i++) {
        std::string a = argv[i], inline_value;
        bool has_inline = false;
        if (const size_t eq = a.find('='); a.rfind("--", 0) == 0 && eq != std::string::npos) {
            inline_value = a.substr(eq + 1);
            a = a.substr(0, eq);
            has_inline = true;
        }
        auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (server && a == "--host") {
            o.http.host = value();
            if (o.http.host.empty()) throw std::runtime_error("--host needs an address");
        } else if (server && a == "--port") {
            const auto v = value();
            const auto result = std::from_chars(v.data(), v.data() + v.size(), o.http.port);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || o.http.port < 0 || o.http.port > 65535) {
                throw std::runtime_error("--port takes an integer from 0 to 65535");
            }
        } else if (server && a == "--cors-origin") {
            o.http.origins.push_back(value());
            if (o.http.origins.back().empty()) throw std::runtime_error("--cors-origin needs an origin");
        } else if (server && a == "--api-key-file") {
            o.key_file = value();
            if (o.key_file.empty()) throw std::runtime_error("--api-key-file needs a file");
        } else if (server && a == "--api-key") {
            throw std::runtime_error("use --api-key-file or IRODORI_CPU_API_KEY");
        } else if (server && a == "--voices-dir") {
            o.voices_dir = value();
            if (o.voices_dir.empty()) throw std::runtime_error("--voices-dir needs a directory");
        } else if (server && a == "--model-alias") {
            const auto v = value();
            const size_t eq = v.find('=');
            if (eq == v.npos || !eq || eq + 1 == v.size()) throw std::runtime_error("--model-alias takes NAME=MODEL");
            if (!o.aliases.emplace(v.substr(0, eq), v.substr(eq + 1)).second) throw std::runtime_error("duplicate model alias");
        } else if (a == "--add-voice") {
            const std::string v = value();
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) throw std::runtime_error("--add-voice takes NAME=FILE");
            o.voices[v.substr(0, eq)] = v.substr(eq + 1);
        } else if (a == "--low-memory") {
            if (has_inline) throw std::runtime_error("--low-memory takes no value");
            o.low_memory = true;
        } else if (a == "--parallel-pack" && std::string(argv[1]) != "options") {
            if (has_inline) throw std::runtime_error("--parallel-pack takes no value");
            o.parallel_pack = true;
        } else if (a == "--transpose-on-use") {
            if (has_inline) throw std::runtime_error("--transpose-on-use takes no value");
            o.transpose_on_use = true;
        } else if (a == "--release-condition-projections") {
            if (has_inline) throw std::runtime_error("--release-condition-projections takes no value");
            o.release_condition_projections = true;
        } else if (a == "--precompute-modulations") {
            if (has_inline) throw std::runtime_error("--precompute-modulations takes no value");
            o.precompute_modulations = true;
        } else if (a == "--prepack" && std::string(argv[1]) != "options") {
            o.prepack = value();
            if (o.prepack != "off" && o.prepack != "read" && o.prepack != "auto")
                throw std::runtime_error("--prepack takes off, read or auto");
        } else if (a == "--prepack-verify" && std::string(argv[1]) != "options") {
            o.prepack_verify = value();
            if (o.prepack_verify != "fast" && o.prepack_verify != "full")
                throw std::runtime_error("--prepack-verify takes fast or full");
        } else if (a == "--prepack-dir" && std::string(argv[1]) != "options") {
            o.prepack_dir = value();
            if (o.prepack_dir.empty()) throw std::runtime_error("--prepack-dir needs a directory");
        } else if (a == "--linger") {
            const std::string v = value();
            char * end = nullptr;
            o.linger = std::strtod(v.c_str(), &end);
            if (v.empty() || *end || !(o.linger >= 0 && o.linger <= 86400)) throw std::runtime_error("--linger takes seconds from 0 to 86400");
        } else if (a == "--idle-budget-mib") {
            const std::string v = value();
            const auto result = std::from_chars(v.data(), v.data() + v.size(), o.idle_budget_mib);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || o.idle_budget_mib < 1 || o.idle_budget_mib > 65536) {
                throw std::runtime_error("--idle-budget-mib takes an integer from 1 to 65536");
            }
            o.low_memory = true;  // an idle budget is low memory with a retained share
        } else if (a == "--threads") {
            o.threads = std::stoi(value());
        } else if (a == "--parallel" && std::string(argv[1]) != "say") {
            const std::string v = value();
            const auto result = std::from_chars(v.data(), v.data() + v.size(), o.parallel);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || o.parallel < 1 || o.parallel > 256) {
                throw std::runtime_error("--parallel takes an integer from 1 to 256");
            }
        } else if (a == "--precision") {
            o.precision = parse_precisions(value());
        } else if (!server && a == "--text") {
            o.text = value();
        } else if (!server && a == "-o") {
            o.out = value();
        } else if (a == "--voice" && std::string(argv[1]) == "say") {
            o.voice = value();
        } else if (a == "--original-audio" && std::string(argv[1]) == "say") {
            o.original_audio = value();
            if (o.original_audio.empty()) throw std::runtime_error("--original-audio needs a WAVE file");
        } else if (a.rfind("--", 0) == 0) {
            std::string name = a.substr(2);
            std::replace(name.begin(), name.end(), '-', '_');
            // A boolean flag alone means true; whether it is a boolean is known once the model is read.
            const bool next_is_value = has_inline || (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0);
            o.flags.push_back({name, next_is_value ? value() : ""});
        } else {
            throw std::runtime_error("unknown argument " + a);
        }
    }
    if (o.prepack != "off") {
        if (!o.low_memory) throw std::runtime_error("--prepack needs --low-memory or --idle-budget-mib");
        if (o.prepack_dir.empty()) {
            if (const char * dir = std::getenv("IRODORI_PREPACK_DIR")) o.prepack_dir = dir;
        }
        if (o.prepack_dir.empty() || o.prepack_dir.front() != '/')
            throw std::runtime_error("--prepack needs an absolute --prepack-dir or IRODORI_PREPACK_DIR");
    }
    if (o.idle_budget_mib > 0 && o.parallel > 1) {
        throw std::runtime_error("--idle-budget-mib keeps one synthesizer's retained share; run with --parallel 1");
    }
    if (o.transpose_on_use && !o.low_memory) {
        throw std::runtime_error("--transpose-on-use changes how --low-memory builds its text and duration stages; give --low-memory or --idle-budget-mib too");
    }
    for (const auto & [set, name] : {std::pair<bool, const char *>{o.release_condition_projections, "--release-condition-projections"},
                                     {o.precompute_modulations, "--precompute-modulations"}}) {
        if (set && !o.low_memory) {
            throw std::runtime_error(std::string(name) + " changes how --low-memory builds the DiT; give --low-memory or --idle-budget-mib too, or leave it out");
        }
    }
    if (o.idle_budget_mib > 0 && !o.second_model.empty()) {
        throw std::runtime_error("--idle-budget-mib is each model's own, so two models would keep twice that; serve one model with it");
    }
    if (o.linger > 0 && !o.low_memory) {
        throw std::runtime_error("--linger keeps the stages that --low-memory builds for each request; give --low-memory too, or leave out --linger");
    }
    return o;
}

}  // namespace

void check_model_flags(const CommandLine & o, const Synthesizer & synth) {
    if (o.precompute_modulations && synth.guided()) {
        throw std::runtime_error("--precompute-modulations makes the modulations of a MeanFlow or PDD model's own steps, which v5-Small does not keep; leave it out");
    }
}

Values flag_values(const CommandLine & o, const Options & options, bool defaults) {
    Values values;
    for (const auto & [name, text] : o.flags) {
        if (!options.known(name)) throw std::runtime_error("no option --" + name);
        // A request's original_text goes with the speech it continues, which only that request gives.
        if (defaults && name == "original_text") throw std::runtime_error("--original-text is the words of one request's speech; give it in the request");
        const JsonScalar v = text.empty() && options.boolean(name) ? JsonScalar(true) : options.parse(name, text);
        options.check(name, v);
        values[name] = v;
    }
    return values;
}

namespace {

/** The command line's options after the requests', with the precision's parts. */
std::string command_line_json() {
    const Precisions run = CommandLine{}.precision;
    const std::string all = "[\"f32\",\"bf16\",\"int8\"]";
    const auto part = [&](const char * name, Precision p, const std::string & choices) {
        return std::string("{\"name\":\"") + name + "\",\"default\":\"" + precision_name(p) + "\",\"choices\":" + choices + "}";
    };
    return "[{\"name\":\"threads\",\"type\":\"int\",\"default\":" + std::to_string(threads()) + ",\"minimum\":1}," +
           "{\"name\":\"precision\",\"type\":\"string\",\"default\":" + json_string(precisions_name(run)) + ",\"choices\":" + all +
           ",\"parts\":[" + part("dit", run.dit, all) + "," + part("codec", run.codec, all) + "," +
           part("attention", run.attention, "[\"f32\",\"bf16\"]") + "]}," +
           "{\"name\":\"low_memory\",\"type\":\"bool\",\"default\":false},{\"name\":\"linger\",\"type\":\"float\",\"default\":0,\"minimum\":0}," +
           "{\"name\":\"add_voice\",\"type\":\"string\"}]";
}

int options_command(const CommandLine & o, const Options & options, const std::string & name) {
    bool as_json = false;
    for (const auto & [name, value] : o.flags) {
        if (name != "json" || !value.empty()) throw std::runtime_error("options takes MODEL and --json alone, not --" + name);
        as_json = true;
    }
    if (as_json) {
        std::printf("{\"model\":%s,\"options\":%s,\"command_line\":%s}\n", json_string(name).c_str(), options.json().c_str(),
                    command_line_json().c_str());
        return 0;
    }
    std::printf("%s takes these options in a request, and in worker and say as --name, with - for _:\n", name.c_str());
    for (const Options::Listed & l : options.list()) {
        std::string range;
        if (!l.choices.empty()) {
            for (size_t i = 0; i < l.choices.size(); i++) range += (i ? ", " : "") + l.choices[i];
        } else {
            // The table bounds a positive float by FLT_MIN and an unbounded one by FLT_MAX, which read better as words.
            const auto is = [](const std::string & bound, float v) { return !bound.empty() && (float) std::strtod(bound.c_str(), nullptr) == v; };
            const std::string least = is(l.minimum, FLT_MIN) ? "" : is(l.minimum, -FLT_MAX) ? "" : l.minimum;
            const std::string most = is(l.maximum, FLT_MAX) ? "" : l.maximum;
            const bool above = l.exclusive_minimum || is(l.minimum, FLT_MIN);
            if (!least.empty() && !most.empty()) range = least + " to " + most;
            else if (!most.empty()) range = "up to " + most;
            else if (above) range = "above " + (least.empty() ? std::string("0") : least);
            else if (!least.empty()) range = least + " or more";
        }
        std::printf("  %-26s %-6s %-14s %s\n", l.name.c_str(), l.type.c_str(), l.default_value.c_str(), range.c_str());
    }
    const Precisions run = CommandLine{}.precision;
    std::printf("and these on the command line:\n"
                "  --threads N                %d (%s)\n"
                "  --precision P[,PART=P]...  %s; P is f32, bf16 or int8, a PART dit, codec or attention (f32 or bf16)\n"
                "  --low-memory               builds each stage when it runs and frees it after\n"
                "  --linger SECONDS           with --low-memory, keeps the stages built for that long after a request\n"
                "  --idle-budget-mib MIB      Adaptive Low: keeps the most useful packed weights between requests, up to\n"
                "                             an idle RSS budget of MIB (implies --low-memory; --parallel 1)\n"
                "  --transpose-on-use         with --low-memory, reads the text and duration stages' Q8_0 weights in the\n"
                "                             file's blocks, transposed as they multiply, instead of packing them (AVX-512)\n"
                "  --release-condition-projections\n"
                "                             with --low-memory, drops the conditions' projections before the sampling\n"
                "  --precompute-modulations   with --low-memory, makes the AdaLN modulations before the DiT is built\n"
                "                             (MeanFlow and PDD)\n"
                "  --parallel-pack            parallelizes CodecConv spectral and upsample weight packing across bins/products\n"
                "  --add-voice NAME=FILE      a voice file the worker and serve take by NAME\n",
                threads(), threads_reason().c_str(), precisions_name(run).c_str());
    return 0;
}

int say_command(const CommandLine & o, Synthesizer & synth, const Options & options) {
    if (o.text.empty() || o.out.empty()) throw std::runtime_error("say needs --text and -o");
    const bool none = o.voice.empty() || o.voice == "none";
    const Voice voice = none ? Voice{} : synth.load_voice(o.voice);
    synth.release_speaker_encoder();
    Request r = options.request(o.text, flag_values(o, options, false), 0);
    if (!o.original_audio.empty()) {
        const Wav wav = read_wav(o.original_audio);
        auto preceding = std::make_shared<Preceding>();
        preceding->samples = wav.mono();
        preceding->sample_rate = wav.sample_rate;
        r.preceding = std::move(preceding);
    }
    std::vector<float> samples;
    const Spoken spoken = speak_text(synth, r, o.text, voice, none, Split::Refused,
                                     [&](const float * s, int64_t n) { samples.insert(samples.end(), s, s + n); });
    const Synthesizer::Result & result = spoken.totals;
    write_wav(o.out, samples, synth.sample_rate());
    const double seconds = (double) samples.size() / synth.sample_rate();
    const double total = result.text_seconds + result.sampling_seconds + result.codec_seconds;
    // The text's seconds are all before the sampling, of which a continuation's audio takes its own.
    const double history = result.stages.seconds[(int) Stage::History];
    char encoded[48] = "";
    if (r.preceding) std::snprintf(encoded, sizeof encoded, ", history %.3f s", history);
    std::fprintf(stderr, "%.2f s of speech, %d frames, %lld tokens: text %.3f s%s, sampling %.3f s, codec %.3f s, RTFx %.2f\n", seconds, result.frames,
                 (long long) result.tokens, result.text_seconds - history, encoded, result.sampling_seconds, result.codec_seconds, seconds / total);
    return 0;
}

}  // namespace

int serve(int argc, char ** argv) {
    const std::string command = argv[1];
    try {
        CommandLine o = parse(argc, argv);
        // Before the threads start, so that they share one arena that gives its freed memory back.
        if (o.low_memory) configure_low_memory_allocator();
        if (o.threads > 0) set_threads(o.threads);
        set_transpose_on_use(o.transpose_on_use);
        set_release_condition_projections(o.release_condition_projections);
        set_precompute_modulations(o.precompute_modulations);
        const char * why = nullptr;
        const Kernels kernels = select_kernels(o.precision, &why);
        const std::string lanes =
            o.parallel > 1 ? ", " + std::to_string(o.parallel) + " syntheses at once on " + std::to_string(lane_threads(o.parallel)) + " threads each" : "";
        if (command != "options") {
            // Where the set does not take a Q8_0 weight in the file's blocks, --transpose-on-use packs as without it.
            const char * transposing = !o.transpose_on_use ? "" : kernels.transposes_q8 ? ", transpose-on-use" : ", transpose-on-use (not on this set: packed)";
            std::fprintf(stderr, "kernels: %s (%s), %s, %d threads (%s)%s%s%s%s\n", kernels.name, why, precisions_name(o.precision).c_str(), threads(),
                         threads_reason().c_str(), lanes.c_str(), o.low_memory ? ", low-memory" : "", transposing,
                         o.parallel_pack ? ", parallel-pack" : "");
        }
        if (command == "serve") return run_server(o, kernels);
        const Gguf model(model_file(o.model));
        if (command == "options") {
            // A low-memory synthesizer packs nothing; the options need only the file's keys.
            const Synthesizer synth(model, kernels, o.precision, true);
            return options_command(o, Options(model, synth), info_name(model, synth));
        }
        Synthesizer synth(model, kernels, o.precision, o.low_memory, open_prepack(model, kernels, o), o.parallel_pack);
        check_model_flags(o, synth);
        synth.set_linger(o.linger);
        if (o.idle_budget_mib > 0) synth.set_idle_budget(o.idle_budget_mib);
        const Options options(model, synth);
        return command == "worker" ? worker(o, synth, options, model) : say_command(o, synth, options);
    } catch (const std::exception & e) {
        const RequestError * request = dynamic_cast<const RequestError *>(&e);
        if (command == "worker") {
            write_line("{\"type\":\"fatal\",\"error\":{\"code\":\"" + (request ? request->code : std::string("model_file")) + "\",\"option\":" +
                (request ? json_string(request->option) : std::string("null")) + ",\"message\":" + json_string(e.what()) + "}}");
        } else {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
        return 1;
    }
}

}  // namespace irodori
