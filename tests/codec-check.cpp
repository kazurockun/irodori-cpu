// Checks the codec decoder against the official implementation on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py: the final latent (dit_x's last step) in, each stage whose dump is there and the
// samples out. Then it times a decode without the checks. IRODORI_KERNELS=plain runs the plain kernels, IRODORI_PRECISION=bf16 or int8 that precision.
//
// usage: codec-check <model.gguf> [<dump dir>...]    Without dumps, check range decoding on a synthetic latent.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>

#include "bounds.h"
#include "codec.h"
#include "npy.h"

using namespace irodori;

namespace {

struct Diff {
    double snr_db, max_abs;
};

// `ours` is [T, C] time-major and `official` [C, T], as the dumps hold the stages, or both are flat when c is 1.
Diff compare(const std::vector<float> & ours, const std::vector<float> & official, int64_t t, int64_t c) {
    if (ours.size() != official.size()) throw std::runtime_error("the sizes differ");
    double signal = 0, noise = 0, max_abs = 0;
    for (int64_t n = 0; n < t; n++) {
        for (int64_t i = 0; i < c; i++) {
            const double r = official[(size_t) (i * t + n)], e = ours[(size_t) (n * c + i)] - r;
            signal += r * r;
            noise += e * e;
            max_abs = std::max(max_abs, std::fabs(e));
        }
    }
    return {noise == 0 ? INFINITY : 10 * std::log10(signal / noise), max_abs};
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void check_ranges(const Codec & codec) {
    const int r = codec.reach(), frames = 2 * r + 5;
    std::vector<float> latent((size_t) frames * codec.latent_dim());
    std::mt19937 rng(123);
    std::normal_distribution<float> noise;
    for (float & x : latent) x = noise(rng);
    const auto whole = codec.decode(latent);
    if (whole.size() != (size_t) frames * codec.hop()) throw std::runtime_error("wrong sample count");
    // The single frame in the middle needs both margins. The end ranges need the model's own padding.
    int first = 0;
    for (int end : {1, r + 2, r + 3, frames - 1, frames}) {
        const auto part = codec.decode_range(latent, first, end);
        if (part.size() != (size_t) (end - first) * codec.hop() ||
            std::memcmp(part.data(), whole.data() + first * codec.hop(), part.size() * sizeof(float))) {
            throw std::runtime_error("codec differs at frames [" + std::to_string(first) + ", " + std::to_string(end) + ")");
        }
        first = end;
    }
    std::printf("reach %d, %zu samples match byte for byte\n", r, whole.size());
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [<dump dir>...]\n", argv[0]);
        return 2;
    }
    try {
        const char * why = nullptr;
        const Kernels kernels = kernels_from_env(&why);
        std::printf("kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        const Gguf model(argv[1]);
        auto t0 = std::chrono::steady_clock::now();
        const Codec codec(model, kernels);
        std::printf("loaded the codec in %.2f s\n", seconds_since(t0));
        if (argc == 2) check_ranges(codec);
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Npy xs = read_npy(dir + "/dit_x.npy");
            if (xs.shape.size() != 3 || xs.shape[2] != codec.latent_dim()) throw std::runtime_error(dir + "/dit_x.npy is not [steps, S, latent]");
            const size_t n = (size_t) (xs.shape[1] * xs.shape[2]);
            const std::vector<float> latent(xs.data.end() - (ptrdiff_t) n, xs.data.end());
            std::printf("%s: %lld frames\n", dir.c_str(), (long long) xs.shape[1]);
            const std::vector<float> samples = codec.decode(latent, [&](const std::string & name, const float * x, int64_t t, int64_t c) {
                const std::string path = dir + "/" + name + ".npy";
                if (!std::filesystem::exists(path)) return;
                const Diff d = compare(std::vector<float>(x, x + t * c), read_npy(path).data, t, c);
                std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", name.c_str(), d.snr_db, d.max_abs);
            });
            const Diff d = compare(samples, read_npy(dir + "/wav.npy").data, (int64_t) samples.size(), 1);
            std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", "samples", d.snr_db, d.max_abs);
            // speech.cpp's decoder on the CPU in F32 reached 119 dB against these dumps (its irodori-codec-check).
            ok = ok && d.snr_db > bounds_for(kernels.precision, model).codec;
            t0 = std::chrono::steady_clock::now();
            codec.decode(latent);
            const double seconds = seconds_since(t0), audio = (double) samples.size() / codec.sample_rate();
            std::printf("  decoded %.2f s of audio in %.3f s: %.3f s per second of audio\n", audio, seconds, seconds / audio);
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
