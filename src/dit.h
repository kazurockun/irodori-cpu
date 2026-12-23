#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "linear.h"

namespace irodori {

enum class Flow { Rf, MeanFlow, Pdd };
Flow flow_of(const Gguf & model);
Tensor pdd_head(Tensor tensor, int steps, int i);

/**
 * What a sentence's DiT attends to besides the latent, rows of states: the text [T, 512]; v5's text without its tags,
 * for the guidance's branch that leaves them out; the speaker [R, 768] and the noise that takes its place in a branch of
 * the guidance in noise mode; the voice caption and the style [C, 512]; and a continuation's speech before it, the
 * prefix encoder's states [P, 768] of its patches of `prefix_patch` frames, whose last frame the latent's first follows
 * at `target_start`. A request without one has none of its rows.
 */
struct Conditions {
    std::vector<float> text, untagged, speaker, speaker_noise, caption, style, prefix;
    int64_t text_tokens = 0, untagged_tokens = 0, speaker_tokens = 0, caption_tokens = 0, style_tokens = 0, prefix_tokens = 0;
    int64_t prefix_patch = 0, target_start = 0;
};

/**
 * What one latent of the DiT's batch attends to besides itself. RF's guidance runs the latent again without the text,
 * with the text without its tags, without the speaker or with noise in its place, without the caption or without the
 * style; a branch leaves a condition out by not attending to its keys, as the runtime's masks make it.
 */
struct Branch {
    enum class Speaker { Kept, Left, Noise };
    bool text = true;
    bool tags = true;
    Speaker speaker = Speaker::Kept;
    bool caption = true;
    bool style = true;
};

/** The factor of the speaker's keys and values in the first `layers` blocks, as the runtime's speaker_kv_scale applies it. */
struct SpeakerScale {
    float factor = 1;
    int layers = 0;
};

/**
 * Irodori-TTS v5's DiT: the velocity of the latent at time t for each branch of a step's batch.
 */
class Dit {
public:
    /** Per block, at one time: the attention's and the FFN's shift, scale and tanh'd gate, [dim] each. */
    struct Modulation {
        std::vector<float> attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate;
    };
    /** The modulations of each time (t, delta) a step has visited. */
    using Modulations = std::map<std::pair<float, float>, std::vector<Modulation>>;

    /**
     * With `cache`, which outlives it, the DiT keeps its modulations there rather than in itself, and packs the
     * weights that make them (the time MLP and each block's AdaLN) only when a time is not in it, for as long as
     * release_modulation() leaves them: a low-memory synthesizer's DiT, built again for each request, then packs them
     * once for the schedule a PDD or MeanFlow model always takes (a tenth of v5's DiT).
     */
    /**
     * With `lazy_conditions`, the speaker, caption and style projections are packed by the first prepare() that
     * has those rows, not by the constructor: a low-memory DiT built for each request then packs none of the
     * conditions the request lacks (caption and style together were 41.4 MiB of every pack). The caller must not
     * share the DiT between threads that prepare at once; a resident DiT packs everything as before.
     */
    /**
     * With `adopt`, the DiT starts from those packed layers (the idle budget's retained subset) and packs the rest;
     * linears() then gives them all back. The caller must not use `adopt` beside it.
     */
    Dit(const Gguf & model, const Kernels & kernels, Modulations * cache = nullptr, bool lazy_conditions = false,
        Linears * adopt = nullptr, const std::shared_ptr<const WeightCache> & prepack = {});

    /** Its packed layers, for the idle budget to retain a subset of once the DiT itself goes. */
    Linears & linears() { return linears_; }
    const Linears & linears() const { return linears_; }

    bool meanflow() const { return flow_ == Flow::MeanFlow; }
    bool guided() const { return flow_ == Flow::Rf; }

    struct Step {
        float t, delta;  // Only MeanFlow conditions on the interval delta.
        int index = 0;   // Only PDD has an output head per step.
    };

    /**
     * A sentence's keys and values of each condition in every block, which no step changes, and the frame the latent
     * starts at. The first continuation loads the projections of the prefix.
     */
    struct Prepared {
        enum Section { Text, Untagged, Speaker, SpeakerNoise, Caption, Style, Prefix, Sections };
        struct Block {
            std::vector<float> k[Sections], v[Sections];  // [tokens, dim] each
        };
        int64_t tokens[Sections] = {};
        int64_t target_start = 0;
        std::vector<Block> blocks;
    };
    /**
     * With `speaker_kv`, a Prepared whose speaker keys and values an earlier prepare() of the same voice made,
     * those are taken as they are and the speaker's projections are neither packed nor applied.
     */
    Prepared prepare(const Conditions & c, const Prepared * speaker_kv = nullptr);

    /** Called with each block's output [branches * S, dim], for checks. */
    using Block = std::function<void(int block, const std::vector<float> & x)>;

    /**
     * The velocity [branches * S, 32] of x[S, 32] for each of `branches`, with the speaker's keys and values, or the
     * noise's in their place, scaled by `scale`.
     */
    std::vector<float> velocity(const std::vector<float> & x, int64_t frames, Step step, const Prepared & p,
                                const std::vector<Branch> & branches, const SpeakerScale & scale = {}, const Block & block = nullptr);

    /** The time condition, [3 * dim], for checks. */
    std::vector<float> condition(float t, float delta) const;

    /** Frees the weights packed for the modulations of a DiT with a cache; they are packed again on a time it lacks. */
    void release_modulation() { if (cache_) mod_.reset(); }

    /**
     * The modulations of each step of the schedule `times` (steps + 1 times, as Sampler::schedule gives them), made now
     * and kept, the weights that made them then freed where the DiT has a cache: a worker's warm, so that the request
     * after it packs no AdaLN weights beside the decoder it holds.
     */
    void prepare_modulations(const std::vector<float> & times);

    /** Drops the condition projections (text/speaker/caption/style K/V weights) prepare() alone uses, so they
     * do not sit beside the sampling buffers; a later prepare() packs them again. PCM is unchanged. */
    void release_condition_projections();

    /** Fills `cache` with the schedule's modulations using only the AdaLN weights, before any DiT exists:
     * the first request then never packs them beside the DiT (the warmup VmHWM spike). */
    static void precompute_modulations(const Gguf & model, const Kernels & kernels, Modulations & cache,
                                       const std::vector<float> & times);

    int64_t dim() const { return dim_; }

private:
    const std::vector<Modulation> & modulation(float t, float delta);
    /** Adds the time MLP and the AdaLN layers to `linears`. */
    void add_modulation(Linears & linears) const;
    /** The linears that hold the time MLP and the AdaLN layers, packed now if the DiT has a cache. */
    const Linears & modulation_linears() const;

    const Gguf & m_;
    const Kernels & k_;
    Flow flow_;
    int64_t dim_, heads_, layers_, timestep_dim_, latent_dim_;
    float eps_, theta_;
    Linears linears_;
    Modulations modulations_;
    Modulations * cache_ = nullptr;
    bool lazy_conditions_ = false;
    mutable std::optional<Linears> mod_;  // with a cache: the time MLP's and AdaLN's weights, while packed
    // A continuation's projections of the prefix, loaded by the first: a Linears of the Dit's own, since linears_ is
    // shared with the Dits of the syntheses beside it (--parallel), which read it while this one would add to it.
    std::optional<Linears> prefix_;
    int64_t rope_frames_ = 0, rope_start_ = 0;
    std::vector<float> rope_;  // cached interleaved [cos, sin] pairs for frames [rope_start_, rope_start_ + rope_frames_), head_dim
    // Step work buffers kept between steps and sentences to avoid faulting ~15 MB of pages per step.
    std::vector<float> buf_y_, buf_h_, buf_q_, buf_k_, buf_v_, buf_g_, buf_a_, buf_u_;
};

}  // namespace irodori
