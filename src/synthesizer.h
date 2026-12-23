#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "codec.h"
#include "dit.h"
#include "duration.h"
#include "encoder.h"
#include "gguf.h"
#include "kernels.h"
#include "sampler.h"
#include "speaker.h"
#include "stages.h"
#include "text-encoder.h"

namespace irodori {

/** A voice: the speaker condition [tokens, dim] the model speaks in, or none for the runtime's no_ref. */
struct Voice {
    std::vector<float> speaker;
    int64_t tokens = 0;
};

/**
 * The official runtime's cut where a sampled latent goes flat (find_flattening_point()): the first frame from which
 * `window` frames, zeros past the end, have a standard deviation under `std_threshold` and a mean within
 * `mean_threshold` of zero. A request that keeps the tail is not cut.
 */
struct TailCut {
    bool keep = false;
    int window = 0;
    float std_threshold = 0, mean_threshold = 0;
};

/**
 * The speech a continuation follows: its mono samples at `sample_rate`, any rate, or, for the checks, the latent [frames,
 * 32] the codec's encoder gives of them.
 */
struct Preceding {
    std::vector<float> samples;
    int sample_rate = 0;
    std::vector<float> latent;
};

struct Request {
    std::string text;
    /** The words of the speech the request continues (original_text), which the model reads before the text. */
    std::string original_text;
    /** The speech the request continues, or none; it and original_text go together. */
    std::shared_ptr<const Preceding> preceding;
    /** The voice caption, which describes the voice of a request without a reference. */
    std::string caption;
    /** The style caption, the request's instructions: the way of speaking. */
    std::string style;
    uint64_t seed = 0;
    int steps = 0;  // 0 for the model's default
    LengthOptions length;
    std::optional<Guidance> guidance;  // none for the model's own; only RF takes guidance
    std::optional<TailCut> tail;       // none for the model's own
    std::string decoder = kOwnDecoder;  // the codec's (codec_decoder), one of the synthesizer's decoders()
    /** The sampler's noise [frames, 32] and, in noise mode, the speaker's draw, instead of the seed's (for checks). */
    std::vector<float> noise, speaker_draw;
    /** May be called on any thread. Once true, stop the request and discard its remaining samples. */
    std::function<bool()> cancelled;
    /** Utterance-amount control (opt-in, segments.h): split the text so that each segment's predicted frames are about
     * max_frames at most, or the frames target_peak_mib's calibration allows; 0 leaves the text whole. */
    int max_frames = 0;
    int target_peak_mib = 0;
    int segment_pause_ms = 300;

    bool limited() const { return max_frames > 0 || target_peak_mib > 0; }
};

/** Configures glibc malloc arenas/trimming for low-memory mode; call before spawning worker threads. */
void configure_low_memory_allocator();

/**
 * Irodori-TTS v5-Small and its distillations from a text to its 48 kHz samples, in one pass: the text, caption and style
 * conditions, the predicted or fixed length, a continuation's preceding speech, the sampler, the tail cut and the codec,
 * which decodes only up to its reach past the cut.
 */
class Synthesizer {
public:
    /** `kernels` the set, run f32 by the encoders and the duration predictor; the DiT and the codec at `p`. */
    Synthesizer(const Gguf & model, const Kernels & kernels, const Precisions & p, bool low_memory = false,
                const std::shared_ptr<const WeightCache> & prepack = {}, bool parallel_pack = false);

    /**
     * A synthesizer that multiplies `base`'s packed weights and keeps its own buffers, caches and speaker encoder, so
     * that it synthesizes beside `base` and its other lanes, each on a thread of its own (--parallel). `base` must
     * outlive it; with low memory each builds its stages as it runs them, as `base` does.
     */
    Synthesizer(const Synthesizer & base);
    Synthesizer & operator=(const Synthesizer &) = delete;

    /** The voice of a voice file as `speech voice` writes it: a reference's latent, or a speaker condition itself. */
    Voice load_voice(const std::string & path) const;
    Voice voice_from_latent(const std::vector<float> & latent) const;
    /** Frees the speaker encoder once all voices are loaded; a later latent voice reloads it on demand. */
    void release_speaker_encoder();

    /**
     * While a Hold lives, a low-memory synthesizer keeps the stages its requests build (the duration predictor, the DiT
     * and its sampler, the decoders and their buffers, a continuation's encoders) from one request to the next, where
     * it would free each after its stage: the sentences of one text, or the requests a worker takes within --linger
     * seconds of each other. They then add to each other's peak (the DiT and the decoder at once) in exchange for not
     * being packed again. The last Hold to end frees them, on its own thread, which must be the one that synthesizes.
     * Nothing changes on a resident synthesizer. Holds are counted on the synthesizer's own thread alone.
     */
    class Hold {
    public:
        explicit Hold(Synthesizer & s);
        ~Hold();
        Hold(const Hold &) = delete;
        Hold & operator=(const Hold &) = delete;

    private:
        Synthesizer & s_;
    };

    /** Frees what low memory builds for a request, every thread's scratch and the allocator's free pages; nothing resident. */
    void release_stages();

    /**
     * release_stages() for the end of a request that may have failed or been cancelled, unless a Hold keeps the stages:
     * where the release itself throws, everything retained is dropped instead, so that nothing half trimmed or over the
     * budget is left for the next request.
     */
    void settle() noexcept;

    /**
     * Builds the stages a request will need before it comes: with low memory the duration predictor, the DiT and its
     * sampler, and the decoder `decoder`, which a Hold should then keep; resident, only a distilled decoder not yet built.
     */
    void warm(const std::string & decoder);

    /** Seconds a worker keeps a low-memory synthesizer's stages after a request (--linger); 0 frees them after each. */
    double linger() const { return linger_; }
    void set_linger(double seconds) { linger_ = seconds; }
    bool holding() const { return holds_ > 0; }

    /**
     * Adaptive Low (--idle-budget-mib): a low-memory synthesizer keeps, between requests, the packed weights that
     * save the most time for their bytes, up to an idle budget in MiB of RSS: the AdaLN modulations, the voice's
     * speaker keys and values, the caption/style condition caches, the last decoder, then a subset of the DiT's
     * packed tensors. The account is strict: retained bytes never pass the budget less a measured base (the idle
     * RSS with nothing retained); the real RSS is reported beside it, not promised. A Hold (--linger) is the
     * separate burst permission: while it lives the stages stay whole above the budget, and its end trims back to
     * the budget. Nothing is packed while idle: lowering the budget releases at once (or at the Hold's end),
     * raising it only lets the next request retain more. 0, the default, is plain low memory. One synthesizer at
     * a time: not for --parallel lanes.
     */
    void set_idle_budget(int mib);
    int idle_budget() const { return idle_budget_mib_; }
    bool adaptive() const { return idle_budget_mib_ > 0; }

    struct RetainedItem {
        std::string name;
        int64_t bytes = 0;
    };
    struct IdleStatus {
        int budget_mib = 0;
        int base_mib = 0;
        int64_t cap_bytes = 0;       // the strict account's limit: (budget - base) MiB, at least 0
        int64_t retained_bytes = 0;  // the account as it stands (a burst's whole stages count whole)
        int64_t rss_bytes = 0;       // the process's resident set, 0 where it cannot be read
        bool burst = false;          // a Hold keeps the stages whole above the budget
        std::vector<RetainedItem> items;
    };
    IdleStatus idle_status() const;

    /** Trims what is retained to the idle budget now, a burst's stages included; the budget itself stays. */
    void release_to_budget();
    /** Drops everything retained, the modulations and caches included; resident, predict()'s preparation alone. The
     * budget itself stays. */
    void release_all();

    struct Result {
        std::vector<float> samples;
        int frames = 0;
        int64_t tokens = 0;
        bool prepared_hit = false;  // the text encode and duration prediction were reused from predict()
        float predicted_frames = 0;
        double text_seconds = 0, sampling_seconds = 0, codec_seconds = 0;  // text_seconds through the DiT's prepare
        StageCounts stages;
    };

    /** Called with the speech's samples in order as the codec decodes them, on any of the threads. */
    using Audio = std::function<void(const float * samples, int64_t n)>;

    /**
     * The speech of `r` in `voice`; a request the runtime would refuse throws RequestError naming the option. `send`,
     * when given, has the samples as they are decoded, before synthesize returns them all.
     *
     * A continuation, as the official runtime's continuation_wav and original_text, reads the original text and the text
     * joined, and attends to the prefix encoder's states of the most recent preceding speech that fits the training clip
     * with the new; the codec decodes the new latent after the last second of that speech, which it leaves out of the
     * audio. The first continuation builds the codec's encoder, the prefix encoder and the DiT's projections of the
     * prefix, which are kept, or with low memory freed after the request; the first request of a distilled decoder
     * builds that decoder in the same way.
     */
    Result synthesize(const Request & r, const Voice & voice, const Audio & send = nullptr);

    /**
     * Utterance-amount control: the text encode and duration prediction of `r` alone, without sampling or codec.
     * The result is cached (one request) so a synthesize() of the same text, voice, caption, style and length
     * options reuses it instead of recomputing. A prediction past the model's longest length is reported, not
     * refused, so a caller can plan how to split it; synthesize() still refuses it whole. A length splitting cannot
     * mend, under the shortest or past what an int holds, is refused as synthesize() refuses it.
     *
     * `keep` says for whom the preparation is made: for a later request, so that this one ends as any other does, with
     * the idle budget trimmed, which may drop the preparation (cache_bytes is then 0); or for the request being planned,
     * which goes on, and ends with drop_prepared().
     */
    enum class Keep { ForLater, WhilePlanning };
    struct Prediction {
        int64_t tokens = 0;
        float predicted_frames = 0;  // the duration predictor's sum, before length options
        int frames = 0;              // the length synthesize() would take (unclamped past the longest)
        double seconds = 0;
        std::vector<float> token_frames;
        std::vector<std::pair<size_t, size_t>> token_spans;  // byte ranges in `normalized`
        std::string normalized;
        double predict_seconds = 0;
        int64_t cache_bytes = 0;
    };
    Prediction predict(const Request & r, const Voice & voice, Keep keep = Keep::ForLater);
    /** Drops predict()'s cached preparation (split planning holds the whole text's otherwise). */
    void drop_prepared() { prepared_.reset(); }

    /** Throws RequestError where the runtime does not take the length options of a request without preceding speech. */
    void check_length(const LengthOptions & options) const { check_length_options(length_limits_, options, false); }
    /** The frames of the shortest speech. */
    int shortest() const { return shortest_frames(length_limits_, sample_rate_, codec_hop_); }

    /** Whether the model continues preceding speech (irodori-tts.prefix_condition). */
    bool continues() const { return continues_; }

    /** The decoders of the codec that a request chooses from, its own first (codec_decoders()). */
    const std::vector<std::string> & decoders() const { return decoders_; }

    bool low_memory() const { return low_memory_; }
    bool parallel_pack() const { return parallel_pack_; }
    int sample_rate() const { return sample_rate_; }
    bool guided() const { return sampler_config_.flow == Flow::Rf; }
    bool fixed_steps() const { return sampler_config_.flow == Flow::Pdd; }
    bool has_caption() const { return text_.has(Condition::Caption); }
    bool has_style() const { return text_.has(Condition::Style); }
    bool has_tags() const { return tags_; }
    const Guidance & default_guidance() const { return sampler_config_.guidance; }
    const TailCut & default_tail() const { return tail_; }
    int default_steps() const { return sampler_config_.default_steps; }

private:
    struct CachedCondition {
        std::vector<float> state;
        int64_t tokens = 0;
    };
    struct ConditionCache {
        std::map<std::string, CachedCondition> entries;
        std::deque<std::string> order;
        const CachedCondition * find(const std::string & key) const;
        void put(const std::string & key, CachedCondition value);
    };

    /**
     * The last `last` frames of the latent of a continuation's preceding speech, as the runtime's
     * load_continuation_latent() encodes the whole of it, and the frames of the whole.
     */
    std::vector<float> encode_history(const Preceding & preceding, const std::function<int64_t(int64_t total)> & last, int64_t & total);

    /** The decoder `name`, built where this synthesizer does not hold it yet. */
    Codec & codec(const std::string & name);

    /** Whether a stage is freed once its part of a request is done: low memory with no Hold. */
    bool frees() const { return low_memory_ && holds_ == 0; }

    /** Settles the synthesizer when a request leaves by an exception or a cancelled return, once done() is not called. */
    class Ending {
    public:
        explicit Ending(Synthesizer & s) : s_(s) {}
        ~Ending() { if (!done_ && s_.frees()) s_.settle(); }
        Ending(const Ending &) = delete;
        Ending & operator=(const Ending &) = delete;
        void done() { done_ = true; }

    private:
        Synthesizer & s_;
        bool done_ = false;
    };

    /** The DiT and its sampler where they are not built: both or, where either fails, neither. */
    void build_dit();
    /** Drops every stage and all that is retained, allocating nothing. */
    void abandon() noexcept;

    /** The idle budget's strict account limit in bytes. */
    int64_t budget_cap_bytes() const;
    int64_t modulation_bytes() const;
    int64_t condition_cache_bytes() const;
    /** Trims the retained items to the budget in priority order, converting any built stages; idle only. */
    void trim_to_budget();
    /** Erases the DiT subset's lowest-priority tensors until it fits `remaining` bytes. */
    void trim_dit_subset(int64_t remaining);

    const Gguf & m_;
    const Kernels & k_;
    const Kernels dit_k_, codec_k_;
    bool low_memory_ = false;
    bool parallel_pack_ = false;
    int holds_ = 0;
    double linger_ = 0;
    std::shared_ptr<const WeightCache> prepack_;
    TextEncoder text_;
    mutable std::optional<LatentEncoder> speaker_;
    std::optional<LatentEncoder> prefix_;
    std::optional<CodecEncoder> encoder_;
    std::optional<Duration> duration_;
    // A low-memory synthesizer's modulations of the DiT, kept as the DiT is built again for each request; each lane's own.
    std::shared_ptr<Dit::Modulations> modulations_;
    std::optional<Dit> dit_;
    std::optional<Sampler> sampler_;
    std::optional<Codec> codec_;
    std::vector<std::string> decoders_;
    std::map<std::string, Codec> distilled_;  // those asked for so far, each lane's its own
    SamplerConfig sampler_config_;
    LengthLimits length_limits_;
    int sample_rate_ = 0, codec_hop_ = 0;
    ConditionCache caption_cache_, style_cache_;
    // Adaptive Low's state: the budget, the DiT subset retained between requests, the voice's speaker keys and
    // values (keyed by a hash of the voice's condition), and the last decoder's size, reserved while the DiT
    // subset is trimmed mid-request so the decoder, which outranks it, still fits.
    int idle_budget_mib_ = 0;
    // All that the text encode and the duration prediction read, compared field by field: joined with a separator, a
    // caption that held it met another request's caption and style (2026-12-23).
    struct PreparedKey {
        std::string text, caption, style;
        uint64_t voice = 0;
        int64_t voice_tokens = 0;
        double seconds = 0, duration_scale = 1, speed = 1;
        bool operator==(const PreparedKey & o) const {
            return text == o.text && caption == o.caption && style == o.style && voice == o.voice && voice_tokens == o.voice_tokens &&
                   seconds == o.seconds && duration_scale == o.duration_scale && speed == o.speed;
        }
    };
    static PreparedKey prepared_key(const std::string & normalized, const std::string & caption, const std::string & style,
                                    const Voice & voice, const LengthOptions & length);
    // predict()'s one cached preparation: the text/caption/style states and the predicted sum. Small (tokens x dim
    // floats); dropped by release_all() and by set_idle_budget(0).
    struct PreparedText {
        PreparedKey key;
        std::vector<int32_t> ids;
        std::vector<float> text, caption, style;
        int64_t caption_tokens = 0, style_tokens = 0;
        float predicted = 0;
        Length taken;                 // duration_->length() at predict time, or the refusal it threw
        std::string refusal_code, refusal_option, refusal_message;
        int64_t bytes() const {
            return (int64_t) (ids.size() * 4 + (text.size() + caption.size() + style.size()) * 4 + key.text.size() +
                              key.caption.size() + key.style.size());
        }
    };
    std::optional<PreparedText> prepared_;
    std::optional<Linears> dit_retained_;
    struct SpeakerKv {
        uint64_t voice_hash = 0;
        Dit::Prepared prepared;  // only the speaker section is filled
        int64_t bytes = 0;
    };
    std::optional<SpeakerKv> speaker_kv_;
    std::string last_decoder_;
    int64_t last_decoder_bytes_ = 0;
    TailCut tail_;
    std::string caption_prefix_, style_prefix_;
    int64_t caption_max_tokens_ = 0, style_max_tokens_ = 0, speaker_dim_ = 0;
    int latent_dim_;
    bool tags_, continues_ = false;
    // The history a continuation keeps, the training clip it shares with the new speech, the frames of it the codec
    // decodes before the new, and its loudness.
    int64_t prefix_max_frames_ = 0, clip_frames_ = 0, decode_frames_ = 0;
    double prefix_lufs_ = 0;
};

}  // namespace irodori
