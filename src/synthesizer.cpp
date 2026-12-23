#include "synthesizer.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "error.h"
#include "loudness.h"
#include "parallel.h"
#include "resample.h"
#include "text-normalizer.h"

namespace irodori {

namespace {

constexpr size_t kMaxCaptionCache = 8;

void trim_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/** FNV-1a of the voice's condition and its tokens: tells the voices of what is kept between requests apart. */
uint64_t hash_of(const Voice & voice) {
    uint64_t hash = 1469598103934665603ull;
    const auto * bytes = reinterpret_cast<const uint8_t *>(voice.speaker.data());
    for (size_t i = 0; i < voice.speaker.size() * sizeof(float); i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash ^ (uint64_t) voice.tokens;
}

/** find_flattening_point(): the first frame from which the window is flat, or the number of frames when none is. */
int flattening_point(const TailCut & cut, const std::vector<float> & x, int frames, int latent_dim) {
    for (int i = 0; i < frames; i++) {
        double sum = 0, squares = 0;
        for (int f = i; f < i + cut.window; f++) {
            for (int d = 0; d < latent_dim; d++) {
                const double v = f < frames ? x[(size_t) f * latent_dim + d] : 0.0;
                sum += v;
                squares += v * v;
            }
        }
        const double count = (double) cut.window * latent_dim, mean = sum / count;
        const double deviation = std::sqrt(std::max(0.0, squares / count - mean * mean));
        if (deviation < cut.std_threshold && std::fabs(mean) < cut.mean_threshold) return i;
    }
    return frames;
}

}  // namespace

void configure_low_memory_allocator() {
#if defined(__GLIBC__)
    mallopt(M_ARENA_MAX, 1);
    mallopt(M_TRIM_THRESHOLD, 4096);
    mallopt(M_MMAP_THRESHOLD, 16384);
    mallopt(M_TOP_PAD, 0);
#endif
}

const Synthesizer::CachedCondition * Synthesizer::ConditionCache::find(const std::string & key) const {
    const auto it = entries.find(key);
    return it == entries.end() ? nullptr : &it->second;
}

void Synthesizer::ConditionCache::put(const std::string & key, CachedCondition value) {
    if (entries.count(key) == 0) {
        if (order.size() >= kMaxCaptionCache) {
            entries.erase(order.front());
            order.pop_front();
        }
        order.push_back(key);
    }
    entries[key] = std::move(value);
}

Synthesizer::Synthesizer(const Gguf & model, const Kernels & kernels, const Precisions & p, bool low_memory,
                         const std::shared_ptr<const WeightCache> & prepack, bool parallel_pack)
    : m_(model), k_(kernels), dit_k_(kernels_at(kernels, p.dit, p.attention)), codec_k_(kernels_at(kernels, p.codec)),
      low_memory_(low_memory), parallel_pack_(parallel_pack), prepack_(low_memory ? prepack : nullptr), text_(model, kernels, low_memory) {
    decoders_ = codec_decoders(m_);
    sampler_config_ = read_sampler_config(m_);
    // PDD and MeanFlow step through the same few times every request; RF's depend on its steps and sway.
    if (low_memory_ && sampler_config_.flow != Flow::Rf) modulations_ = std::make_shared<Dit::Modulations>();
    length_limits_ = read_length_limits(m_);
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    codec_hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    speaker_dim_ = (int64_t) m_.u64("irodori-tts.speaker.dim");
    tail_.window = (int) m_.u64("irodori-tts.tail.window");
    tail_.std_threshold = (float) m_.f64("irodori-tts.tail.std_threshold");
    tail_.mean_threshold = (float) m_.f64("irodori-tts.tail.mean_threshold");
    tags_ = m_.boolean("irodori-tts.text.tags");
    if (has_caption()) {
        caption_prefix_ = m_.str("irodori-tts.caption.prefix");
        caption_max_tokens_ = (int64_t) m_.u64("irodori-tts.caption.max_tokens");
    }
    if (has_style()) {
        style_prefix_ = m_.str("irodori-tts.style.prefix");
        style_max_tokens_ = (int64_t) m_.u64("irodori-tts.style.max_tokens");
    }
    if (!m_.boolean("irodori-tts.duration.null_speaker")) throw std::runtime_error("the model has no null speaker, which the voice none speaks with");
    continues_ = m_.boolean("irodori-tts.prefix_condition");
    if (continues_) {
        prefix_max_frames_ = (int64_t) m_.u64("irodori-tts.prefix.max_frames");
        clip_frames_ = (int64_t) m_.u64("irodori-tts.prefix.clip_frames");
        decode_frames_ = (int64_t) m_.u64("irodori-tts.prefix.decode_frames");
        prefix_lufs_ = m_.f64("irodori-tts.prefix.lufs");
    }
    if (!low_memory_) {
        duration_.emplace(model, kernels);
        dit_.emplace(model, dit_k_);
        sampler_.emplace(*dit_, model);
        codec_.emplace(model, codec_k_, kOwnDecoder, nullptr, parallel_pack_);
    }
}

Synthesizer::Synthesizer(const Synthesizer & base)
    : m_(base.m_), k_(base.k_), dit_k_(base.dit_k_), codec_k_(base.codec_k_), low_memory_(base.low_memory_),
      parallel_pack_(base.parallel_pack_), prepack_(base.prepack_), text_(base.text_),
      duration_(base.duration_), dit_(base.dit_), codec_(base.codec_), decoders_(base.decoders_),
      sampler_config_(base.sampler_config_), length_limits_(base.length_limits_), sample_rate_(base.sample_rate_),
      codec_hop_(base.codec_hop_), tail_(base.tail_),
      caption_prefix_(base.caption_prefix_), style_prefix_(base.style_prefix_), caption_max_tokens_(base.caption_max_tokens_),
      style_max_tokens_(base.style_max_tokens_), speaker_dim_(base.speaker_dim_), latent_dim_(base.latent_dim_), tags_(base.tags_),
      continues_(base.continues_), prefix_max_frames_(base.prefix_max_frames_), clip_frames_(base.clip_frames_),
      decode_frames_(base.decode_frames_), prefix_lufs_(base.prefix_lufs_) {
    linger_ = base.linger_;
    if (base.modulations_) modulations_ = std::make_shared<Dit::Modulations>();
    if (dit_) sampler_.emplace(*dit_, m_);
}

void Synthesizer::release_speaker_encoder() {
    speaker_.reset();
    if (low_memory_) {
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
}

Synthesizer::Hold::Hold(Synthesizer & s) : s_(s) { s_.holds_++; }

Synthesizer::Hold::~Hold() {
    if (--s_.holds_ == 0) s_.settle();
}

void Synthesizer::settle() noexcept {
    try {
        release_stages();
    } catch (...) {
        abandon();
    }
}

void Synthesizer::abandon() noexcept {
    if (!low_memory_) return;
    try {
        if (codec_) codec_->release_buffers();
        for (auto & entry : distilled_) entry.second.release_buffers();
    } catch (...) {
        // The threads' chunk buffers stay for the next request to use or free; the decoders go all the same.
    }
    duration_.reset();
    prefix_.reset();
    encoder_.reset();
    sampler_.reset();
    dit_.reset();
    dit_retained_.reset();
    speaker_kv_.reset();
    prepared_.reset();
    if (modulations_) modulations_->clear();
    for (ConditionCache * cache : {&caption_cache_, &style_cache_}) {
        cache->entries.clear();
        cache->order.clear();
    }
    codec_.reset();
    distilled_.clear();
}

void Synthesizer::build_dit() {
    if (dit_ && sampler_) return;
    sampler_.reset();
    dit_.reset();
    try {
        dit_.emplace(m_, dit_k_, modulations_.get(), low_memory_, dit_retained_ ? &*dit_retained_ : nullptr, prepack_);
        sampler_.emplace(*dit_, m_);
    } catch (...) {
        dit_.reset();
        throw;
    }
}

void Synthesizer::release_stages() {
    if (!low_memory_) return;
    if (adaptive()) {
        trim_to_budget();
        return;
    }
    text_.release_embeddings();
    duration_.reset();
    prefix_.reset();
    encoder_.reset();
    sampler_.reset();
    dit_.reset();
    // Each decoder frees its buffers and every thread's chunk buffers and scratch.
    if (codec_) codec_->release_buffers();
    for (auto & entry : distilled_) entry.second.release_buffers();
    codec_.reset();
    distilled_.clear();
    if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
    trim_memory();
}

void Synthesizer::warm(const std::string & decoder) {
    if (std::find(decoders_.begin(), decoders_.end(), decoder) == decoders_.end()) {
        throw RequestError("invalid_argument", "the file holds no decoder " + decoder, "codec_decoder");
    }
    Ending ending(*this);
    if (low_memory_) {
        if (!duration_) duration_.emplace(m_, k_, true);
        if (precompute_modulations() && modulations_ && modulations_->empty()) {
            Dit::precompute_modulations(m_, dit_k_, *modulations_,
                                        Sampler::schedule(sampler_config_, sampler_config_.default_steps));
        }
        build_dit();
        // The times of the model's own schedule (PDD's or MeanFlow's default steps), before the decoder: packed in the
        // first request instead, the AdaLN weights cost it 0.1 s on Muse and lay beside the decoder at the peak.
        if (modulations_) dit_->prepare_modulations(sampler_->schedule(sampler_config_.default_steps));
    }
    codec(decoder);
    last_decoder_ = decoder;
    // A warm without a Hold builds up to the idle budget and trims to it; with a Hold the burst keeps it whole.
    // Plain low memory without a Hold keeps the stages for the next request, as the caller asked.
    if (!adaptive()) ending.done();
}


namespace {

/** The idle RSS with nothing retained, measured on Muse's VM (2026-12-17: 25-28 MiB after requests, embedding
 * pages released): the budget's base, so the retained account's cap is the budget less this. */
constexpr int kIdleBaseMib = 26;

int64_t process_rss_bytes() {
#if defined(__linux__)
    if (FILE * f = std::fopen("/proc/self/statm", "r")) {
        long total = 0, resident = 0;
        const int read = std::fscanf(f, "%ld %ld", &total, &resident);
        std::fclose(f);
        if (read == 2) return (int64_t) resident * 4096;
    }
#endif
    return 0;
}

/** How long a DiT tensor is kept as the budget shrinks: the projections every request applies first, the
 * conditions' last (the speaker's are worth nothing while its keys and values are retained). */
int dit_tensor_rank(const std::string & name, bool speaker_kv_retained) {
    const size_t dot = name.rfind('.');
    const std::string kind = dot == std::string::npos ? name : name.substr(dot + 1);
    if (kind == "attn_q" || kind == "attn_k" || kind == "attn_v" || kind == "attn_o" || kind == "attn_gate") return 90;
    if (name.find("_ada.") != std::string::npos || name.rfind("dit.cond.", 0) == 0 || name.rfind("dit.delta_cond.", 0) == 0) return 85;
    if (kind == "attn_k_text" || kind == "attn_v_text") return 80;
    if (kind.rfind("ffn_", 0) == 0) return 70;
    if (kind == "attn_k_speaker" || kind == "attn_v_speaker") return speaker_kv_retained ? 10 : 60;
    if (kind == "attn_k_caption" || kind == "attn_v_caption" || kind == "attn_k_style" || kind == "attn_v_style") return 30;
    return 20;  // in_proj and the out heads, repacked by each constructor in any case
}

}  // namespace

int64_t Synthesizer::budget_cap_bytes() const {
    return (int64_t) std::max(0, idle_budget_mib_ - kIdleBaseMib) * 1024 * 1024;
}

int64_t Synthesizer::modulation_bytes() const {
    if (!modulations_) return 0;
    int64_t total = 0;
    for (const auto & [time, blocks] : *modulations_) {
        for (const Dit::Modulation & m : blocks) {
            total += (int64_t) (m.attn_shift.size() + m.attn_scale.size() + m.attn_gate.size() + m.ffn_shift.size() +
                                m.ffn_scale.size() + m.ffn_gate.size()) * 4;
        }
    }
    return total;
}

int64_t Synthesizer::condition_cache_bytes() const {
    int64_t total = 0;
    for (const ConditionCache * cache : {&caption_cache_, &style_cache_}) {
        for (const auto & [key, entry] : cache->entries) total += (int64_t) entry.state.size() * 4;
    }
    return total;
}

void Synthesizer::trim_dit_subset(int64_t remaining) {
    if (!dit_retained_) return;
    if (remaining <= 0) {
        dit_retained_.reset();
        return;
    }
    const bool kv = speaker_kv_.has_value();
    while (dit_retained_->total_bytes() > remaining) {
        std::string worst;
        int worst_rank = 1000;
        int64_t worst_bytes = -1;
        for (const std::string & name : dit_retained_->names()) {
            const int rank = dit_tensor_rank(name, kv);
            const int64_t bytes = dit_retained_->bytes(name);
            if (rank < worst_rank || (rank == worst_rank && bytes > worst_bytes)) {
                worst = name;
                worst_rank = rank;
                worst_bytes = bytes;
            }
        }
        if (worst.empty()) {
            dit_retained_.reset();  // even the norms exceed the remaining budget
            break;
        }
        dit_retained_->erase(worst);
    }
}

void Synthesizer::trim_to_budget() {
    text_.release_embeddings();
    duration_.reset();
    prefix_.reset();
    encoder_.reset();
    if (dit_) {
        dit_retained_.emplace(dit_->linears());
        sampler_.reset();
        dit_.reset();
    }
    int64_t remaining = budget_cap_bytes();
    const auto keep = [&](int64_t bytes) {
        if (bytes > remaining) return false;
        remaining -= bytes;
        return true;
    };
    if (!keep(modulation_bytes()) && modulations_) modulations_->clear();
    if (speaker_kv_ && !keep(speaker_kv_->bytes)) speaker_kv_.reset();
    if (!keep(condition_cache_bytes())) {
        caption_cache_ = ConditionCache{};
        style_cache_ = ConditionCache{};
    }
    if (prepared_ && !keep(prepared_->bytes())) prepared_.reset();
    // The last decoder outranks the DiT subset; any other built decoder goes.
    bool kept_decoder = false;
    const auto consider = [&](const std::string & name, Codec & codec) {
        const int64_t bytes = codec.weights_bytes();
        // Before it may go: every thread's chunk buffers are the threads', not the decoder's, and would outlive it.
        codec.release_buffers();
        if (name == last_decoder_) last_decoder_bytes_ = bytes;
        if (!kept_decoder && name == last_decoder_ && keep(bytes)) {
            kept_decoder = true;
            return true;
        }
        return false;
    };
    for (auto it = distilled_.begin(); it != distilled_.end();) {
        if (consider(it->first, it->second)) {
            ++it;
        } else {
            it = distilled_.erase(it);
        }
    }
    if (codec_ && !consider(kOwnDecoder, *codec_)) codec_.reset();
    trim_dit_subset(remaining);
    if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
    trim_memory();
}

void Synthesizer::set_idle_budget(int mib) {
    if (mib < 0) throw std::invalid_argument("the idle budget is not negative");
    if (mib > 0 && !low_memory_) throw std::invalid_argument("an idle budget needs low memory");
    idle_budget_mib_ = mib;
    if (mib == 0) {
        dit_retained_.reset();
        speaker_kv_.reset();
        prepared_.reset();
        if (holds_ == 0) settle();
        return;
    }
    // Lowering releases now, unless a burst holds the stages, whose end trims; raising packs nothing while idle.
    if (holds_ == 0) settle();
}

void Synthesizer::release_to_budget() { settle(); }

void Synthesizer::release_all() {
    prepared_.reset();
    if (!low_memory_) return;
    text_.release_embeddings();
    duration_.reset();
    prefix_.reset();
    encoder_.reset();
    sampler_.reset();
    dit_.reset();
    dit_retained_.reset();
    speaker_kv_.reset();
    if (modulations_) modulations_->clear();
    caption_cache_ = ConditionCache{};
    style_cache_ = ConditionCache{};
    if (codec_) codec_->release_buffers();
    for (auto & entry : distilled_) entry.second.release_buffers();
    codec_.reset();
    distilled_.clear();
    if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
    trim_memory();
}

Synthesizer::IdleStatus Synthesizer::idle_status() const {
    IdleStatus status;
    status.budget_mib = idle_budget_mib_;
    status.base_mib = kIdleBaseMib;
    status.cap_bytes = budget_cap_bytes();
    status.rss_bytes = process_rss_bytes();
    status.burst = holds_ > 0;
    const auto add = [&](const std::string & name, int64_t bytes) {
        if (bytes <= 0) return;
        status.items.push_back({name, bytes});
        status.retained_bytes += bytes;
    };
    add("modulations", modulation_bytes());
    if (speaker_kv_) add("speaker_kv", speaker_kv_->bytes);
    add("condition_caches", condition_cache_bytes());
    if (codec_) add(std::string("decoder:") + kOwnDecoder, codec_->weights_bytes());
    for (const auto & [name, codec] : distilled_) add("decoder:" + name, codec.weights_bytes());
    if (dit_) {
        add("dit", dit_->linears().total_bytes());
    } else if (dit_retained_) {
        add("dit_subset", dit_retained_->total_bytes());
    }
    if (duration_) add("duration", duration_->bytes());
    if (prepared_) add("prepared_text", prepared_->bytes());
    return status;
}

Voice Synthesizer::voice_from_latent(const std::vector<float> & latent) const {
    if (!speaker_) speaker_.emplace(m_, k_, "speaker");
    Voice v;
    v.speaker = speaker_->encode(latent);
    v.tokens = (int64_t) v.speaker.size() / speaker_->dim();
    return v;
}

Voice Synthesizer::load_voice(const std::string & path) const {
    const Gguf file(path);
    if (file.str("irodori-tts-voice.codec_sha256") != m_.str("irodori-tts.codec.sha256")) {
        throw std::runtime_error(path + " was made with another codec than the model's");
    }
    if (file.str("irodori-tts-voice.source") == "embedding") {
        const Tensor & t = file.tensor("speaker");
        if (t.ne[0] != speaker_dim_) throw std::runtime_error(path + "'s speaker condition does not fit the model");
        Voice v;
        v.speaker.assign(t.f32(), t.f32() + t.elements());
        v.tokens = t.ne[1];
        return v;
    }
    const Tensor & t = file.tensor("latent");
    if (t.ne[0] != latent_dim_) throw std::runtime_error(path + "'s latent does not fit the model");
    return voice_from_latent(std::vector<float>(t.f32(), t.f32() + t.elements()));
}

Codec & Synthesizer::codec(const std::string & name) {
    if (name != kOwnDecoder) return distilled_.try_emplace(name, m_, codec_k_, name, prepack_.get(), parallel_pack_).first->second;
    if (!codec_) codec_.emplace(m_, codec_k_, name, prepack_.get(), parallel_pack_);
    return *codec_;
}

std::vector<float> Synthesizer::encode_history(const Preceding & p, const std::function<int64_t(int64_t)> & last, int64_t & total) {
    if (!p.latent.empty()) {
        total = (int64_t) p.latent.size() / latent_dim_;
        return std::vector<float>(p.latent.end() - (std::ptrdiff_t) (std::min(total, last(total)) * latent_dim_), p.latent.end());
    }
    // The runtime's codec.encode_waveform(): resampled to the codec's rate, brought to its loudness over the whole, and
    // encoded, of which only the frames the request reads are, at most the history the model keeps.
    const std::vector<float> audio = normalize_loudness(Resampler(p.sample_rate, sample_rate_)(p.samples), sample_rate_, prefix_lufs_);
    // The runtime pads the audio by reflection to whole frames, which needs more samples than the padding.
    if ((int64_t) audio.size() * 2 <= codec_hop_) {
        throw RequestError("invalid_argument", "the audio a continuation follows is " + std::to_string(audio.size()) + " samples at " +
                                                   std::to_string(sample_rate_) + " Hz, shorter than half a frame of the codec; give at least " +
                                                   std::to_string(codec_hop_ / 2 + 1),
                           "audio");
    }
    total = ((int64_t) audio.size() + codec_hop_ - 1) / codec_hop_;
    if (!encoder_) encoder_.emplace(m_, k_);
    return encoder_->encode(audio, last(total));
}

Synthesizer::PreparedKey Synthesizer::prepared_key(const std::string & normalized, const std::string & caption, const std::string & style,
                                                   const Voice & voice, const LengthOptions & length) {
    return {normalized, caption, style, hash_of(voice), voice.tokens, length.seconds, length.duration_scale, length.speed};
}

Synthesizer::Prediction Synthesizer::predict(const Request & r, const Voice & voice, Keep keep) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool reference = voice.tokens > 0;
    if (r.preceding) throw RequestError("unsupported", "predict takes a text alone, not a continuation", "audio");
    if (!r.original_text.empty()) {
        throw RequestError("invalid_argument", "original_text is the text of the audio the speech continues, which predict does not take; leave it out", "audio");
    }
    const std::string caption = has_caption() ? caption_text(r.caption, caption_prefix_) : "";
    if (caption.empty() && !caption_text(r.caption, "").empty()) {
        throw RequestError("unsupported", "this model was not trained with voice captions; choose the voice with a reference, or leave out voice_caption",
                           "voice_caption");
    }
    if (!caption.empty() && reference) {
        throw RequestError("invalid_argument", "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                           "voice_caption");
    }
    const std::string style = has_style() ? caption_text(r.style, style_prefix_) : "";
    check_length_options(length_limits_, r.length, false);
    const std::string normalized = normalize_text(r.text);
    if (normalized.empty()) throw RequestError("invalid_argument", "the text is empty after normalization; give a text to speak", "text");

    Ending ending(*this);
    Prediction out;
    out.normalized = normalized;
    const Tokenizer::Encoded encoded = text_.ids_and_spans(normalized, text_.max_tokens(), "the text");
    out.tokens = (int64_t) encoded.ids.size();
    out.token_spans = encoded.spans;
    std::vector<float> text = text_.encode(encoded.ids);
    std::vector<float> caption_state, style_state;
    int64_t caption_tokens = 0, style_tokens = 0;
    if (!caption.empty()) {
        if (const CachedCondition * cached = low_memory_ ? caption_cache_.find(caption) : nullptr) {
            caption_state = cached->state;
            caption_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_c = text_.ids(caption, caption_max_tokens_, "the voice caption", "voice_caption");
            caption_state = text_.encode(ids_c, Condition::Caption);
            caption_tokens = (int64_t) ids_c.size();
            if (low_memory_) caption_cache_.put(caption, {caption_state, caption_tokens});
        }
    }
    if (!style.empty()) {
        if (const CachedCondition * cached = low_memory_ ? style_cache_.find(style) : nullptr) {
            style_state = cached->state;
            style_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_s = text_.ids(style, style_max_tokens_, "the style caption", "instructions");
            style_state = text_.encode(ids_s, Condition::Style);
            style_tokens = (int64_t) ids_s.size();
            if (low_memory_) style_cache_.put(style, {style_state, style_tokens});
        }
    }
    if (low_memory_) {
        text_.release_embeddings();
        trim_memory();
    }
    if (!duration_) duration_.emplace(m_, k_, low_memory_);
    const float * summary = reference ? voice.speaker.data() : nullptr;
    out.token_frames = duration_->token_frames(encoded.ids, text, summary, caption_state, style_state);
    out.predicted_frames = Duration::sum(out.token_frames);
    PreparedText prepared;
    prepared.key = prepared_key(normalized, caption, style, voice, r.length);
    prepared.ids = encoded.ids;
    prepared.text = text;
    prepared.caption = caption_state;
    prepared.style = style_state;
    prepared.caption_tokens = caption_tokens;
    prepared.style_tokens = style_tokens;
    prepared.predicted = out.predicted_frames;
    try {
        prepared.taken = duration_->length(r.length, out.predicted_frames, false);
        out.frames = prepared.taken.frames;
        out.seconds = (double) prepared.taken.samples / sample_rate_;
    } catch (const RequestError & e) {
        // A length past the longest is reported, not refused: the caller may split the text instead. synthesize()
        // rethrows it whole.
        const double scaled = std::nearbyint((double) std::expm1(std::log1p(std::max(out.predicted_frames, 0.0f))) *
                                             (r.length.duration_scale / r.length.speed));
        if (!(scaled >= shortest() && scaled <= (double) INT_MAX)) throw;
        out.frames = (int) scaled;
        out.seconds = scaled * codec_hop_ / sample_rate_;
        prepared.refusal_code = e.code;
        prepared.refusal_option = e.option;
        prepared.refusal_message = e.what();
    }
    if (frees()) {
        duration_.reset();
        trim_memory();
    }
    prepared_ = std::move(prepared);
    ending.done();
    // The caches grew too: what the budget keeps is settled here, where no synthesis follows that would.
    if (keep == Keep::ForLater && frees()) settle();
    out.cache_bytes = prepared_ ? prepared_->bytes() : 0;
    out.predict_seconds = seconds_since(t0);
    return out;
}

Synthesizer::Result Synthesizer::synthesize(const Request & r, const Voice & voice, const Audio & send) {
    if (r.cancelled && r.cancelled()) return {};
    // The request's settings, checked as speech.cpp's Synthesizer::check() checks them, before any work.
    const bool reference = voice.tokens > 0;
    if (r.guidance && !guided()) throw std::logic_error("a MeanFlow or PDD model takes no guidance");
    if (std::find(decoders_.begin(), decoders_.end(), r.decoder) == decoders_.end()) throw std::logic_error("the file holds no decoder " + r.decoder);
    const std::string caption = has_caption() ? caption_text(r.caption, caption_prefix_) : "";
    if (caption.empty() && !caption_text(r.caption, "").empty()) {
        throw RequestError("unsupported", "this model was not trained with voice captions; choose the voice with a reference, or leave out voice_caption",
                           "voice_caption");
    }
    if (!caption.empty() && reference) {
        throw RequestError("invalid_argument", "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                           "voice_caption");
    }
    const std::string style = has_style() ? caption_text(r.style, style_prefix_) : "";
    // A continuation takes its audio and the text of it together, as speech.cpp's request and Synthesizer::check()
    // take them.
    const bool continuation = r.preceding != nullptr;
    if (continuation && !continues_) throw RequestError("unsupported", "this model continues no speech; give it a text alone", "audio");
    if (!continuation && !r.original_text.empty()) {
        throw RequestError("invalid_argument",
                           "original_text is the text of the audio the speech continues; give that audio as well, or leave out original_text", "audio");
    }
    if (continuation) {
        if (r.preceding->samples.empty() && r.preceding->latent.empty()) throw RequestError("invalid_argument", "the audio has no samples; give at least one", "audio");
        if (r.preceding->latent.empty()) {
            try {
                Resampler(r.preceding->sample_rate, sample_rate_);
            } catch (const std::invalid_argument & e) {
                throw RequestError("invalid_argument", e.what(), "audio");
            }
        }
        if (r.original_text.empty()) throw RequestError("invalid_argument", "the speech continues the request's audio; give its text as original_text", "original_text");
        if (normalize_text(r.original_text).empty()) {
            throw RequestError("invalid_argument", "a continuation takes the text of the audio it follows; give original_text", "original_text");
        }
    }
    const TailCut tail = r.tail ? *r.tail : tail_;
    if (tail.keep) {
        const char * idle = tail.window != tail_.window                 ? "tail_window_size"
                            : tail.std_threshold != tail_.std_threshold   ? "tail_std_threshold"
                            : tail.mean_threshold != tail_.mean_threshold ? "tail_mean_threshold"
                                                                          : nullptr;
        if (idle) throw RequestError("invalid_argument", std::string("keep_tail leaves the tail uncut, so ") + idle + " has no effect; leave out one of them", idle);
    }
    const int steps = r.steps > 0 ? r.steps : sampler_config_.default_steps;
    check_length_options(length_limits_, r.length, continuation);
    const std::string normalized = normalize_text(r.text);
    if (normalized.empty()) throw RequestError("invalid_argument", "the text is empty after normalization; give a text to speak", "text");
    // A continuation's model reads the original text and the text joined, and the tags' branch that text without its tags.
    const std::string conditioned = continuation ? join_texts(r.original_text, r.text) : normalized;
    const std::optional<std::string> untagged = guided() && tags_ ? strip_tags(conditioned) : std::nullopt;
    const Guidance guidance = guided() ? Sampler::check(sampler_config_, r.guidance ? *r.guidance : sampler_config_.guidance, steps,
                                                       {reference, !caption.empty(), !style.empty(), untagged.has_value()})
                                       : Guidance{};

    // A request that throws or is cancelled after building a stage frees what it built, as one that ends does: an
    // out_of_range length after the duration predictor, or a failure in the DiT or the codec, left them packed until
    // the next, and a client gone while sampling left the speaker's keys and values past the idle budget.
    Ending ending(*this);

    Result out;
    auto t0 = std::chrono::steady_clock::now();
    std::optional<StageScope> scope(std::in_place, out.stages, Stage::Text);
    // predict()'s cached preparation, where this request is the one it prepared: the text encode and the
    // duration prediction are reused as they stand, so the audio is the same and only the work is skipped.
    const bool prepared_hit = !continuation && prepared_ &&
                              prepared_->key == prepared_key(normalized, caption, style, voice, r.length);
    out.prepared_hit = prepared_hit;
    if (prepared_hit && !prepared_->refusal_code.empty()) {
        throw RequestError(prepared_->refusal_code, prepared_->refusal_message, prepared_->refusal_option);
    }
    const std::vector<int32_t> own = prepared_hit ? prepared_->ids : text_.ids(normalized, text_.max_tokens(), "the text");
    out.tokens = (int64_t) own.size();
    const std::vector<int32_t> ids =
        continuation ? text_.ids(conditioned, text_.max_tokens(), "the original text and the text together", "original_text") : own;
    Conditions c;
    c.text = prepared_hit ? prepared_->text : text_.encode(ids);
    if (r.cancelled && r.cancelled()) return {};
    c.text_tokens = (int64_t) ids.size();
    // The original text alone, whose frames a continuation's length leaves out, and the text alone, whose frames it
    // keeps at least.
    std::vector<int32_t> before;
    std::vector<float> before_state, own_state;
    if (continuation && !r.length.fixed()) {
        before = text_.ids(normalize_text(r.original_text), text_.max_tokens(), "the original text", "original_text");
        before_state = text_.encode(before);
        own_state = text_.encode(own);
    }
    if (untagged && Sampler::tags_guided(guidance)) {
        // The text without its tags, for the branch of the guidance that leaves them out.
        const std::vector<int32_t> u = text_.ids(*untagged, text_.max_tokens(), "the text without its tags");
        c.untagged = text_.encode(u);
        c.untagged_tokens = (int64_t) u.size();
    }
    // A caption is tokenized as it is written, after <s>, as the runtime's caption tokenizer takes it.
    if (!caption.empty() && prepared_hit) {
        c.caption = prepared_->caption;
        c.caption_tokens = prepared_->caption_tokens;
    } else if (!caption.empty()) {
        if (const CachedCondition * cached = low_memory_ ? caption_cache_.find(caption) : nullptr) {
            c.caption = cached->state;
            c.caption_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_c = text_.ids(caption, caption_max_tokens_, "the voice caption", "voice_caption");
            c.caption = text_.encode(ids_c, Condition::Caption);
            c.caption_tokens = (int64_t) ids_c.size();
            if (low_memory_) caption_cache_.put(caption, {c.caption, c.caption_tokens});
        }
    }
    if (!style.empty() && prepared_hit) {
        c.style = prepared_->style;
        c.style_tokens = prepared_->style_tokens;
    } else if (!style.empty()) {
        if (const CachedCondition * cached = low_memory_ ? style_cache_.find(style) : nullptr) {
            c.style = cached->state;
            c.style_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_s = text_.ids(style, style_max_tokens_, "the style caption", "instructions");
            c.style = text_.encode(ids_s, Condition::Style);
            c.style_tokens = (int64_t) ids_s.size();
            if (low_memory_) style_cache_.put(style, {c.style, c.style_tokens});
        }
    }
    if (low_memory_) {
        // The conditions are copied out; the embedding rows' file pages need not stay in the idle RSS (F1).
        text_.release_embeddings();
        trim_memory();
    }
    c.speaker = voice.speaker;
    c.speaker_tokens = voice.tokens;
    float predicted = prepared_hit ? prepared_->predicted : 0;
    out.predicted_frames = predicted;
    scope.emplace(out.stages, Stage::Duration);
    if (!prepared_hit && !duration_) duration_.emplace(m_, k_, low_memory_);
    if (!prepared_hit && !r.length.fixed()) {
        // The speaker's summary is its condition's first row, or the learned null speaker without a reference.
        const float * summary = reference ? voice.speaker.data() : nullptr;
        predicted = Duration::sum(duration_->token_frames(ids, c.text, summary, c.caption, c.style));
        // The runtime predicts a continuation's length from its text alone, which falls short of the speech the model
        // makes of it after the audio it follows: speech.cpp measured a paragraph's later sentences run past it and its
        // last go unspoken (CER 1.76% against 0.26%, v5-Small, 2026-12). Its length is the frames the predictor gives
        // the two texts joined, less those of the original text alone. That collapses where the two texts' speech nears
        // the predictor's 60 s: after 55 s of speech it gave 99 and 141 frames where the texts alone took 123 and 187,
        // and the CER rose to 53.9% from their 6.4% (v5-Small-MF, int8, 2026-12-16). The longer of the two is kept.
        if (continuation) {
            const float joined = predicted - Duration::sum(duration_->token_frames(before, before_state, summary, c.caption, c.style));
            predicted = std::max(joined, Duration::sum(duration_->token_frames(own, own_state, summary, c.caption, c.style)));
        }
    }
    if (!prepared_hit) out.predicted_frames = predicted;
    const Length length = prepared_hit ? prepared_->taken : duration_->length(r.length, predicted, continuation);
    if (frees() && duration_) {
        duration_.reset();
        trim_memory();
    }
    out.frames = length.frames;
    if (r.cancelled && r.cancelled()) return {};

    // The most recent history the model keeps, and of it what fits the training clip with the new speech, as the
    // runtime's _load_history() and _crop_histories() keep them.
    // The latent's last frames that the prefix encoder and the codec read, the history.
    std::vector<float> history;
    int64_t context = 0;
    if (continuation) {
        scope.emplace(out.stages, Stage::History);
        int64_t kept = 0;
        const auto needed = [&](int64_t total) {
            const int64_t recent = std::min(total, prefix_max_frames_);
            kept = std::max<int64_t>(0, std::min(recent, clip_frames_ - length.frames));
            // The runtime decodes a continuation after the last second of its history, which the decoder's receptive
            // field reaches, and leaves that second out of the audio.
            context = std::min(recent, decode_frames_);
            return std::max(kept, context);
        };
        int64_t total = 0;
        history = encode_history(*r.preceding, needed, total);
        if (kept > 0) {
            if (!prefix_) prefix_.emplace(m_, k_, "prefix");
            c.prefix = prefix_->states(std::vector<float>(history.end() - (std::ptrdiff_t) (kept * latent_dim_), history.end()));
            c.prefix_tokens = (int64_t) c.prefix.size() / prefix_->dim();
            c.prefix_patch = prefix_->patch_size();
        }
        c.target_start = kept;
        if (frees()) {
            prefix_.reset();
            encoder_.reset();
            if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
            trim_memory();
        }
        if (r.cancelled && r.cancelled()) return {};
    }

    scope.emplace(out.stages, Stage::Prepare);
    const size_t n = (size_t) length.frames * latent_dim_, m = guidance.speaker_noise ? voice.speaker.size() : 0;
    std::vector<float> x = r.noise, draw = r.speaker_draw;
    if (x.empty()) {
        // The runtime draws the speaker's noise after the latent's from the same generator.
        x = gaussian_noise(r.seed, n + m);
        draw.assign(x.begin() + (std::ptrdiff_t) n, x.end());
        x.resize(n);
    }
    if (x.size() != n || draw.size() != m) throw std::runtime_error("the noise given does not have the length's frames, or its speaker noise the voice's size");
    if (guidance.speaker_noise) c.speaker_noise = speaker_noise(draw, voice.speaker);
    if (!dit_ && precompute_modulations() && modulations_ && modulations_->empty()) {
        Dit::precompute_modulations(m_, dit_k_, *modulations_,
                                    Sampler::schedule(sampler_config_, sampler_config_.default_steps));
    }
    build_dit();
    // Adaptive Low keeps the voice's speaker keys and values between requests: the same voice's prepare then
    // neither packs the speaker projections nor applies them. Keyed by a hash of the voice's condition, so a
    // different voice replaces them and never reads another's.
    uint64_t voice_hash = 0;
    const Dit::Prepared * speaker_kv = nullptr;
    if (adaptive() && reference && voice.tokens > 0) {
        voice_hash = hash_of(voice);
        if (speaker_kv_ && speaker_kv_->voice_hash == voice_hash) speaker_kv = &speaker_kv_->prepared;
    }
    const Dit::Prepared prepared = dit_->prepare(c, speaker_kv);
    if (adaptive() && reference && voice.tokens > 0 && !speaker_kv) {
        SpeakerKv kv;
        kv.voice_hash = voice_hash;
        kv.prepared.tokens[Dit::Prepared::Speaker] = prepared.tokens[Dit::Prepared::Speaker];
        kv.prepared.blocks.resize(prepared.blocks.size());
        for (size_t i = 0; i < prepared.blocks.size(); i++) {
            kv.prepared.blocks[i].k[Dit::Prepared::Speaker] = prepared.blocks[i].k[Dit::Prepared::Speaker];
            kv.prepared.blocks[i].v[Dit::Prepared::Speaker] = prepared.blocks[i].v[Dit::Prepared::Speaker];
            kv.bytes += (int64_t) (kv.prepared.blocks[i].k[Dit::Prepared::Speaker].size() +
                                   kv.prepared.blocks[i].v[Dit::Prepared::Speaker].size()) * 4;
        }
        speaker_kv_ = std::move(kv);
    }
    out.text_seconds = seconds_since(t0);
    if (release_condition_projections() && frees()) dit_->release_condition_projections();

    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Sampling);
    x = sampler_->sample(prepared, std::move(x), length.frames, steps, guidance, c.untagged_tokens > 0, r.cancelled);
    // The times are kept, so a held DiT need not keep the weights that made them.
    dit_->release_modulation();
    if (frees()) {
        if (adaptive()) {
            // The DiT's packed layers become the retained subset, trimmed now so the decoder stage's peak carries
            // only the budget's share; the decoder's own size is reserved, as it outranks the subset.
            dit_retained_.emplace(dit_->linears());
            sampler_.reset();
            dit_.reset();
            // Reserve only what the final trim would actually keep ahead of the subset: at a small budget the
            // decoder or the speaker keys do not fit at all, and reserving them would waste the whole cap.
            int64_t reserved = 0;
            const int64_t cap = budget_cap_bytes();
            const auto reserve = [&](int64_t bytes) {
                if (reserved + bytes <= cap) reserved += bytes;
            };
            reserve(modulation_bytes());
            if (speaker_kv_) reserve(speaker_kv_->bytes);
            reserve(condition_cache_bytes());
            if (prepared_) reserve(prepared_->bytes());
            reserve(last_decoder_bytes_);
            trim_dit_subset(std::max<int64_t>(0, budget_cap_bytes() - reserved));
        } else {
            sampler_.reset();
            dit_.reset();
        }
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
    out.sampling_seconds = seconds_since(t0);
    if (r.cancelled && r.cancelled()) return {};

    int64_t samples = length.samples;
    if (!tail.keep) {
        const int flat = flattening_point(tail, x, length.frames, latent_dim_);
        if (flat > 0) samples = std::min(samples, (int64_t) flat * codec_hop_);
    }
    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Codec);
    Codec & codec = this->codec(r.decoder);
    // The samples before the cut depend on no frame beyond the codec's reach past it, so the rest is not decoded.
    const int decoded = std::min(length.frames, (int) ((samples + codec.hop() - 1) / codec.hop()) + codec.reach());
    x.resize((size_t) decoded * latent_dim_);
    if (context > 0) x.insert(x.begin(), history.end() - (std::ptrdiff_t) (context * latent_dim_), history.end());
    const int64_t skip = context * codec.hop();
    int64_t sent = 0, skipped = 0;
    Codec::Emit emit;
    if (send) {
        emit = [&](const float * p, int64_t n) {
            const int64_t drop = std::min(n, skip - skipped);
            skipped += drop;
            p += drop;
            n = std::min(n - drop, samples - sent);
            if (n > 0) send(p, n);
            sent += std::max<int64_t>(n, 0);
        };
    }
    out.samples = codec.decode(x, nullptr, emit, r.cancelled);
    if (skip > 0) out.samples.erase(out.samples.begin(), out.samples.begin() + (std::ptrdiff_t) std::min<int64_t>(skip, (int64_t) out.samples.size()));
    if (frees()) {
        if (adaptive()) {
            last_decoder_ = r.decoder;
            settle();
        } else {
            codec.release_buffers();
            codec_.reset();
            distilled_.clear();
            trim_memory();
        }
    }
    ending.done();
    out.codec_seconds = seconds_since(t0);
    if (r.cancelled && r.cancelled()) return {};
    out.samples.resize((size_t) samples);
    scope.reset();
    return out;
}

}  // namespace irodori
