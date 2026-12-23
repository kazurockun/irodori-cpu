#include "dit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "linear.h"
#include "parallel.h"
#include "stages.h"

namespace irodori {

/*
 * The latent attends to itself, then to the text (or the text without its tags), the speaker, the voice caption, the
 * style and a continuation's preceding speech, in one softmax over the concatenated keys. Each head's query and key get
 * their own RMSNorm; RoPE on neighbouring pairs turns only the first half of the heads, since the official model splits
 * the head axis rather than the channels: the latent's own queries and keys at their frames, which follow the preceding
 * speech's, and the preceding speech's keys at each patch's first frame. The other conditions' keys carry no position.
 * Every branch attends to the preceding speech. The branches of a step share every matrix product, as rows of one batch,
 * and part only in the keys each attends to.
 */

namespace {

std::vector<float> timestep_embedding(float t, int64_t dim) {
    const int64_t half = dim / 2;
    const float log_base = std::log(10000.0f);
    std::vector<float> out((size_t) dim);
    for (int64_t i = 0; i < half; i++) {
        const float frequency = 1000.0f * std::exp(-log_base * (float) i / (float) half);
        out[(size_t) i] = std::cos(t * frequency);
        out[(size_t) (half + i)] = std::sin(t * frequency);
    }
    return out;
}

const char * const kSectionWeights[] = {"text", "text", "speaker", "speaker", "caption", "style", "prefix"};

std::vector<float> condition_of(const Linears & linears, int64_t timestep_dim, bool meanflow, float t, float delta) {
    auto mlp3 = [&](const std::string & p, std::vector<float> x) {
        for (int i = 0; i < 3; i++) {
            x = linears.apply(p + "." + std::to_string(i), x, 1);
            if (i < 2) {
                for (float & v : x) v = silu(v);
            }
        }
        return x;
    };
    std::vector<float> c = mlp3("dit.cond", timestep_embedding(t, timestep_dim));
    if (meanflow) {
        const std::vector<float> d = mlp3("dit.delta_cond", timestep_embedding(delta, timestep_dim));
        for (size_t i = 0; i < c.size(); i++) c[i] += d[i];
    }
    return c;
}

std::vector<Dit::Modulation> modulations_of(const Linears & linears, int64_t dim, int64_t layers, int64_t timestep_dim,
                                            bool meanflow, float t, float delta) {
    const std::vector<float> c = condition_of(linears, timestep_dim, meanflow, t, delta);
    std::vector<Dit::Modulation> mods((size_t) layers);
    auto part = [&](const std::string & p, int k) {
        const std::vector<float> base(c.begin() + k * dim, c.begin() + (k + 1) * dim);
        std::vector<float> x = base;
        for (float & v : x) v = silu(v);
        std::vector<float> out = linears.apply(p + ".up.weight", linears.apply(p + ".down", x, 1), 1);
        for (int64_t i = 0; i < dim; i++) out[(size_t) i] += base[(size_t) i];
        return out;
    };
    for (int64_t i = 0; i < layers; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        Dit::Modulation & m = mods[(size_t) i];
        m.attn_shift = part(b + "attn_ada.shift", 0);
        m.attn_scale = part(b + "attn_ada.scale", 1);
        m.attn_gate = part(b + "attn_ada.gate", 2);
        m.ffn_shift = part(b + "ffn_ada.shift", 0);
        m.ffn_scale = part(b + "ffn_ada.scale", 1);
        m.ffn_gate = part(b + "ffn_ada.gate", 2);
        for (float & v : m.attn_gate) v = std::tanh(v);
        for (float & v : m.ffn_gate) v = std::tanh(v);
    }
    return mods;
}

void add_modulation_layers(Linears & linears, int64_t layers, bool meanflow) {
    for (int i = 0; i < 3; i++) {
        linears.add("dit.cond." + std::to_string(i));
        if (meanflow) linears.add("dit.delta_cond." + std::to_string(i));
    }
    for (int64_t i = 0; i < layers; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        for (const char * ada : {"attn_ada", "ffn_ada"}) {
            for (const char * part : {"shift", "scale", "gate"}) {
                const std::string p = b + ada + "." + part;
                linears.add(p + ".down");
                linears.add(p + ".up.weight", p + ".up.bias");
            }
        }
    }
}


/** RoPE's angle of pair j of a head of `head_dim` at position `at`, as the DiT's table and the prefix's keys take it. */
float rope_angle(float theta, int64_t j, int64_t head_dim, int64_t at) {
    return (float) at * std::pow(theta, -2.0f * (float) j / (float) head_dim);
}

}  // namespace

Flow flow_of(const Gguf & m) {
    const std::string & flow = m.str("irodori-tts.flow");
    if (flow == "meanflow") return Flow::MeanFlow;
    if (flow == "rf_velocity") return Flow::Rf;
    if (flow == "pdd") return Flow::Pdd;
    throw std::runtime_error("irodori-tts.flow is " + flow + "; only meanflow, rf_velocity and pdd are supported");
}

Tensor pdd_head(Tensor t, int steps, int i) {
    if (steps <= 0 || i < 0 || i >= steps || t.ne.empty() || t.ne.back() % steps || t.bytes % steps)
        throw std::runtime_error("invalid PDD head");
    t.name += "." + std::to_string(i);
    t.ne.back() /= steps;
    t.bytes /= steps;
    t.data = static_cast<const uint8_t *>(t.data) + i * t.bytes;
    return t;
}

Dit::Dit(const Gguf & model, const Kernels & kernels, Modulations * cache, bool lazy_conditions, Linears * adopt,
         const std::shared_ptr<const WeightCache> & prepack)
    : m_(model), k_(kernels), linears_(adopt ? *adopt : Linears(model, kernels, Linears::Use::EachStep, prepack)), cache_(cache),
      lazy_conditions_(lazy_conditions) {
    flow_ = flow_of(m_);
    dim_ = (int64_t) m_.u64("irodori-tts.dit.dim");
    heads_ = (int64_t) m_.u64("irodori-tts.dit.num_heads");
    layers_ = (int64_t) m_.u64("irodori-tts.dit.num_layers");
    timestep_dim_ = (int64_t) m_.u64("irodori-tts.dit.timestep_dim");
    latent_dim_ = (int64_t) m_.u64("irodori-tts.latent_dim");
    eps_ = (float) m_.f64("irodori-tts.norm_eps");
    theta_ = (float) m_.f64("irodori-tts.rope_theta");
    if (dim_ % heads_ != 0 || heads_ % 2 != 0) throw std::runtime_error("the DiT's heads do not divide its width in two");

    if (!cache_) add_modulation(linears_);
    linears_.add("dit.in_proj.weight", "dit.in_proj.bias");
    if (flow_ == Flow::Pdd) {
        // PDD's channel s * latent_dim + d is channel d of step s. Pack only that step's rows together, before
        // the kernels pad the output channels to their tile width.
        const int steps = (int) m_.u64("irodori-tts.sampler.default_steps");
        const Tensor & w = m_.tensor("dit.out_proj.weight"), & b = m_.tensor("dit.out_proj.bias");
        if (steps <= 0 || w.ne.size() != 2 || w.ne[0] != dim_ || w.ne[1] != steps * latent_dim_ ||
            b.ne.size() != 1 || b.ne[0] != w.ne[1]) {
            throw std::runtime_error("dit.out_proj must have one PDD head per step");
        }
        for (int i = 0; i < steps; i++) {
            const Tensor bias = pdd_head(b, steps, i);
            linears_.add(pdd_head(w, steps, i), &bias);
        }
    } else {
        linears_.add("dit.out_proj.weight", "dit.out_proj.bias");
    }
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_o", "attn_gate", "attn_k_text", "attn_v_text",
                               "ffn_gate", "ffn_up", "ffn_down"}) {
            linears_.ensure(b + w);
        }
        if (!lazy_conditions_) {
            for (const char * w : {"attn_k_speaker", "attn_v_speaker", "attn_k_caption", "attn_v_caption", "attn_k_style",
                                   "attn_v_style"}) {
                if (m_.has_tensor(b + w)) linears_.ensure(b + w);
            }
        }
        linears_.add_norm(b + "q_norm");
        linears_.add_norm(b + "k_norm");
    }
    linears_.add_norm("dit.out_norm");
}

void Dit::add_modulation(Linears & linears) const { add_modulation_layers(linears, layers_, meanflow()); }

void Dit::release_condition_projections() {
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        for (const char * w : {"attn_k_text", "attn_v_text", "attn_k_speaker", "attn_v_speaker", "attn_k_caption",
                               "attn_v_caption", "attn_k_style", "attn_v_style"}) {
            if (linears_.has(b + w)) linears_.erase(b + w);
        }
    }
}

void Dit::prepare_modulations(const std::vector<float> & times) {
    for (size_t i = 0; i + 1 < times.size(); i++) modulation(times[i], times[i] - times[i + 1]);
    release_modulation();
}

void Dit::precompute_modulations(const Gguf & model, const Kernels & kernels, Modulations & cache,
                                 const std::vector<float> & times) {
    const bool meanflow = flow_of(model) == Flow::MeanFlow;
    const int64_t dim = (int64_t) model.u64("irodori-tts.dit.dim");
    const int64_t layers = (int64_t) model.u64("irodori-tts.dit.num_layers");
    const int64_t timestep_dim = (int64_t) model.u64("irodori-tts.dit.timestep_dim");
    Linears linears(model, kernels, Linears::Use::EachStep);
    add_modulation_layers(linears, layers, meanflow);
    for (size_t i = 0; i + 1 < times.size(); i++) {
        const float t = times[i], delta = meanflow ? times[i] - times[i + 1] : 0;
        if (!cache.count({t, delta})) {
            cache.emplace(std::make_pair(t, delta), modulations_of(linears, dim, layers, timestep_dim, meanflow, t, delta));
        }
    }
}

const Linears & Dit::modulation_linears() const {
    if (!cache_) return linears_;
    if (!mod_) {
        // Kept once every layer is in it, as a set that lacks one would be taken for whole by the next request.
        Linears whole(m_, k_, Linears::Use::EachStep);
        add_modulation(whole);
        mod_.emplace(std::move(whole));
    }
    return *mod_;
}

std::vector<float> Dit::condition(float t, float delta) const {
    return condition_of(modulation_linears(), timestep_dim_, meanflow(), t, delta);
}

const std::vector<Dit::Modulation> & Dit::modulation(float t, float delta) {
    if (!meanflow()) delta = 0;
    const auto key = std::make_pair(t, delta);
    Modulations & cache = cache_ ? *cache_ : modulations_;
    const auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::vector<Modulation> mods = modulations_of(modulation_linears(), dim_, layers_, timestep_dim_, meanflow(), t, delta);
    // A request's steps visit each time once; the map holds one sentence's, or with a cache (368 KiB a time on v5)
    // the times of the few schedules the requests take.
    if (cache.size() > (cache_ ? 32u : 256u)) cache.clear();
    return cache.emplace(key, std::move(mods)).first->second;
}

Dit::Prepared Dit::prepare(const Conditions & c, const Prepared * speaker_kv) {
    Prepared p;
    const std::vector<float> * rows[] = {&c.text, &c.untagged, &c.speaker, &c.speaker_noise, &c.caption, &c.style, &c.prefix};
    const int64_t tokens[] = {c.text_tokens, c.untagged_tokens, c.speaker_tokens, c.speaker_noise.empty() ? 0 : c.speaker_tokens,
                              c.caption_tokens, c.style_tokens, c.prefix_tokens};
    for (int s = 0; s < Prepared::Sections; s++) {
        p.tokens[s] = tokens[s];
        if (tokens[s] > 0 && !m_.has_tensor("dit.blk.0.attn_k_" + std::string(kSectionWeights[s]))) {
            throw std::logic_error(std::string("the DiT has no keys of the ") + kSectionWeights[s] + " condition");
        }
    }
    p.target_start = c.target_start;
    if (c.prefix_tokens > 0 && !prefix_) {
        Linears whole(m_, k_, Linears::Use::EachStep, linears_.cache());
        for (int64_t i = 0; i < layers_; i++) {
            const std::string b = "dit.blk." + std::to_string(i) + ".";
            whole.add(b + "attn_k_prefix");
            whole.add(b + "attn_v_prefix");
        }
        prefix_.emplace(std::move(whole));
    }
    if (lazy_conditions_) {
        for (int s = 0; s < Prepared::Sections; s++) {
            if (tokens[s] == 0 || s == Prepared::Text || s == Prepared::Untagged || s == Prepared::Prefix) continue;
            if (s == Prepared::Speaker && speaker_kv) continue;
            for (int64_t i = 0; i < layers_; i++) {
                const std::string b = "dit.blk." + std::to_string(i) + ".";
                linears_.ensure(b + "attn_k_" + kSectionWeights[s]);
                linears_.ensure(b + "attn_v_" + kSectionWeights[s]);
            }
        }
    }
    const int64_t head_dim = dim_ / heads_;
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        const float * k_norm = linears_.norm(b + "k_norm").data();
        Prepared::Block block;
        for (int s = 0; s < Prepared::Sections; s++) {
            const int64_t n = tokens[s];
            if (n == 0) continue;
            if (s == Prepared::Speaker && speaker_kv) {
                block.k[s] = speaker_kv->blocks[(size_t) i].k[s];
                block.v[s] = speaker_kv->blocks[(size_t) i].v[s];
                continue;
            }
            const std::string name = kSectionWeights[s];
            (s == Prepared::Prefix ? *prefix_ : linears_).apply_group(*rows[s], n, {{b + "attn_k_" + name, &block.k[s]}, {b + "attn_v_" + name, &block.v[s]}});
            std::vector<float> & ks = block.k[s];
            rms_norm(ks.data(), n * heads_, head_dim, eps_);
            for (int64_t r = 0; r < n * heads_; r++) {
                for (int64_t d = 0; d < head_dim; d++) ks[(size_t) (r * head_dim + d)] *= k_norm[(r % heads_) * head_dim + d];
            }
            if (s != Prepared::Prefix) continue;
            for (int64_t t = 0; t < n; t++) {
                for (int64_t h = 0; h < heads_ / 2; h++) {
                    float * v = &ks[(size_t) ((t * heads_ + h) * head_dim)];
                    for (int64_t j = 0; j < head_dim / 2; j++) {
                        const float angle = rope_angle(theta_, j, head_dim, t * c.prefix_patch);
                        const float cs = std::cos(angle), sn = std::sin(angle), x0 = v[2 * j], x1 = v[2 * j + 1];
                        v[2 * j] = x0 * cs - x1 * sn;
                        v[2 * j + 1] = x0 * sn + x1 * cs;
                    }
                }
            }
        }
        p.blocks.push_back(std::move(block));
    }
    return p;
}

std::vector<float> Dit::velocity(const std::vector<float> & x_in, int64_t s, Step step, const Prepared & p,
                                 const std::vector<Branch> & branches, const SpeakerScale & scale, const Block & block) {
    if ((int64_t) x_in.size() != s * latent_dim_) throw std::logic_error("the latent is not [frames, latent_dim]");
    const std::vector<Modulation> & mods = modulation(step.t, step.delta);
    const int64_t head_dim = dim_ / heads_, half = heads_ / 2, nb = (int64_t) branches.size(), rows_all = nb * s;
    const float attention_scale = 1.0f / std::sqrt((float) head_dim);

    // RoPE's angles, cached for the sentence's frames: interleaved [cos, sin] for pair j at the latent's frame f, which
    // follows a continuation's preceding speech.
    if (rope_frames_ != s || rope_start_ != p.target_start) {
        rope_.resize((size_t) (s * head_dim));
        for (int64_t f = 0; f < s; f++) {
            float * rp = &rope_[(size_t) (f * head_dim)];
            for (int64_t j = 0; j < head_dim / 2; j++) {
                const float angle = rope_angle(theta_, j, head_dim, p.target_start + f);
                rp[2 * j] = std::cos(angle);
                rp[2 * j + 1] = std::sin(angle);
            }
        }
        rope_frames_ = s;
        rope_start_ = p.target_start;
    }
    auto rows = [&](const auto & f) {
        parallel_for((rows_all + 15) / 16, [&](int64_t c) {
            for (int64_t r = c * 16; r < std::min(rows_all, c * 16 + 16); r++) f(r);
        });
    };
    // The sections each branch attends to after the latent's own keys, in the official order.
    std::vector<std::vector<int>> sections((size_t) nb);
    for (int64_t b = 0; b < nb; b++) {
        const Branch & br = branches[(size_t) b];
        std::vector<int> & list = sections[(size_t) b];
        if (br.text) list.push_back(br.tags || p.tokens[Prepared::Untagged] == 0 ? Prepared::Text : Prepared::Untagged);
        if (br.speaker == Branch::Speaker::Kept) list.push_back(Prepared::Speaker);
        if (br.speaker == Branch::Speaker::Noise) list.push_back(Prepared::SpeakerNoise);
        if (br.caption) list.push_back(Prepared::Caption);
        if (br.style) list.push_back(Prepared::Style);
        if (p.tokens[Prepared::Prefix] > 0) list.push_back(Prepared::Prefix);
        if (br.speaker == Branch::Speaker::Noise && p.tokens[Prepared::SpeakerNoise] == 0) throw std::logic_error("a branch attends to speaker noise that was not given");
    }

    std::vector<float> x = linears_.apply("dit.in_proj.weight", x_in, s);
    auto & y = buf_y_, & h = buf_h_, & q = buf_q_, & k = buf_k_, & v = buf_v_, & g = buf_g_, & a = buf_a_, & u = buf_u_;
    y.resize((size_t) (rows_all * dim_));
    auto apply = [&](const std::string & name, const std::vector<float> & in, std::vector<float> & out) {
        linears_.apply_into(name, in, rows_all, out);
    };
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        const Modulation & m = mods[(size_t) i];
        const Prepared::Block & pb = p.blocks[(size_t) i];
        const RmsModulate attn_mod{eps_, m.attn_shift.data(), m.attn_scale.data()};
        // The branches part in the first block's attention: up to it they are one latent, whose projections they share.
        const int64_t rows_in = i == 0 ? s : rows_all;
        linears_.apply_group(x, rows_in, {{b + "attn_q", &q}, {b + "attn_k", &k}, {b + "attn_v", &v}, {b + "attn_gate", &g}},
                             &attn_mod, &h);
        const float * q_norm = linears_.norm(b + "q_norm").data(), * k_norm = linears_.norm(b + "k_norm").data();
        k_.qk_norm_rope(q.data(), k.data(), rows_in, s, heads_, half, head_dim, eps_, q_norm, k_norm, rope_.data());
        const bool scaling = i < scale.layers && scale.factor != 1;
        for (int64_t br = 0; br < nb; br++) {
            const size_t start = (size_t) (br * s * dim_), from = i == 0 ? 0 : start;
            KvSegment segs[1 + Prepared::Sections];
            int n_segs = 0;
            segs[n_segs++] = {k.data() + from, v.data() + from, s, 1.0f};
            int64_t tokens = s;
            for (int section : sections[(size_t) br]) {
                const int64_t len = p.tokens[section];
                const float sf = scaling && (section == Prepared::Speaker || section == Prepared::SpeakerNoise) ? scale.factor : 1.0f;
                segs[n_segs++] = {pb.k[section].data(), pb.v[section].data(), len, sf};
                tokens += len;
            }
            count_macs(2.0 * s * tokens * dim_);
            const auto attention = k_.attention_precision == Precision::BF16 ? k_.attention_bf16 : k_.attention;
            attention(q.data() + from, s, segs, n_segs, heads_, head_dim, attention_scale, y.data() + start);
            k_.sigmoid_gate(y.data() + start, g.data() + from, s * dim_);
        }
        if (i == 0) {
            x.resize((size_t) (rows_all * dim_));
            for (int64_t br = 1; br < nb; br++) std::copy_n(x.begin(), s * dim_, x.begin() + br * s * dim_);
        }
        apply(b + "attn_o", y, q);
        k_.add_gated(x.data(), q.data(), m.attn_gate.data(), rows_all, dim_);

        const RmsModulate ffn_mod{eps_, m.ffn_shift.data(), m.ffn_scale.data()};
        linears_.apply_group(x, rows_all, {{b + "ffn_gate", &a}, {b + "ffn_up", &u}}, &ffn_mod, &h);
        k_.swiglu(a.data(), u.data(), (int64_t) a.size());
        apply(b + "ffn_down", a, q);
        k_.add_gated(x.data(), q.data(), m.ffn_gate.data(), rows_all, dim_);
        if (block) block((int) i, x);
    }
    const float * out_norm = linears_.norm("dit.out_norm").data();
    rows([&](int64_t r) {
        float * xr = &x[(size_t) (r * dim_)];
        rms_norm(xr, 1, dim_, eps_);
        for (int64_t c = 0; c < dim_; c++) xr[c] *= out_norm[c];
    });
    if (flow_ == Flow::Pdd) return linears_.apply("dit.out_proj.weight." + std::to_string(step.index), x, rows_all);
    return linears_.apply("dit.out_proj.weight", x, rows_all);
}

}  // namespace irodori
