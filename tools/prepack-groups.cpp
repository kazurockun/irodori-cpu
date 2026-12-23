#include "prepack.h"

#include <cstdio>

#include "server.h"

#if defined(__linux__) && defined(__x86_64__)
#include <atomic>
#include <mutex>

#include "codec.h"
#include "dit.h"
#include "prepack-file.h"
#endif

namespace irodori {

#if defined(__linux__) && defined(__x86_64__)
namespace {

using namespace prepack;

// A group is opened at most once, shared across lanes. No mapping survives
// here: the Packed objects alone own and account for the mapped pages.
struct Slot {
    std::once_flag once;
    std::unique_ptr<Group> group;
    std::atomic<bool> failed{false};
    std::atomic<unsigned long long> hits{0};

    void disable(const std::string & name) {
        if (!failed.exchange(true)) std::fprintf(stderr, "prepack: %s unavailable, using ordinary pack\n", name.c_str());
    }

    template<class Open>
    bool ready(const std::string & name, const Open & open) {
        std::call_once(once, [&] {
            try {
                group = open();
            } catch (...) {
                disable(name);
            }
        });
        return !failed.load();
    }
};

struct LinearGroup : Slot {
    std::string name;
    std::vector<Tensor> weights;

    void add(const Tensor & w) {
        check(w.ne.size() == 2);
        weights.push_back(w);
    }

    bool prepare(const Store & store, const Kernels & k) {
        return ready(name, [&] {
            Plan plan(name);
            for (const Tensor & w : weights) plan.add(store, w, "", w.ne[0], w.ne[1], 1);
            plan.layout(store);
            return std::make_unique<Group>(store, std::move(plan), [&](const Emit & emit) {
                for (const Tensor & w : weights) {
                    Packed p;
                    k.pack({w.type, w.data, w.ne[0], w.ne[1], 1}, Format::Int8, p);
                    emit(p);
                    store.model.release(w);
                }
            });
        });
    }
};

void linears(LinearGroup & group, const Gguf & model) {
    if (group.name == "heads") {
        group.add(model.tensor("dit.in_proj.weight"));
        const Tensor & w = model.tensor("dit.out_proj.weight");
        if (flow_of(model) != Flow::Pdd) {
            group.add(w);
        } else {
            const auto steps = model.u64("irodori-tts.sampler.default_steps");
            check(steps > 0 && steps <= 256 && w.ne.size() == 2);
            for (int i = 0; i < int(steps); ++i) group.add(pdd_head(w, int(steps), i));
        }
        return;
    }
    const auto layers = model.u64("irodori-tts.dit.num_layers");
    check(layers > 0 && layers <= 128);
    for (uint64_t i = 0; i < layers; ++i) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        if (group.name == "dit") {
            for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_o", "attn_gate", "attn_k_text", "attn_v_text",
                                   "ffn_gate", "ffn_up", "ffn_down"}) group.add(model.tensor(b + w));
        } else {
            group.add(model.tensor(b + "attn_k_" + group.name));
            group.add(model.tensor(b + "attn_v_" + group.name));
        }
    }
}

template<class Visit>
void visit_weights(CodecConv & c, const Visit & visit) {
    if (c.spectrum.empty() && c.products.empty()) visit(c.w, "");
    for (size_t i = 0; i < c.spectrum.size(); ++i) visit(c.spectrum[i], ":bin" + std::to_string(i));
    for (size_t i = 0; i < c.products.size(); ++i) visit(c.products[i], ":product" + std::to_string(i));
}

class Cache final : public WeightCache {
public:
    Cache(const Gguf & model, const Kernels & k, const CommandLine & o)
        : store_(model, k, o.precision, o.prepack_dir, o.prepack_verify == "full", o.prepack == "auto"),
          parallel_pack_(o.parallel_pack) {
        if (o.precision.codec == Precision::Int8) {
            for (const auto & decoder : codec_decoders(model)) decoders_.try_emplace(decoder);
        }
        if (o.precision.dit != Precision::Int8) return;
        for (const std::string name : {"dit", "heads", "speaker", "caption", "style", "prefix"}) {
            if (name != "dit" && name != "heads" && !model.has_tensor("dit.blk.0.attn_k_" + name)) continue;
            LinearGroup & g = groups_[name];
            g.name = name;
            try {
                linears(g, model);
                for (size_t i = 0; i < g.weights.size(); ++i) {
                    check(index_.emplace(g.weights[i].name, std::make_pair(&g, i)).second);
                }
                // Keep fast/read startup independent of the size of the packed DiT.
                if (name == "dit" && (store_.full || store_.generate)) g.prepare(store_, k);
            } catch (...) {
                g.disable(name);
            }
        }
    }

    ~Cache() override {
        for (const auto & [name, g] : groups_) report(name, g);
        for (const auto & [name, g] : decoders_) report(name, g);
    }

    bool load(const Gguf & m, const Kernels & k, const Tensor & w, Format format, Packed & dest) const noexcept override {
        if (format != Format::Int8 || !store_.matches(m, k)) return false;
        const auto it = index_.find(w.name);
        if (it == index_.end()) return false;
        LinearGroup & g = *it->second.first;
        const size_t index = it->second.second;
        try {
            const Tensor & expected = g.weights[index];
            // PDD heads are temporary views. Match their exact GGUF byte range.
            check(w.data == expected.data && w.bytes == expected.bytes && w.type == expected.type && w.ne == expected.ne);
            if (g.failed || !g.prepare(store_, k)) return false;
            dest = g.group->load(index);
            ++g.hits;
            return true;
        } catch (...) {
            g.disable(g.name);
            return false;
        }
    }

    bool load_decoder(const Gguf & m, const Kernels & k, const std::string & decoder, const Convolutions & layers,
                      std::map<std::string, CodecConv> & dest) const noexcept override {
        if (!store_.matches(m, k)) return false;
        const auto it = decoders_.find(decoder);
        if (it == decoders_.end() || it->second.failed) return false;
        Slot & slot = it->second;
        try {
            std::map<std::string, CodecConv> convs;
            std::vector<Packed *> targets;
            for (const auto & [name, use] : layers) {
                auto & c = convs.try_emplace(name, m, k, name, use, CodecConv::Init::ShapeOnly).first->second;
                visit_weights(c, [&](Packed & p, const std::string &) { targets.push_back(&p); });
            }
            if (!slot.ready(decoder, [&] {
                Plan plan("decoder." + decoder);
                for (const auto & layer : layers) {
                    const Tensor & t = m.tensor(layer.first + ".weight");
                    visit_weights(convs.at(layer.first), [&](Packed & p, const std::string & suffix) {
                        check(p.format == Format::Int8);
                        plan.add(store_, t, suffix, p.in, p.out, p.k);
                    });
                }
                plan.layout(store_);
                return std::make_unique<Group>(store_, std::move(plan), [&](const Emit & emit) {
                    CodecConv::ScratchScope scratch_scope(parallel_pack_);
                    for (const auto & [name, use] : layers) {
                        CodecConv c(m, k, name, use, CodecConv::Init::Pack, parallel_pack_);
                        visit_weights(c, [&](Packed & p, const std::string &) { emit(p); });
                    }
                });
            })) return false;
            slot.group->load_decoder(targets);
            dest.swap(convs);
            ++slot.hits;
            return true;
        } catch (...) {
            slot.disable(decoder);
            return false;
        }
    }

private:
    static void report(const std::string & name, const Slot & g) {
        if (g.group) std::fprintf(stderr, "prepack: %s mapped %llu times\n", name.c_str(), g.hits.load());
    }

    Store store_;
    bool parallel_pack_ = false;
    std::map<std::string, LinearGroup> groups_;
    std::map<std::string, std::pair<LinearGroup *, size_t>> index_;
    mutable std::map<std::string, Slot> decoders_;
};

}  // namespace
#endif

std::shared_ptr<const WeightCache> open_prepack(const Gguf & model, const Kernels & k, const CommandLine & o) {
    if (!o.low_memory || o.prepack == "off") return {};
#if defined(__linux__) && defined(__x86_64__)
    try {
        return std::make_shared<Cache>(model, k, o);
    } catch (...) {
        // The original GGUF and the ordinary pack path remain authoritative.
    }
#else
    (void) model;
    (void) k;
#endif
    std::fprintf(stderr, "prepack: unavailable, using ordinary pack\n");
    return {};
}

}  // namespace irodori
