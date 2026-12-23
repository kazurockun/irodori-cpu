#pragma once

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "weight-cache.h"

namespace irodori {


/** A model's linear layers, each packed once for the kernels at their precision and applied to rows of activations. */
class Linears {
public:
    enum class Use { Once, EachStep };

    Linears(const Gguf & model, const Kernels & kernels, Use use, const std::shared_ptr<const WeightCache> & cache = {})
        : m_(model), k_(kernels), use_(use), cache_(cache), packed_(std::make_shared<Shared>()) {
        packed_->model = &model;
    }

    const std::shared_ptr<const WeightCache> & cache() const { return cache_; }

    /**
     * With --transpose-on-use (transpose_on_use()) and a set that takes them (Kernels::transposes_q8), the Q8_0
     * layers of Use::Once added after this are left in the file's blocks rather than packed, and their file pages are
     * released when the last copy of these layers is dropped (or a layer erased) instead of when it is packed. For the
     * layers a low-memory stage builds for each request and drops after: the text, caption and style encoders' and the
     * duration predictor's. Otherwise nothing changes.
     */
    void read_q8_in_place() { in_place_q8_ = use_ == Use::Once && transpose_on_use() && k_.transposes_q8; }

    /**
     * The layer whose weight, ne = [in, out], is the tensor `weight`, with the tensor `bias` or none. It is there once
     * it is whole: an add() that throws leaves no layer of the name, or the one it would have replaced.
     */
    void add(const std::string & weight, const std::string & bias = "");
    void add(const Tensor & weight, const Tensor * bias);

    /** Whether the layer `weight` is packed; ensure() packs it where it is not, for a layer only some requests use. */
    bool has(const std::string & weight) const { return packed_->layers.count(weight) > 0; }
    void ensure(const std::string & weight, const std::string & bias = "") {
        if (!has(weight)) add(weight, bias);
    }

    /** Copies an F32 norm vector out of the file while packing adjacent layers so later requests never re-fault it. */
    void add_norm(const std::string & name);
    const std::vector<float> & norm(const std::string & name) const { return packed_->norms.at(name); }

    /** y[rows, out] = x[rows, in] W^T + bias, for the layer added by its weight's name. */
    std::vector<float> apply(const std::string & weight, const std::vector<float> & x, int64_t rows) const;

    /** Same product into a reusable output buffer, separate from x. */
    void apply_into(const std::string & weight, const std::vector<float> & x, int64_t rows, std::vector<float> & y) const;

    /** Several linear layers sharing one input x[rows, in], optionally fused with RMSNorm + AdaLN modulation. */
    void apply_group(const std::vector<float> & x, int64_t rows,
                     std::initializer_list<std::pair<std::string, std::vector<float> *>> targets,
                     const RmsModulate * mod = nullptr, std::vector<float> * work = nullptr) const;

    int64_t out(const std::string & weight) const { return get(weight).out; }

    /** The idle-budget account: a layer's own bytes, every layer's and norm's, and the packed layers' names. */
    int64_t bytes(const std::string & weight) const;
    int64_t total_bytes() const;
    std::vector<std::string> names() const;
    /** Drops a packed layer (the idle budget's eviction); a later ensure() packs it again. Not on a shared copy. */
    void erase(const std::string & weight);

private:
    struct Layer {
        Packed w;
        std::vector<float> bias;  // zeros when the layer has none
        int64_t in = 0, out = 0;
    };
    const Layer & get(const std::string & weight) const;

    // A copy shares the layers, which nothing changes once they are added: the syntheses that run beside each other
    // (--parallel) multiply the same packed weights.
    struct Shared {
        std::map<std::string, Layer> layers;
        std::map<std::string, std::vector<float>> norms;
        const Gguf * model = nullptr;
        // Releases the file pages of the layers left in the file's blocks (Packed::file_q8), as add() releases a
        // packed layer's once it is packed.
        ~Shared();
    };

    const Gguf & m_;
    const Kernels & k_;
    Use use_;
    std::shared_ptr<const WeightCache> cache_;
    std::shared_ptr<Shared> packed_;
    bool in_place_q8_ = false;
};

std::vector<float> to_f32(const Tensor & t);

/** Each row of x[rows, n] divided by its root mean square, as ggml_rms_norm, the sum in double. */
inline void rms_norm(float * x, int64_t rows, int64_t n, float eps) {
    for (int64_t r = 0; r < rows; r++) {
        float * xr = x + r * n;
        double sum = 0;
        for (int64_t i = 0; i < n; i++) sum += (double) xr[i] * xr[i];
        const float scale = 1.0f / std::sqrt((float) (sum / n) + eps);
        for (int64_t i = 0; i < n; i++) xr[i] *= scale;
    }
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace irodori
