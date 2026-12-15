#include "linear.h"

#include <stdexcept>

#include "stages.h"

namespace irodori {

std::vector<float> to_f32(const Tensor & t) {
    std::vector<float> out((size_t) t.elements());
    if (t.type == DType::F32) {
        const float * p = t.f32();
        out.assign(p, p + out.size());
    } else if (t.type == DType::F16) {
        const uint16_t * p = t.f16();
        for (size_t i = 0; i < out.size(); i++) out[i] = f16_to_f32(p[i]);
    } else {
        const Q8Block * b = t.q8_0();
        for (size_t i = 0; i < out.size(); i++) out[i] = f16_to_f32(b[i / kQ8Block].d) * b[i / kQ8Block].q[i % kQ8Block];
    }
    return out;
}

void Linears::add(const std::string & weight, const std::string & bias) {
    const Tensor & w = m_.tensor(weight);
    if (w.ne.size() != 2) throw std::runtime_error(weight + " is not [in, out]");
    Layer & l = layers_[weight];
    l.in = w.ne[0];
    l.out = w.ne[1];
    const bool once = use_ == Use::Once;
    const Format format = once && w.type == DType::Q8_0 ? Format::Q8_0 : format_for(once ? Precision::F32 : k_.precision, w.type, weight);
    k_.pack({w.type, w.data, l.in, l.out, 1}, format, l.w);
    if (l.w.values != w.data) m_.release(w);
    l.bias = bias.empty() ? std::vector<float>((size_t) l.out, 0.0f) : to_f32(m_.tensor(bias));
    if ((int64_t) l.bias.size() != l.out) throw std::runtime_error(bias + " does not fit " + weight);
}

// Copy the norms while packing the adjacent matrices. A later fault on each small vector can read megabytes
// of those same matrices again on a machine whose page cache cannot hold the model.
void Linears::add_norm(const std::string & name) {
    const Tensor & t = m_.tensor(name);
    norms_.emplace(name, std::vector<float>(t.f32(), t.f32() + t.elements()));
}

const Linears::Layer & Linears::get(const std::string & weight) const {
    const auto it = layers_.find(weight);
    if (it == layers_.end()) throw std::logic_error(weight + " was not loaded");
    return it->second;
}

std::vector<float> Linears::apply(const std::string & weight, const std::vector<float> & x, int64_t rows) const {
    std::vector<float> y;
    apply_into(weight, x, rows, y);
    return y;
}

void Linears::apply_into(const std::string & weight, const std::vector<float> & x, int64_t rows, std::vector<float> & y) const {
    const Layer & l = get(weight);
    if (&x == &y) throw std::logic_error(weight + " cannot overwrite its input");
    if ((int64_t) x.size() != rows * l.in) throw std::logic_error(weight + " was given input of another width");
    y.resize((size_t) (rows * l.out));
    count_macs((double) rows * l.in * l.out);
    k_.conv1d(x.data(), rows, l.w, l.bias.data(), 1, y.data());
}

}  // namespace irodori
