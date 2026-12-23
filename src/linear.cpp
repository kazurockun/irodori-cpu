#include "linear.h"

#include <stdexcept>
#include <type_traits>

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
    add(m_.tensor(weight), bias.empty() ? nullptr : &m_.tensor(bias));
}

void Linears::add(const Tensor & w, const Tensor * bias) {
    if (w.ne.size() != 2) throw std::runtime_error(w.name + " is not [in, out]");
    // Built apart and registered whole: has() and ensure() read a registered layer as a packed one, and the layers
    // outlive an exception wherever a copy shares them (the idle budget's subset, a Hold's DiT).
    static_assert(std::is_nothrow_move_assignable_v<Layer> && std::is_nothrow_move_constructible_v<Layer>);
    Layer l;
    l.in = w.ne[0];
    l.out = w.ne[1];
    l.bias = bias ? to_f32(*bias) : std::vector<float>((size_t) l.out, 0.0f);
    if (bias && (int64_t) l.bias.size() != l.out) throw std::runtime_error(bias->name + " does not fit " + w.name);
    const bool once = use_ == Use::Once;
    const Format format = once && w.type == DType::Q8_0 ? Format::Q8_0 : format_for(once ? Precision::F32 : k_.precision, w.type, w.name);
    if (!once && cache_ && cache_->load(m_, k_, w, format, l.w)) {
        // The cache's mapping is the layer's; the file's pages were not read.
    } else if (in_place_q8_ && format == Format::Q8_0 && w.type == DType::Q8_0 && l.in % kQ8Block == 0) {
        // Left in the file's blocks, transposed a tile at a time as the products read it; the file pages stay until
        // the layers are dropped (~Shared).
        l.w.format = Format::Q8_0;
        l.w.in = l.in;
        l.w.out = l.out;
        l.w.k = 1;
        l.w.values = w.data;
        l.w.file_q8 = true;
    } else {
        k_.pack({w.type, w.data, l.in, l.out, 1}, format, l.w);
        if (l.w.values != w.data) m_.release(w);
    }
    packed_->layers.insert_or_assign(w.name, std::move(l));
}

void Linears::add_norm(const std::string & name) {
    const Tensor & t = m_.tensor(name);
    const float * p = t.f32();
    packed_->norms.emplace(name, std::vector<float>(p, p + t.elements()));
}

const Linears::Layer & Linears::get(const std::string & weight) const {
    const auto it = packed_->layers.find(weight);
    if (it == packed_->layers.end()) throw std::logic_error(weight + " was not loaded");
    return it->second;
}

std::vector<float> Linears::apply(const std::string & weight, const std::vector<float> & x, int64_t rows) const {
    std::vector<float> y;
    apply_into(weight, x, rows, y);
    return y;
}

void Linears::apply_into(const std::string & weight, const std::vector<float> & x, int64_t rows, std::vector<float> & y) const {
    const Layer & l = get(weight);
    if ((int64_t) x.size() != rows * l.in) throw std::logic_error(weight + " was given input of another width");
    y.resize((size_t) (rows * l.out));
    count_macs((double) rows * l.in * l.out);
    k_.conv1d(x.data(), rows, l.w, l.bias.data(), 1, y.data());
}

void Linears::apply_group(const std::vector<float> & x, int64_t rows,
                          std::initializer_list<std::pair<std::string, std::vector<float> *>> targets,
                          const RmsModulate * mod, std::vector<float> * work) const {
    if (targets.size() == 0) return;
    std::vector<LinearOut> outs;
    outs.reserve(targets.size());
    for (const auto & [weight, y] : targets) {
        const Layer & l = get(weight);
        if ((int64_t) x.size() != rows * l.in) throw std::logic_error(weight + " was given input of another width");
        y->resize((size_t) (rows * l.out));
        count_macs((double) rows * l.in * l.out);
        outs.push_back({&l.w, l.bias.data(), y->data()});
    }
    float * work_ptr = nullptr;
    // A layer that does not round its input takes the modulated rows from work, at any precision.
    if (mod && work) {
        work->resize(x.size());
        work_ptr = work->data();
    }
    k_.linear_group(x.data(), rows, outs.data(), (int) outs.size(), mod, work_ptr);
}

namespace {

/** A layer left in the file's blocks holds its file pages while it is kept: the account charges them as its own. */
int64_t file_q8_bytes(const Packed & w) {
    return w.file_q8 ? w.out * (w.in / kQ8Block) * (int64_t) sizeof(Q8Block) : 0;
}

}  // namespace

Linears::Shared::~Shared() {
    for (const auto & [name, l] : layers) {
        if (!l.w.file_q8) continue;
        try {
            model->release(model->tensor(name));
        } catch (...) {
            // A destructor does not throw; the pages stay mapped until the file is, as a plain set's do.
        }
    }
}

void Linears::erase(const std::string & weight) {
    const auto it = packed_->layers.find(weight);
    if (it == packed_->layers.end()) return;
    if (it->second.w.file_q8) m_.release(m_.tensor(weight));
    packed_->layers.erase(it);
}

int64_t Linears::bytes(const std::string & weight) const {
    const Layer & l = get(weight);
    return packed_bytes(l.w) + file_q8_bytes(l.w) + (int64_t) l.bias.size() * 4;
}

int64_t Linears::total_bytes() const {
    int64_t total = 0;
    for (const auto & [name, l] : packed_->layers) total += packed_bytes(l.w) + file_q8_bytes(l.w) + (int64_t) l.bias.size() * 4;
    for (const auto & [name, v] : packed_->norms) total += (int64_t) v.size() * 4;
    return total;
}

std::vector<std::string> Linears::names() const {
    std::vector<std::string> out;
    for (const auto & [name, l] : packed_->layers) out.push_back(name);
    return out;
}

}  // namespace irodori
