#include "codec.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "parallel.h"
#include "stages.h"

namespace irodori {

namespace {

constexpr int kResidualUnits = 3;

}  // namespace

Codec::Codec(const Gguf & model, const Kernels & kernels) : m_(model), k_(kernels) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    rates_ = m_.ints("irodori-tts.codec.decoder_rates");
    int64_t product = 1;
    for (int64_t r : rates_) {
        if (r % 2 != 0) throw std::runtime_error("the decoder's rates must be even, as its transposed convolutions pad by half");
        product *= r;
    }
    if (product != hop_) throw std::runtime_error("the decoder's rates do not multiply to its hop");
    add_conv("codec.dec.in_proj");
    add_conv("codec.dec.conv_in");
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        add_snake(blk + ".snake");
        add_conv(blk + ".up");
        for (int j = 0; j < kResidualUnits; j++) {
            const std::string res = blk + ".res." + std::to_string(j);
            add_snake(res + ".snake1");
            add_conv(res + ".conv1");
            add_snake(res + ".snake2");
            add_conv(res + ".conv2");
        }
    }
    add_snake("codec.dec.out_snake");
    add_conv("codec.dec.conv_out");

    // From the last layer to the first, the samples beyond a frame's own that a layer's output depends on: a convolution
    // of width k and dilation d adds (k - 1) d / 2, and a transposed convolution of stride s, which gives each half of an
    // output frame from its input frame and one neighbour, turns r samples into ceil((r + s / 2) / s) input frames.
    int64_t reach = (conv("codec.dec.conv_out").k - 1) / 2;
    block_reach_.resize(rates_.size());
    for (size_t b = rates_.size(); b-- > 0;) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv1").k - 1) * dilation / 2;
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv2").k - 1) / 2;
        }
        reach = (reach + rates_[b] / 2 + rates_[b] - 1) / rates_[b];
        block_reach_[b] = reach;
    }
    reach_ = (int) (reach + (conv("codec.dec.conv_in").k - 1) / 2 + (conv("codec.dec.in_proj").k - 1) / 2);
}

const float * Codec::parameter(const std::string & name) {
    const Tensor & t = m_.tensor(name);
    auto & p = parameters_[name];
    p.assign(t.f32(), t.f32() + t.elements());
    return p.data();
}

void Codec::add_snake(const std::string & name) {
    parameter(name + ".alpha");
    parameter(name + ".inv_alpha");
}

void Codec::add_conv(const std::string & name) {
    const Tensor & w = m_.tensor(name + ".weight");
    if (w.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    Conv & c = convs_[name];
    c.in = w.ne[0];
    c.out = w.ne[1];
    c.k = w.ne[2];
    k_.pack({w.type, w.data, c.in, c.out, c.k}, format_for(k_.precision, w.type, name + ".weight"), c.w);
    if (c.w.values != w.data) m_.release(w);
    c.bias = parameter(name + ".bias");
}

const Codec::Conv & Codec::conv(const std::string & name) const {
    const auto it = convs_.find(name);
    if (it == convs_.end()) throw std::logic_error(name + " was not loaded");
    return it->second;
}

Snake Codec::snake(const std::string & name) const {
    return {parameters_.at(name + ".alpha").data(), parameters_.at(name + ".inv_alpha").data()};
}

void Codec::release_buffers() {
    for (auto & b : buffers_) b.reset();
    kept_ = 0;
    parallel_each([&](int64_t) {
        if (k_.release_scratch) k_.release_scratch();
    });
}

std::vector<float> Codec::decode(const std::vector<float> & latent, const Stage & stage) const {
    return decode_range(latent, 0, (int64_t) latent.size() / latent_dim_, stage);
}

std::vector<float> Codec::decode_range(const std::vector<float> & latent, int64_t first, int64_t end) const {
    return decode_range(latent, first, end, nullptr);
}

std::vector<float> Codec::decode_range(const std::vector<float> & latent, int64_t first, int64_t end, const Stage & stage) const {
    if (latent.size() % latent_dim_ != 0) throw std::runtime_error("the latent is not whole frames");
    const int64_t frames = (int64_t) latent.size() / latent_dim_;
    if (first < 0 || end < first || end > frames) throw std::out_of_range("invalid codec frame range");
    if (first == end) return {};
    // Clip at the true edges, where each layer pads independently. Discard context before each upsampling
    // so that the full latent overlap is never expanded to the audio rate.
    struct Window { int64_t start, size; };
    auto window = [&](int64_t scale, int64_t reach) {
        const int64_t start = std::max<int64_t>(0, first * scale - reach);
        return Window{start, std::min(frames * scale, end * scale + reach) - start};
    };
    const Window input = window(1, reach_);
    int64_t t = input.size, origin = input.start;
    const Conv & in_proj = conv("codec.dec.in_proj");
    if (in_proj.in != latent_dim_) throw std::runtime_error("codec.dec.in_proj does not read the latent");
    const Conv & conv_in = conv("codec.dec.conv_in");
    int64_t most = t * std::max(in_proj.out, conv_in.out);
    std::vector<Window> inputs;
    int64_t scale = 1;
    for (size_t b = 0; b < rates_.size(); b++) {
        inputs.push_back(window(scale, block_reach_[b]));
        scale *= rates_[b];
        most = std::max(most, inputs.back().size * rates_[b] * conv("codec.dec.blk." + std::to_string(b) + ".up").out);
    }
    // Two buffers of the largest layer's output, reused by every layer and left uninitialized, since each kernel writes
    // all of its output: a zero-filled vector for each layer took 23% of the codec's time at int8 under 1.5 CPUs.
    // They are kept between sentences and grown as needed: allocated for each, they were faulted in afresh, 5% of the
    // codec's time there (2026-12-13).
    if (most > kept_) {
        for (auto & b : buffers_) b.reset(new float[(size_t) most]);
        kept_ = most;
    }
    float * x = buffers_[0].get();
    float * a = buffers_[1].get();
    auto run = [&](const Conv & c, const float * in, float * y) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.conv1d(in, t, c.w, c.bias, 1, y);
    };
    // The snake of `in`, then the convolution; work takes the snake where the products multiply float32.
    auto snake_run = [&](const Snake & s, const Conv & c, const float * in, float * work, float * y) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.snake_conv1d(in, t, s, work, c.w, c.bias, 1, y);
    };
    auto report = [&](const char * name, const float * y, int64_t c) {
        if (stage) stage(name, y, t, c);
    };

    run(in_proj, latent.data() + origin * latent_dim_, a);
    report("codec_in", a, in_proj.out);
    run(conv_in, a, x);
    int64_t c = conv_in.out;
    report("codec_conv_in", x, c);

    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        const Conv & up = conv(blk + ".up");
        if (up.in != c || up.k != 2 * rates_[b]) throw std::runtime_error(blk + ".up does not fit its input or its rate");
        float * in = x + (inputs[b].start - origin) * c;
        t = inputs[b].size;
        origin = inputs[b].start * rates_[b];
        count_macs((double) t * rates_[b] * 2 * c * up.out);
        k_.snake_conv_transpose(in, t, snake(blk + ".snake"), in, up.w, up.bias, rates_[b], a);
        std::swap(x, a);
        t *= rates_[b];
        c = up.out;
        ResidualUnit units[kResidualUnits];
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            const Conv & conv1 = conv(res + ".conv1"), & conv2 = conv(res + ".conv2");
            count_macs((double) t * (conv1.in * conv1.out * conv1.k + conv2.in * conv2.out * conv2.k));
            units[j] = {snake(res + ".snake1"), &conv1.w, conv1.bias, dilation, snake(res + ".snake2"), &conv2.w, conv2.bias};
        }
        k_.residual_units(x, t, units, kResidualUnits, a);
        report(("codec_block" + std::to_string(b)).c_str(), x, c);
    }

    const Conv & out = conv("codec.dec.conv_out");
    if (out.out != 1) throw std::runtime_error("codec.dec.conv_out does not give one channel");
    std::vector<float> samples((size_t) t);
    snake_run(snake("codec.dec.out_snake"), out, x, x, samples.data());
    samples.erase(samples.begin(), samples.begin() + (first * hop_ - origin));
    samples.resize((size_t) ((end - first) * hop_));
    for (float & s : samples) s = std::tanh(s);
    return samples;
}

}  // namespace irodori
