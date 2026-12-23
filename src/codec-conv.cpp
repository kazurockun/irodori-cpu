#include "codec-conv.h"

#include <atomic>
#include <stdexcept>
#include <utility>

#include "kernels/spectral.h"
#include "kernels/upsample.h"
#include "parallel.h"

namespace irodori {

namespace {

/** Packs each of `values`, [out][in(i)], and keeps those that a set reads in place. */
template <typename In>
std::vector<Packed> pack_all(const Kernels & kernels, std::vector<std::vector<float>> values, const In & in, int64_t out, Format format,
                             std::vector<std::vector<float>> & in_place) {
    std::vector<Packed> packed(values.size());
    bool kept = false;
    for (size_t i = 0; i < values.size(); i++) {
        kernels.pack({DType::F32, values[i].data(), in((int) i), out, 1}, format, packed[i]);
        kept = kept || packed[i].values == values[i].data();
    }
    if (kept) in_place = std::move(values);
    return packed;
}

thread_local std::vector<float> t_conv_buf;
thread_local int t_scratch_depth = 0;

void release_thread_conv_scratch() {
    std::vector<float>().swap(t_conv_buf);
}

std::vector<Packed> pack_spectral_parallel(const Kernels & kernels, const Source & source, int64_t c, Format format,
                                           std::vector<std::vector<float>> & in_place) {
    std::vector<float> taps_storage;
    const float * taps = nullptr;
    if (source.type == DType::F32) {
        taps = static_cast<const float *>(source.data);
    } else {
        const int64_t tap_elems = c * c;
        taps_storage.resize((size_t) (spectral::kWidth * tap_elems));
        parallel_for(spectral::kWidth, [&](int64_t tap) {
            spectral::unpack_taps_range(source, tap * tap_elems, (tap + 1) * tap_elems, taps_storage.data());
        });
        taps = taps_storage.data();
    }

    // LPT order: 15 complex bins (width 2C) before 2 real bins (width C).
    static_assert(spectral::kBins == 17, "expected 17 spectral bins");
    static constexpr int kBinOrder[spectral::kBins] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 16};

    std::vector<Packed> packed(spectral::kBins);
    std::vector<std::vector<float>> kept_bins(spectral::kBins);
    std::atomic<bool> kept{false};
    parallel_for(spectral::kBins, [&](int64_t idx) {
        const int b = kBinOrder[(size_t) idx];
        const int64_t in_b = spectral::is_real(b) ? c : 2 * c;
        spectral::bin_weights(taps, c, b, t_conv_buf);
        Packed & dst = packed[(size_t) b];
        kernels.pack({DType::F32, t_conv_buf.data(), in_b, c, 1}, format, dst);
        if (dst.values == t_conv_buf.data()) {
            if (t_conv_buf.capacity() == t_conv_buf.size()) {
                kept_bins[(size_t) b] = std::move(t_conv_buf);
            } else {
                kept_bins[(size_t) b].assign(t_conv_buf.begin(), t_conv_buf.end());
                dst.values = kept_bins[(size_t) b].data();
            }
            kept.store(true, std::memory_order_relaxed);
        }
    });
    if (kept.load(std::memory_order_relaxed)) in_place = std::move(kept_bins);
    return packed;
}

std::vector<Packed> pack_upsample_parallel(const Kernels & kernels, const Source & source, int64_t in, int64_t out, Format format,
                                           std::vector<std::vector<float>> & in_place) {
    if (source.type != DType::F32 || source.k % 2 != 0) {
        throw std::logic_error("an upsampling's products are made of an even number of F32 taps");
    }
    const size_t n = (size_t) (source.in * source.out * (source.k / 2));
    // LPT order: computed products 1 and 2 before zero-copy products 0 and 3.
    static_assert(upsample::kProducts == 4, "expected 4 upsample products");
    static constexpr int kProductOrder[upsample::kProducts] = {1, 2, 0, 3};

    std::vector<Packed> packed(upsample::kProducts);
    std::vector<std::vector<float>> kept_products(upsample::kProducts);
    std::atomic<bool> kept{false};
    parallel_for(upsample::kProducts, [&](int64_t idx) {
        const int p = kProductOrder[(size_t) idx];
        const float * src = upsample::product_weights(source, p, t_conv_buf);
        Packed & dst = packed[(size_t) p];
        kernels.pack({DType::F32, src, in, out, 1}, format, dst);
        if (dst.values == src) {
            if (src == t_conv_buf.data() && t_conv_buf.capacity() == t_conv_buf.size()) {
                kept_products[(size_t) p] = std::move(t_conv_buf);
            } else {
                kept_products[(size_t) p].assign(src, src + n);
                dst.values = kept_products[(size_t) p].data();
            }
            kept.store(true, std::memory_order_relaxed);
        }
    });
    if (kept.load(std::memory_order_relaxed)) in_place = std::move(kept_products);
    return packed;
}

}  // namespace

CodecConv::ScratchScope::ScratchScope(bool active) : active_(active) {
    if (active_) t_scratch_depth++;
}

CodecConv::ScratchScope::~ScratchScope() {
    if (!active_ || --t_scratch_depth > 0) return;
    try {
        if (in_parallel()) release_thread_conv_scratch();
        else parallel_each([](int64_t) { release_thread_conv_scratch(); });
    } catch (...) {
        release_thread_conv_scratch();
    }
}

CodecConv::CodecConv(const Gguf & m, const Kernels & kernels, const std::string & name, Use use, Init init, bool parallel_pack) {
    const Tensor & weight = m.tensor(name + ".weight");
    if (weight.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    in = weight.ne[0];
    out = weight.ne[1];
    k = weight.ne[2];
    const Tensor & b = m.tensor(name + ".bias");
    bias.assign(b.f32(), b.f32() + b.elements());
    const Source source{weight.type, weight.data, in, out, k};
    const Format format = format_for(kernels.precision, weight.type, name + ".weight");
    const Format computed = format_for(kernels.precision, DType::F32, name + ".weight");
    const auto shape = [](Packed & p, Format f, int64_t inputs, int64_t outputs, int64_t taps) {
        p.format = f;
        p.in = inputs;
        p.out = outputs;
        p.k = taps;
    };
    // A residual unit's conv1 runs through the DFT (kernels/spectral.h). Its bins hold 32 C^2 values where the taps
    // hold 7 C^2: at int8 blk.0's 768 channels too ran the 20 sentences 1.8% faster (RTFx 7.737 to 7.875 under 1.5
    // CPUs with 2 threads) for a peak 41 MiB higher (897 to 938 MiB), and at f32 its bins would take about 200 MiB
    // more, so it stays direct (2026-12-16).
    constexpr int64_t spectral_most = 384;
    // An upsampling's products hold twice its taps' values: 7 MiB more at int8 for blk.1 to blk.3, and 27 for blk.0's
    // 1536 channels, whose multiply-adds are a tenth of theirs.
    constexpr int64_t upsample_most = 768;
    if (use == Use::Residual && k == spectral::kWidth && in == out && spectral::takes(in) && in <= spectral_most) {
        const auto inputs = [&](int bin) { return spectral::is_real(bin) ? in : 2 * in; };
        if (init == Init::ShapeOnly) {
            spectrum.resize(spectral::kBins);
            for (int i = 0; i < spectral::kBins; ++i) shape(spectrum[i], computed, inputs(i), out, 1);
        } else if (parallel_pack) {
            ScratchScope scratch(true);
            spectrum = pack_spectral_parallel(kernels, source, out, computed, in_place);
        } else {
            spectrum = pack_all(kernels, spectral::weights(source), inputs, out, computed, in_place);
        }
    } else if (use == Use::Upsampling && kernels.upsample && weight.type == DType::F32 && k % 4 == 0 && in <= upsample_most) {
        const int64_t stride = k / 2;
        if (init == Init::ShapeOnly) {
            products.resize(upsample::kProducts);
            for (Packed & p : products) shape(p, computed, in, stride * out, 1);
        } else if (parallel_pack) {
            ScratchScope scratch(true);
            products = pack_upsample_parallel(kernels, source, in, stride * out, computed, in_place);
        } else {
            products = pack_all(kernels, upsample::weights(source), [&](int) { return in; }, stride * out, computed, in_place);
        }
        for (int64_t j = 0; j < stride; j++) products_bias.insert(products_bias.end(), bias.begin(), bias.end());
    } else {
        if (init == Init::ShapeOnly) {
            shape(w, format, in, out, k);
            return;
        }
        kernels.pack(source, format, w);
        if (w.values != weight.data) m.release(weight);
        return;
    }
    shape(w, computed, in, out, k);
    if (init == Init::Pack) m.release(weight);
}

int64_t CodecConv::bytes() const {
    int64_t total = packed_bytes(w) + (int64_t) (products_bias.size() + taps.size() + bias.size()) * 4;
    for (const Packed & p : spectrum) total += packed_bytes(p);
    for (const Packed & p : products) total += packed_bytes(p);
    for (const std::vector<float> & v : in_place) total += (int64_t) v.size() * 4;
    return total;
}

double CodecConv::macs(int64_t t, int64_t dilation) const {
    if (!products.empty()) return upsample::macs(t, in, products[0].out);
    if (spectrum.empty()) return (double) t * in * out * k;
    const spectral::Blocks blocks{t, dilation};
    int64_t n = 0;
    for (int64_t p = 0; p < dilation; p++) n += blocks.count(p);
    return (double) n * (2 + 4 * (spectral::kBins - 2)) * in * out;
}

}  // namespace irodori
