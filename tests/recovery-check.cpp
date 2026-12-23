// A request that fails halfway leaves nothing broken for the next: recovery-check [MODEL.gguf VOICE.gguf].
//
// Failures are made here alone, by the kernel set's `pack` wrapped to throw after it wrote half of a weight, and by an
// operator new that refuses one allocation; the runtime has no hook for them. Without a model the layers' own part runs.
// With one, a request fails at packs spread over all it makes, at plain low memory, at an idle budget and under a Hold,
// and the next request's samples must be those of a synthesizer nothing failed on, its account within the budget.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <unistd.h>

#include "error.h"
#include "gguf-fixture.h"
#include "linear.h"
#include "synthesizer.h"

using namespace irodori;

namespace {

thread_local size_t refused_size = 0;  // the allocation this thread fails once, by its bytes

std::atomic<int> packs{0};     // since the last arm()
std::atomic<int> fail_at{-1};  // the pack that fails, once
void (*real_pack)(const Source &, Format, Packed &) = nullptr;

void failing_pack(const Source & w, Format format, Packed & p) {
    const int at = packs++;
    real_pack(w, format, p);
    if (at != fail_at) return;
    fail_at = -1;
    // Half written: its size and values stand and its scales are gone.
    p.scales.clear();
    p.sums.clear();
    throw std::bad_alloc();
}

void arm(int at) {
    packs = 0;
    fail_at = at;
}

int errors = 0;

void expect(bool ok, const std::string & what) {
    if (ok) return;
    errors++;
    std::fprintf(stderr, "wrong: %s\n", what.c_str());
}

template <typename F> bool throws(const F & f) {
    try {
        f();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

void check_layers(const Kernels & k) {
    const std::string path = (std::filesystem::temp_directory_path() / ("recovery-check-" + std::to_string(getpid()) + ".gguf")).string();
    std::vector<float> a(64 * 48), b(64 * 48), bias(48, 0.5f);
    for (size_t i = 0; i < a.size(); i++) a[i] = (float) (i % 13) - 6, b[i] = (float) (i % 7) - 3;
    write_fixture(path, {{"a", {64, 48}, a}, {"b", {64, 48}, b}, {"bias", {48}, bias}});
    {
        const Gguf m(path);
        const std::vector<float> x(64, 1.0f);
        Linears reference(m, k, Linears::Use::EachStep);
        reference.add("a", "bias");
        const std::vector<float> want = reference.apply("a", x, 1);

        Linears l(m, k, Linears::Use::EachStep);
        arm(0);
        expect(throws([&] { l.add("a", "bias"); }), "a failing pack does not throw");
        expect(!l.has("a") && l.names().empty(), "a layer whose pack failed is there");
        l.ensure("a", "bias");
        expect(l.apply("a", x, 1) == want, "a layer packed after a failure differs");

        // The bias is the last part: a layer without it applies another function.
        l.erase("a");
        refused_size = 48 * sizeof(float);
        const bool refused = throws([&] { l.add("a", "bias"); });
        refused_size = 0;
        expect(refused, "an allocation of the bias's size was not refused");
        expect(!l.has("a"), "a layer whose bias failed is there");
        l.ensure("a", "bias");
        expect(l.apply("a", x, 1) == want, "a layer packed after its bias failed differs");

        arm(0);
        expect(throws([&] { l.add("a", "bias"); }), "a failing repack does not throw");
        expect(l.has("a") && l.apply("a", x, 1) == want, "a layer whose repack failed is not the one there was");
    }
    std::filesystem::remove(path);
}

void check_requests(const Kernels & k, const Precisions & p, const std::string & model, const std::string & voice_path) {
    const Gguf m(model);
    Request r;
    r.text = "はい。";
    r.seed = 1;
    Synthesizer clean(m, k, p, true);
    r.decoder = clean.decoders().back();
    const Voice voice = clean.load_voice(voice_path);
    clean.release_speaker_encoder();
    arm(-1);
    const std::vector<float> want = clean.synthesize(r, voice).samples;
    Request styled = r;
    styled.style = "明るく";
    const std::vector<float> want_styled = clean.synthesize(styled, voice).samples;

    // A failure at each of these shares of a request's packs, whose count is taken first in the same state.
    const auto within = [](Synthesizer & s, const std::string & what) {
        const auto status = s.idle_status();
        expect(status.retained_bytes <= status.cap_bytes, what + " retains " + std::to_string(status.retained_bytes) + " bytes of " + std::to_string(status.cap_bytes));
        expect(status.items.empty() == (status.retained_bytes == 0), what + " lists items that hold nothing");
    };
    for (const int budget : {0, 60}) {
        const std::string at = "budget " + std::to_string(budget);
        Synthesizer s(m, k, p, true);
        s.set_idle_budget(budget);
        s.synthesize(r, voice);
        arm(-1);
        s.synthesize(r, voice);
        const int all = packs;
        expect(all > 0, at + ": the second request packs nothing, so nothing is checked");
        int failed = 0;
        for (const double share : {0.0, 0.1, 0.5, 0.9, 0.999}) {
            const std::string what = at + ", pack " + std::to_string((int) (share * all)) + " of " + std::to_string(all);
            arm((int) (share * all));
            const bool thrown = throws([&] { s.synthesize(r, voice); });
            failed += thrown;
            arm(-1);
            if (budget) within(s, what);
            expect(s.synthesize(r, voice).samples == want, what + ": the next request's samples differ");
        }
        // A decoder is packed ahead or from the same weights, so a request may pack less after a failure.
        expect(failed >= 4, at + ": only " + std::to_string(failed) + " requests failed");
        std::printf("%s: %d of 5 requests failed at a pack of %d, each next one whole\n", at.c_str(), failed, all);
    }

    // Under a Hold the stages of a failed request stay for the next: the style's projections are ensured on a whole DiT.
    {
        Synthesizer s(m, k, p, true);
        s.set_idle_budget(60);
        {
            Synthesizer::Hold hold(s);
            s.synthesize(r, voice);
            int failed = 0;
            for (const int at : {0, 1, 5}) {
                arm(at);
                failed += throws([&] { s.synthesize(styled, voice); });
                arm(-1);
                expect(s.synthesize(r, voice).samples == want, "under a Hold, the plain request after a failed style differs");
            }
            expect(failed >= 2, "under a Hold, the style packed too little to fail");
            expect(s.synthesize(styled, voice).samples == want_styled, "under a Hold, the style after its failures differs");
        }
        within(s, "the end of a Hold");
    }

    // A warm that fails at its first pack, in the DiT and in the decoder, then its request.
    {
        Synthesizer s(m, k, p, true);
        s.set_idle_budget(60);
        arm(-1);
        s.warm(r.decoder);
        const int all = packs;
        s.release_all();
        for (const int at : {0, all / 2, all - 1}) {
            arm(at);
            expect(throws([&] { s.warm(r.decoder); }), "a failing warm does not throw");
            arm(-1);
            within(s, "a failed warm");
            expect(s.synthesize(r, voice).samples == want, "the request after a failed warm differs");
            s.release_all();
        }
        // The sampler, built after the DiT: its first allocation of its configuration's own key.
        refused_size = std::string("irodori-tts.sampler.default_steps").size() + 1;
        const bool thrown = throws([&] { s.warm(r.decoder); });
        refused_size = 0;
        expect(thrown, "the sampler's allocation was not refused");
        expect(s.synthesize(r, voice).samples == want, "the request after a failed sampler differs");
    }

    // Every other end of a request: cancelled, predicted alone, and refused in planning.
    {
        Synthesizer s(m, k, p, true);
        s.set_idle_budget(60);
        s.synthesize(r, voice);
        Request stopped = r;
        std::atomic<int> asked{0};
        stopped.cancelled = [&] { return ++asked > 1; };
        s.synthesize(stopped, voice);
        within(s, "a cancelled request");
        expect(s.synthesize(r, voice).samples == want, "the request after a cancelled one differs");
        s.predict(r, voice);
        within(s, "a prediction");
        expect(s.synthesize(r, voice).samples == want, "the request after a prediction differs");
        Request refused = r;
        refused.length.duration_scale = 1e-6;
        expect(throws([&] { s.predict(refused, voice); }), "a length under the shortest is predicted");
        within(s, "a refused prediction");
        refused.length.duration_scale = 1e30;
        expect(throws([&] { s.predict(refused, voice); }), "a length past an int is predicted");

        s.set_idle_budget(256);
        s.predict(r, voice);
        expect(s.synthesize(r, voice).prepared_hit, "a prediction within the budget is not reused");
        s.predict(r, voice);
        s.release_all();
        expect(!s.synthesize(r, voice).prepared_hit, "a full release keeps the prediction");
        s.predict(r, voice);
        s.set_idle_budget(0);
        expect(!s.synthesize(r, voice).prepared_hit, "a budget of 0 keeps the prediction");
        for (const int budget : {1, 26, 27, 30}) {
            s.set_idle_budget(budget);
            s.synthesize(r, voice);
            within(s, "budget " + std::to_string(budget));
        }
    }
}

}  // namespace

void * operator new(size_t n) {
    if (refused_size && n == refused_size) {
        refused_size = 0;
        throw std::bad_alloc();
    }
    if (void * p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

int main(int argc, char ** argv) {
    try {
        const Precisions p{Precision::Int8, Precision::Int8, Precision::F32};
        set_threads(2);
        configure_low_memory_allocator();
        Kernels k = select_kernels(p);
        real_pack = k.pack;
        k.pack = failing_pack;
        check_layers(k);
        if (argc == 3) check_requests(k, p, argv[1], argv[2]);
        std::printf("%s\n", errors ? "FAILED" : "ok");
        return errors ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
