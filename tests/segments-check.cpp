// Utterance-amount control's planning, without a model: the limits, the segments packed by characters and those cut by
// tokens, here one token a character of 5 frames.

#include <climits>
#include <cstdio>
#include <functional>

#include "error.h"
#include "segments.h"

using namespace irodori;

namespace {

int errors = 0;

void expect(bool ok, const std::string & what) {
    if (ok) return;
    errors++;
    std::fprintf(stderr, "wrong: %s\n", what.c_str());
}

/** The option `f` is refused for, or none. */
std::string refused(const std::function<void()> & f) {
    try {
        f();
    } catch (const RequestError & e) {
        return e.option;
    }
    return "none";
}

std::vector<Segment> plan(const std::string & text, int limit, double scale = 1) {
    std::vector<std::pair<size_t, size_t>> spans;
    for (size_t i = 0; i < text.size();) {
        size_t end = i + 1;
        while (end < text.size() && (text[end] & 0xC0) == 0x80) end++;
        spans.push_back({i, end});
        i = end;
    }
    return plan_segments(text, std::vector<float>(spans.size(), 5.0f), spans, limit, scale, 13);
}

std::string joined(const std::vector<Segment> & segments) {
    std::string out;
    for (const Segment & s : segments) out += (out.empty() ? "" : "|") + s.text;
    return out;
}

void check_plan(const std::string & text, int limit, const std::string & want, double scale = 1) {
    const std::string got = joined(plan(text, limit, scale));
    expect(got == want, text + " at " + std::to_string(limit) + ": " + got);
}

std::string repeat(const std::string & s, int n) {
    std::string out;
    for (int i = 0; i < n; i++) out += s;
    return out;
}

}  // namespace

int main() {
    const auto limit = [](int frames, int mib) { return refused([&] { segment_frame_limit(frames, mib, 13); }); };
    expect(limit(12, 0) == "max_frames", "12 frames are taken");
    expect(segment_frame_limit(13, 0, 13) == 13, "13 frames are not");
    expect(segment_frame_limit(INT_MAX, 0, 13) == kMostSegmentFrames, "the largest max_frames");
    expect(limit(0, 349) == "target_peak_mib", "349 MiB are taken");
    expect(segment_frame_limit(0, 350, 13) == 148, "350 MiB");
    expect(segment_frame_limit(0, INT_MAX, 13) == kMostSegmentFrames, "the largest target_peak_mib");
    expect(limit(100, 400) == "target_peak_mib", "both limits are taken");
    const auto pause = [](int ms) { return refused([&] { check_segment_pause(ms); }); };
    expect(pause(0) == "none" && pause(10000) == "none", "a pause in its range is refused");
    expect(pause(-1) == "segment_pause_ms" && pause(10001) == "segment_pause_ms" && pause(INT_MAX) == "segment_pause_ms", "a pause out of its range is taken");

    // Leading segments: none for a short text, and never a blank rest.
    expect(leading_segments("こんにちは。", 125, 1, 13).segments.empty(), "a short text has a leading segment");
    for (const std::string & blank : {repeat(" ", 40), repeat("　", 40), repeat("\n", 40), std::string()}) {
        for (const int n : {1, 4, 12, 40}) {
            const std::string text = repeat("こんにちは、よろしく。", n) + blank;
            const Leading l = leading_segments(text, 125, 1, 13);
            const std::string rest = text.substr(l.rest);
            expect(rest.find("。") != rest.npos, "after " + std::to_string(l.segments.size()) + " leading segments nothing is left to speak");
            size_t at = 0;
            for (const Stretch & s : l.segments) {
                expect(s.begin == at && s.end > s.begin && s.frames <= 125, "a leading segment is out of place");
                at = s.end;
            }
            expect(at == l.rest && (n < 4) == l.segments.empty(), "the leading segments of " + std::to_string(n) + " sentences");
        }
    }
    expect(leading_segments(repeat(" ", 200), 125, 1, 13).segments.empty(), "a blank text has a leading segment");
    // Characters do not tell the length of digits, half or full width, or of a tag.
    for (const char * mark : {"12", "１２", "[笑い]"}) {
        expect(leading_segments(mark + repeat("こんにちは、よろしく。", 20), 125, 1, 13).segments.empty(), std::string("a leading segment holds ") + mark);
    }

    // Sentences and clauses packed whole.
    check_plan("あああ。いいい。ううう。", 40, "あああ。いいい。|ううう。");
    check_plan("あああ。いいい。", 100, "あああ。いいい。");
    // One long sentence, cut between characters, but not before a closing mark or a prolonged sound.
    check_plan("ああああああああ", 20, "ああああ|ああああ");
    check_plan("あああああ」あ", 25, "ああああ|あ」あ");
    check_plan("あああー！あ", 20, "ああ|あー！|あ");
    // Never within a tag or a span; a scope is closed at the cut and opened again.
    for (const std::string & text : {std::string("ああ[長い笑い]ああああああ"), std::string("<slow>ああああああああああ</slow>ああ")}) {
        for (const int at : {13, 20, 25, 40, 55, 70}) {
            for (const Segment & s : plan(text, at)) {
                size_t opened = 0, closed = 0, open = 0, close = 0;
                for (size_t i = 0; i < s.text.size(); i++) {
                    open += s.text[i] == '<' || s.text[i] == '[';
                    close += s.text[i] == '>' || s.text[i] == ']';
                    if (s.text[i] == '<') (s.text[i + 1] == '/' ? closed : opened)++;
                }
                expect(open == close && opened == closed, "a tag is parted: " + s.text);
            }
        }
    }
    const std::string nested = "<slow>あ<whisper>い</whisper>う";
    expect(open_scopes(nested, 21).size() == 2 && open_scopes(nested, 31) == std::vector<std::string>{"<slow>"}, "the open scopes");
    // Scaled, a segment under the shortest speech joins its neighbour; unscaled the model lengthens it itself.
    expect(plan("ああああああああああ。い。", 55, 1).size() == 2, "a short last sentence at scale 1");
    expect(plan("ああああああああああ。い。", 39, 0.7).size() == 1, "a short last sentence at scale 0.7");

    const std::vector<std::string> halves = halves_for_planning("ああ。いい。うう。ええ。");
    expect(halves.size() == 2 && halves[0] + halves[1] == "ああ。いい。うう。ええ。", "the halves of four sentences");
    expect(halves_for_planning("ああ").size() < 2, "a text with nowhere to cut has halves");

    std::printf("%s\n", errors ? "FAILED" : "ok");
    return errors ? 1 : 0;
}
