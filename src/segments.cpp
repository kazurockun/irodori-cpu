#include "segments.h"

#include <algorithm>
#include <cmath>
#include <string_view>

#include "error.h"
#include "sentences.h"
#include "text-normalizer.h"
#include "unicode.h"

namespace irodori {

namespace {

/** Predicted frames of a character of plain Japanese at the model's own rate (measured, 2026-12-18). */
constexpr double kFramesPerCharacter = 5.1;

/** A sentence's clause, or a sentence without a comma, as a byte range. */
struct Unit {
    size_t begin, end;
    bool sentence_end;
};

std::vector<Unit> units_of(const std::string & text) {
    std::vector<Unit> units;
    for (const auto & [begin, end] : cut_spans(text, Cut::Sentences)) {
        const auto clauses = cut_spans(text.substr(begin, end - begin), Cut::Clauses);
        for (size_t i = 0; i < clauses.size(); i++) {
            units.push_back({begin + clauses[i].first, begin + clauses[i].second, i + 1 == clauses.size()});
        }
    }
    return units;
}

/**
 * The tag or span that starts at text[i], as its end past the closing mark, or 0 for a mark that opens none: as
 * cut_spans() reads them, up to the next closing mark with no other opening one between.
 */
size_t mark_end(const std::string & text, size_t i) {
    const char open = text[i], close = open == '[' ? ']' : '>';
    if (open != '[' && open != '<') return 0;
    for (size_t j = i + 1; j < text.size() && text[j] != open; j++) {
        if (text[j] == close) return j + 1;
    }
    return 0;
}

/** Whether characters tell the length of `text`: no ASCII but spaces, and no full-width digit, letter or bracket, which normalize to it. */
bool plain(const std::string & text) {
    for (const uint32_t c : decode_utf8(text)) {
        if (c < 0x80 && c != ' ' && c != '\t' && c != '\n') return false;
        if ((c >= 0xFF10 && c <= 0xFF19) || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A) || c == 0xFF1C || c == 0xFF1E ||
            c == 0xFF3B || c == 0xFF3D) {
            return false;
        }
    }
    return true;
}

/** Whether a segment may end at `at`: not before a mark that belongs to what precedes it, nor after one that opens. */
bool parts_cleanly(const std::string & text, size_t at) {
    const std::string_view rest = std::string_view(text).substr(at), before = std::string_view(text).substr(0, at);
    // Normalized, so ！ and ？ are ASCII; the full-width ones stand for a text that is not.
    for (const std::string_view mark : {"。", "｡", "、", "､", "，", "．", "！", "？", "!", "?", ",", ".", "…", "ー", "」", "』", "）", "】", "〕", "〉", "》",
                                        "］", "｝", "｣", "”", "’", "\"", "'", ")", "]", "}", "</"}) {
        if (rest.substr(0, mark.size()) == mark) return false;
    }
    for (const std::string_view mark : {"「", "『", "（", "【", "〔", "〈", "《", "［", "｛", "｢", "“", "‘", "(", "{"}) {
        if (before.size() >= mark.size() && before.substr(before.size() - mark.size()) == mark) return false;
    }
    return true;
}

}  // namespace

int segment_frame_limit(int max_frames, int target_peak_mib, int shortest) {
    if (max_frames > 0 && target_peak_mib > 0) throw RequestError("invalid_argument", "give max_frames or target_peak_mib, not both", "target_peak_mib");
    if (target_peak_mib > 0) {
        if (target_peak_mib < 350) {
            throw RequestError("out_of_range", "target_peak_mib " + std::to_string(target_peak_mib) +
                                                   " is under the measured floor of about 350 MiB; give at least 350",
                               "target_peak_mib");
        }
        // About 339 MiB + 1.85 MiB per second of the segment, final combo low (2026-12-18), as an estimate: frames at
        // 25/s (hop 1920 at 48 kHz). Bounded as a double, as a large target's frames do not fit an int.
        return (int) std::min((double) kMostSegmentFrames, (target_peak_mib - 339) / 0.074);
    }
    if (max_frames < shortest) {
        throw RequestError("out_of_range", "max_frames is " + std::to_string(max_frames) + "; the model speaks at least " + std::to_string(shortest) +
                                               " frames at a time, so give at least that",
                           "max_frames");
    }
    return std::min(max_frames, kMostSegmentFrames);
}

void check_segment_pause(int milliseconds) {
    if (milliseconds >= 0 && milliseconds <= kMostSegmentPauseMs) return;
    throw RequestError("out_of_range", "segment_pause_ms is " + std::to_string(milliseconds) + "; it takes from 0 to " + std::to_string(kMostSegmentPauseMs),
                       "segment_pause_ms");
}

Leading leading_segments(const std::string & text, int limit, double scale, int shortest) {
    std::vector<Unit> units = units_of(text);
    // What normalizes to nothing at the end is no segment to come, and none that a pause should lead to.
    while (!units.empty() && normalize_text(text.substr(units.back().begin, units.back().end - units.back().begin)).empty()) units.pop_back();
    Leading out;
    if (units.empty()) return out;
    // The characters before each unit's begin and end, counted in one pass however many segments the text takes.
    std::vector<std::pair<size_t, size_t>> chars;
    size_t counted = 0, at = 0;
    const auto count_to = [&](size_t offset) {
        for (; at < offset; at++) counted += (text[at] & 0xC0) != 0x80;
        return counted;
    };
    for (const Unit & u : units) {
        const size_t before = count_to(u.begin);
        chars.push_back({before, count_to(u.end)});
    }
    const double per_character = kFramesPerCharacter * scale;
    size_t spoken = 0;  // the characters before out.rest
    for (size_t first = 0; first < units.size();) {
        const auto frames_to = [&](size_t characters) { return (double) (characters - spoken) * per_character; };
        if (frames_to(chars.back().second) <= 1.3 * limit) break;
        size_t next = first;
        for (; next < units.size(); next++) {
            // Up to 0.85 of the limit, as characters only estimate; ending with a sentence once 0.7 is full.
            if (next > first && (frames_to(chars[next].second) > 0.85 * limit ||
                                 (units[next - 1].sentence_end && frames_to(chars[next - 1].second) >= 0.7 * limit))) {
                break;
            }
            if ((double) (chars[next].second - chars[next].first) * per_character > 0.85 * limit) break;
        }
        if (next == first || next == units.size()) break;
        const size_t end = units[next - 1].end;
        const std::string segment = text.substr(out.rest, end - out.rest);
        if (!plain(segment)) break;
        const double frames = frames_to(chars[next - 1].second);
        // At another rate than its own the model refuses a length under its shortest: the prediction then plans both.
        if (scale != 1 && std::min(frames, frames_to(chars.back().second) - frames) < 2 * shortest) break;
        if (!normalize_text(segment).empty()) out.segments.push_back({out.rest, end, (float) frames});
        out.rest = end;
        spoken = chars[next - 1].second;
        first = next;
    }
    return out;
}

std::vector<bool> inside_tags(const std::string & text) {
    std::vector<bool> inside(text.size() + 1, false);
    for (size_t i = 0; i < text.size();) {
        const size_t end = mark_end(text, i);
        for (size_t k = i + 1; k < end; k++) inside[k] = true;
        i = std::max(i + 1, end);
    }
    return inside;
}

std::vector<std::string> open_scopes(const std::string & text, size_t offset) {
    std::vector<std::string> open;
    for (size_t i = 0; i < offset;) {
        const size_t end = mark_end(text, i);
        if (end > offset) break;
        if (end && text[i] == '<') {
            if (text[i + 1] != '/') open.push_back(text.substr(i, end - i));
            else if (!open.empty()) open.pop_back();
        }
        i = std::max(i + 1, end);
    }
    return open;
}

std::vector<Segment> plan_segments(const std::string & text, const std::vector<float> & token_frames,
                                   const std::vector<std::pair<size_t, size_t>> & token_spans, int limit, double scale, int shortest) {
    // Predicted frames of the text up to a byte offset, scaled as each segment's length will be.
    std::vector<float> sums(token_frames.size() + 1, 0);
    for (size_t i = 0; i < token_frames.size(); i++) sums[i + 1] = sums[i] + token_frames[i] * (float) scale;
    const auto frames_to = [&](size_t offset) {
        const auto after = std::upper_bound(token_spans.begin(), token_spans.end(), offset,
                                            [](size_t at, const std::pair<size_t, size_t> & span) { return at < span.second; });
        return sums[(size_t) (after - token_spans.begin())];
    };
    const auto frames_of = [&](size_t begin, size_t end) { return frames_to(end) - frames_to(begin); };
    std::vector<Unit> units = units_of(text);
    if (units.empty()) units.push_back({0, text.size(), true});

    // A cut inside a scope closes its tags at the segment's end and opens them again at the next one's start.
    struct Range {
        size_t begin, end;
        std::string prefix, suffix;
    };
    std::vector<Range> ranges;
    Range filling{units.front().begin, units.front().begin, "", ""};
    bool sentence_end = false;
    const std::vector<bool> inside = inside_tags(text);
    const auto flush = [&](size_t next) {
        if (filling.end > filling.begin) ranges.push_back(filling);
        filling = {next, next, "", ""};
    };
    for (const Unit & unit : units) {
        if (frames_of(unit.begin, unit.end) > (float) limit) {
            flush(unit.begin);
            while (frames_of(filling.begin, unit.end) > (float) limit) {
                size_t cut = filling.begin;
                for (const auto & span : token_spans) {
                    if (span.second <= filling.begin || span.second >= unit.end) continue;
                    if (frames_of(filling.begin, span.second) > (float) limit) break;
                    if (!inside[span.second] && parts_cleanly(text, span.second)) cut = span.second;
                }
                if (cut == filling.begin) break;  // nowhere to cut within the limit: the rest is taken whole
                std::string reopened;
                for (const std::string & tag : open_scopes(text, cut)) {
                    filling.suffix = "</" + tag.substr(1, tag.find_first_of(" >") - 1) + ">" + filling.suffix;
                    reopened += tag;
                }
                filling.end = cut;
                while (cut < unit.end && text[cut] == ' ') cut++;
                flush(cut);
                filling.prefix = reopened;
            }
        } else if (filling.end > filling.begin &&
                   (frames_of(filling.begin, unit.end) > (float) limit ||
                    (sentence_end && frames_of(filling.begin, filling.end) >= 0.7f * (float) limit))) {
            flush(unit.begin);
        } else if (filling.end == filling.begin) {
            filling.begin = unit.begin;
        }
        filling.end = unit.end;
        sentence_end = unit.sentence_end;
    }
    flush(text.size());

    if (scale != 1) {
        // Half as much again as the shortest, as a segment's own prediction differs from its share of the text's.
        const float least = 1.5f * (float) shortest;
        for (size_t i = 0; i < ranges.size() && ranges.size() > 1;) {
            if (frames_of(ranges[i].begin, ranges[i].end) >= least) {
                i++;
                continue;
            }
            const size_t into = i > 0 ? i - 1 : 0;
            ranges[into].end = ranges[into + 1].end;
            ranges[into].suffix = ranges[into + 1].suffix;
            ranges.erase(ranges.begin() + (std::ptrdiff_t) into + 1);
            i = into;
        }
    }
    std::vector<Segment> segments;
    for (const Range & r : ranges) {
        std::string spoken = r.prefix + text.substr(r.begin, r.end - r.begin) + r.suffix;
        if (!normalize_text(spoken).empty()) segments.push_back({std::move(spoken), frames_of(r.begin, r.end)});
    }
    return segments;
}

std::vector<std::string> halves_for_planning(const std::string & text) {
    std::vector<std::string> uneven;
    for (const Cut how : {Cut::Sentences, Cut::Clauses, Cut::Words}) {
        const auto spans = cut_spans(text, how);
        if (spans.size() < 2) continue;
        const double middle = (double) text.size() / 2;
        size_t best = 1;
        for (size_t k = 2; k < spans.size(); k++) {
            if (std::fabs((double) spans[k - 1].second - middle) < std::fabs((double) spans[best - 1].second - middle)) best = k;
        }
        std::vector<std::string> halves = {text.substr(spans.front().first, spans[best - 1].second - spans.front().first),
                                           text.substr(spans[best].first, spans.back().second - spans[best].first)};
        if (std::min(halves[0].size(), halves[1].size()) * 10 >= text.size()) return halves;
        if (uneven.empty()) uneven = std::move(halves);
    }
    return uneven;
}

}  // namespace irodori
