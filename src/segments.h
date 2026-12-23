#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace irodori {

/*
 * Utterance-amount control's planning: which segments a text is spoken in so that each stays about a limit of frames.
 * The limit is a target. A segment's length is predicted again when it is spoken, without the text around it, and a
 * stretch with nowhere safe to cut is taken whole.
 */

/** The longest pause a request may ask for between segments. */
constexpr int kMostSegmentPauseMs = 10000;
/** Under the 60 s (1500 frames) of the longest length, with slack for the prediction. */
constexpr int kMostSegmentFrames = 1450;

/**
 * The limit that max_frames, or the frames target_peak_mib leaves by the measured calibration, asks for, at most
 * kMostSegmentFrames; throws RequestError for both, neither, or one that leaves less than `shortest`, the frames of the
 * model's shortest speech.
 */
int segment_frame_limit(int max_frames, int target_peak_mib, int shortest);

/** Throws RequestError unless the pause is from 0 to kMostSegmentPauseMs. */
void check_segment_pause(int milliseconds);

/** A stretch [begin, end) of a text and the frames it is expected to take at the request's scale and speed. */
struct Stretch {
    size_t begin, end;
    float frames;
};

/**
 * The segments at the start of `text` that are spoken before anything is predicted, and where the rest begins, which is
 * never blank, or the text's size where the segments hold all of it. A text plainly past the limit by its characters
 * is packed by them, as far as its segments hold no digits, Latin or tags, whose length characters do not tell.
 */
struct Leading {
    std::vector<Stretch> segments;
    size_t rest = 0;
};
Leading leading_segments(const std::string & text, int limit, double scale, int shortest);

struct Segment {
    std::string text;
    float frames;
};

/**
 * The segments of the normalized `text` by its tokens' predicted frames: whole sentences and clauses packed up to the
 * limit, one alone past it cut between tokens, neither within a tag or a [...] span nor before a closing mark, with
 * the scopes open at the cut closed there and opened again. None is blank. Where the length is scaled, one too short for
 * the model, which would refuse it, joins the segment beside it.
 */
std::vector<Segment> plan_segments(const std::string & text, const std::vector<float> & token_frames,
                                   const std::vector<std::pair<size_t, size_t>> & token_spans, int limit, double scale, int shortest);

/** For each byte offset of `text`, its end included, whether a cut there would part a [...] span or a <...> tag itself. */
std::vector<bool> inside_tags(const std::string & text);

/** The scope tags open at `offset`, outermost first, each as it is written. */
std::vector<std::string> open_scopes(const std::string & text, size_t offset);

/** `text` in two at the sentence end nearest its middle, or the comma or space where that would leave under a tenth on a side. */
std::vector<std::string> halves_for_planning(const std::string & text);

}  // namespace irodori
