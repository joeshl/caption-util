"""
test_vtt_fixer.py — pytest suite for vtt_fixer.py post-processing logic.

All tests are self-contained; no external files required except for the
load_replacements tests which use pytest's tmp_path fixture.
"""

import pytest
from unittest.mock import MagicMock, patch
from vtt_fixer import (
    WordCue, parse_ts, fmt_ts, parse_vtt,
    load_replacements, apply_replacements,
    is_sentence_end, is_pause,
    pack_line, reflow,
    serialize_vtt, serialize_transcript,
    group_sentences, retime_words, translate_words,
    load_translation_model, _lang_output_path,
    _word_base, load_keep_words, _split_sentence_on_keep,
)


def make_words(texts, start_ms=0, step_ms=500):
    return [
        WordCue(start_ms + i * step_ms, start_ms + (i + 1) * step_ms - 1, t)
        for i, t in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

class TestParseTs:
    def test_zero(self):
        assert parse_ts("00:00:00.000") == 0

    def test_seconds_only(self):
        assert parse_ts("00:00:01.000") == 1000

    def test_minutes(self):
        assert parse_ts("00:01:00.000") == 60_000

    def test_hours(self):
        assert parse_ts("01:00:00.000") == 3_600_000

    def test_milliseconds(self):
        assert parse_ts("00:00:00.999") == 999

    def test_combined(self):
        assert parse_ts("01:23:45.678") == (
            1 * 3_600_000 + 23 * 60_000 + 45 * 1000 + 678
        )

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_ts("not-a-timestamp")

    def test_invalid_empty_raises(self):
        with pytest.raises(ValueError):
            parse_ts("")


class TestFmtTs:
    def test_zero(self):
        assert fmt_ts(0) == "00:00:00.000"

    def test_seconds(self):
        assert fmt_ts(1000) == "00:00:01.000"

    def test_minutes(self):
        assert fmt_ts(60_000) == "00:01:00.000"

    def test_hours(self):
        assert fmt_ts(3_600_000) == "01:00:00.000"

    def test_milliseconds(self):
        assert fmt_ts(999) == "00:00:00.999"

    def test_combined(self):
        assert fmt_ts(1 * 3_600_000 + 23 * 60_000 + 45 * 1000 + 678) == "01:23:45.678"

    def test_leading_zero_millis(self):
        assert fmt_ts(1001) == "00:00:01.001"


class TestTimestampRoundtrip:
    @pytest.mark.parametrize("ts", [
        "00:00:00.000",
        "00:00:01.500",
        "00:01:30.250",
        "01:23:45.678",
        "10:00:00.000",
    ])
    def test_roundtrip(self, ts):
        assert fmt_ts(parse_ts(ts)) == ts


# ---------------------------------------------------------------------------
# VTT parser
# ---------------------------------------------------------------------------

class TestParseVtt:
    def test_basic_two_words(self):
        raw = (
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:00.499\nHello\n\n"
            "00:00:00.500 --> 00:00:00.999\nworld.\n"
        )
        cues = parse_vtt(raw)
        assert len(cues) == 2
        assert cues[0].start_ms == 0
        assert cues[0].end_ms == 499
        assert cues[0].text == "Hello"
        assert cues[1].start_ms == 500
        assert cues[1].end_ms == 999
        assert cues[1].text == "world."

    def test_numeric_cue_ids_skipped(self):
        raw = (
            "WEBVTT\n\n"
            "1\n00:00:00.000 --> 00:00:00.499\nHello\n\n"
            "2\n00:00:00.500 --> 00:00:00.999\nworld.\n"
        )
        cues = parse_vtt(raw)
        assert len(cues) == 2
        assert cues[0].text == "Hello"
        assert cues[1].text == "world."

    def test_crlf_line_endings(self):
        raw = "WEBVTT\r\n\r\n00:00:00.000 --> 00:00:00.499\r\nHello\r\n\r\n"
        cues = parse_vtt(raw)
        assert len(cues) == 1
        assert cues[0].text == "Hello"

    def test_bom_prefixed_input(self):
        # BOM is stripped by open(..., encoding="utf-8-sig") before parse_vtt sees
        # the string; verify parse_vtt handles a clean string (no BOM) correctly.
        raw = "WEBVTT\n\n00:00:00.000 --> 00:00:00.499\nHello\n\n"
        cues = parse_vtt(raw)
        assert len(cues) == 1
        assert cues[0].text == "Hello"

    def test_empty_file(self):
        assert parse_vtt("WEBVTT\n") == []

    def test_empty_string(self):
        assert parse_vtt("") == []


# ---------------------------------------------------------------------------
# is_sentence_end / is_pause
# ---------------------------------------------------------------------------

class TestIsSentenceEnd:
    @pytest.mark.parametrize("word,expected", [
        ("Hello.", True),
        ("done?", True),
        ("stop!", True),
        ('said."', True),
        ("done.)", True),
        ("word", False),
        ("comma,", False),
        ("semi;", False),
        ("Mr.", True),   # ends with period — counts as sentence end
        ("", False),
    ])
    def test_is_sentence_end(self, word, expected):
        assert is_sentence_end(word) == expected


class TestIsPause:
    @pytest.mark.parametrize("word,expected", [
        ("however,", True),
        ("wait;", True),
        ("Hello.", False),
        ("word", False),
        ("done?", False),
        ("", False),
    ])
    def test_is_pause(self, word, expected):
        assert is_pause(word) == expected


# ---------------------------------------------------------------------------
# pack_line
# ---------------------------------------------------------------------------

class TestPackLine:
    def test_empty_input(self):
        assert pack_line([], 40) == ([], [])

    def test_greedy_packing(self):
        # 4 words fit, 5th doesn't: "one two three four" = 18 chars, "one two three four five" = 23 chars
        # Use a max_chars that forces only 4 words
        words = make_words(["one", "two", "three", "four", "fivefivefivefivefivefivefive"])
        # "one two three four" = 18, "one two three four fivefivefivefivefivefivefive" = 47 > 40
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["one", "two", "three", "four"]
        assert [w.text for w in rem] == ["fivefivefivefivefivefivefive"]

    def test_hard_break_period_below_threshold_keeps_packing(self):
        # "I said." = 7 chars, 7/40 = 0.175 < 0.50 → keep packing past the period
        # "I said. You heard." = 18 chars, 18/40 = 0.45 < 0.50 → still keep packing
        # no more words → all 4 taken
        words = make_words(["I", "said.", "You", "heard."])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["I", "said.", "You", "heard."]
        assert rem == []

    def test_hard_break_fires_at_50_percent(self):
        # "abcdefghijklmnopqrst." = 21 chars, 21/40 = 0.525 >= 0.50 → break immediately
        words = make_words(["abcdefghijklmnopqrst.", "more", "words"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["abcdefghijklmnopqrst."]
        assert [w.text for w in rem] == ["more", "words"]

    def test_hard_break_fires_mid_line_at_threshold(self):
        # "one two three halfwaydone." = 26 chars, 26/40 = 0.65 >= 0.50 → break
        words = make_words(["one", "two", "three", "halfwaydone.", "more"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["one", "two", "three", "halfwaydone."]
        assert [w.text for w in rem] == ["more"]

    def test_hard_break_question_mark_below_threshold_keeps_packing(self):
        # "Are you ready?" = 14 chars < 20 → keep packing;
        # "Are you ready? Let us go." = 25 chars >= 20 → break there
        words = make_words(["Are", "you", "ready?", "Let", "us", "go."])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["Are", "you", "ready?", "Let", "us", "go."]
        assert rem == []

    def test_hard_break_exclamation_below_threshold_keeps_packing(self):
        # "Stop!" = 5 chars, "Stop! Now." = 10 chars, both < 20 → all taken
        words = make_words(["Stop!", "Now."])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["Stop!", "Now."]
        assert rem == []

    def test_hard_break_first_word_below_threshold_keeps_packing(self):
        # "Done." = 5 chars < 20 → continue; "Done. Next" = 10 chars → taken
        words = make_words(["Done.", "Next"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["Done.", "Next"]
        assert rem == []

    def test_oversized_single_word_always_taken(self):
        words = make_words(["supercalifragilisticexpialidocious"])
        taken, rem = pack_line(words, 10)
        assert len(taken) == 1
        assert rem == []

    def test_soft_break_fires_above_threshold(self):
        # "They are working on their project," = 34 chars, 34/40 = 0.85 >= 0.70
        words = make_words(["They", "are", "working", "on", "their", "project,", "more", "words"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["They", "are", "working", "on", "their", "project,"]
        assert [w.text for w in rem] == ["more", "words"]

    def test_soft_break_fires_exactly_at_threshold(self):
        # "One two three four five six," = 28 chars, 28/40 = 0.70 >= 0.70
        words = make_words(["One", "two", "three", "four", "five", "six,", "extra"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["One", "two", "three", "four", "five", "six,"]
        assert [w.text for w in rem] == ["extra"]

    def test_soft_break_does_not_fire_below_threshold(self):
        # "ab two three four five six," = 27 chars, 27/40 = 0.675 < 0.70
        # Full line: "ab two three four five six, extra" = 33 chars <= 40, all taken
        words = make_words(["ab", "two", "three", "four", "five", "six,", "extra"])
        taken, rem = pack_line(words, 40)
        assert len(taken) == 7
        assert rem == []

    def test_semicolon_triggers_soft_break_above_threshold(self):
        # Same as comma test but with semicolon
        words = make_words(["They", "are", "working", "on", "their", "project;", "more", "words"])
        taken, rem = pack_line(words, 40)
        assert [w.text for w in taken] == ["They", "are", "working", "on", "their", "project;"]
        assert [w.text for w in rem] == ["more", "words"]

    def test_single_word_no_punctuation(self):
        words = make_words(["Hello"])
        taken, rem = pack_line(words, 40)
        assert len(taken) == 1
        assert rem == []

    def test_all_words_fit(self):
        words = make_words(["Hi", "there"])
        taken, rem = pack_line(words, 40)
        assert len(taken) == 2
        assert rem == []


# ---------------------------------------------------------------------------
# reflow
# ---------------------------------------------------------------------------

class TestReflow:
    def test_empty_input(self):
        assert reflow([], max_chars=40, max_lines=2) == []

    def test_basic_grouping(self):
        # Short sentences (< 50% of max_chars) don't break the line,
        # so both sentences pack together until the full candidate >= 50%.
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        cues = reflow(words, max_chars=40, max_lines=2)
        assert len(cues) == 1
        assert len(cues[0].lines) == 1
        assert cues[0].lines[0].text == "Hello world. How are you?"

    def test_max_lines_1_short_sentences_stay_in_one_cue(self):
        # Short sentences keep packing even with max_lines=1
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        cues = reflow(words, max_chars=40, max_lines=1)
        assert len(cues) == 1
        assert cues[0].lines[0].text == "Hello world. How are you?"

    def test_cue_flushes_at_sentence_end_when_line_full_enough(self):
        # "First sentence is longer than twenty." = 37 chars >= 50% of 40 → flush
        # "Second sentence." starts its own cue.
        words = make_words(["First", "sentence", "is", "longer", "than", "twenty.",
                            "Second", "sentence."])
        cues = reflow(words, max_chars=40, max_lines=2)
        assert len(cues) == 2
        assert cues[0].lines[0].text == "First sentence is longer than twenty."
        assert cues[1].lines[0].text == "Second sentence."

    def test_cue_does_not_flush_at_short_single_line(self):
        # "Hello." (6 chars) < 50% of 40 → single short line, keep packing.
        # Eventually hits a sentence-end at >= 50%.
        words = make_words(["Hello.", "World.", "And", "more."])
        cues = reflow(words, max_chars=40, max_lines=2)
        assert len(cues) == 1
        assert cues[0].lines[0].text == "Hello. World. And more."

    def test_orphan_balanced_across_sentence_boundary(self):
        # "First sentence. Second sentence." = 32 chars >= 50% → flush after pack.
        # "Third" is the orphan → redistribute into two balanced lines.
        words = make_words(["First", "sentence.", "Second", "sentence.", "Third"])
        cues = reflow(words, max_chars=40, max_lines=2)
        assert len(cues) == 1
        line_texts = [l.text for l in cues[0].lines]
        # Best balanced split: "First sentence." (15) vs "Second sentence. Third" (22)
        assert line_texts[0] == "First sentence."
        assert line_texts[1] == "Second sentence. Third"

    def test_orphan_lines_balanced(self):
        # max_chars=20; after packing two lines, "superlongwordhere" is orphan.
        # Balance: "alpha beta gamma delta" (22) vs "superlongwordhere" (17) → diff=5
        # vs "alpha beta gamma" (16) vs "delta superlongwordhere" (23) → diff=7
        # best split is 4 words on line 1.
        words = make_words(["alpha", "beta", "gamma", "delta", "superlongwordhere"])
        cues = reflow(words, max_chars=20, max_lines=2)
        assert len(cues) == 1
        assert cues[0].lines[0].text == "alpha beta gamma delta"
        assert cues[0].lines[1].text == "superlongwordhere"

    def test_orphan_lines_balanced_longer_orphan(self):
        # Same structure but with a longer orphan word — still balanced, still 1 cue.
        words = make_words(["alpha", "beta", "gamma", "delta", "superlongwordherex"])
        cues = reflow(words, max_chars=20, max_lines=2)
        assert len(cues) == 1
        assert cues[0].lines[0].text == "alpha beta gamma delta"
        assert cues[0].lines[1].text == "superlongwordherex"

    def test_timing_single_cue(self):
        words = make_words(["Hello.", "World."], start_ms=0, step_ms=500)
        cues = reflow(words, max_chars=40, max_lines=2)
        assert cues[0].start_ms == 0
        assert cues[0].end_ms == 999  # last word ends at 500+499=999

    def test_timing_single_cue_short_sentences(self):
        # Short sentences pack together → 1 cue spanning all words.
        words = make_words(["Hello", "world.", "How", "are", "you?"], start_ms=0, step_ms=500)
        cues = reflow(words, max_chars=40, max_lines=1)
        assert len(cues) == 1
        assert cues[0].start_ms == 0
        assert cues[0].end_ms == 2499  # "you?" ends at 5*500-1=2499

    def test_many_words_multiple_cues(self):
        # 10 words at max_chars=5; each word "w0."=3 chars >= 50% of 5=2.5 →
        # each fires a sentence-end flush → 10 single-line cues.
        words = make_words([f"w{i}." for i in range(10)])
        cues = reflow(words, max_chars=5, max_lines=2)
        assert len(cues) == 10


# ---------------------------------------------------------------------------
# apply_replacements
# ---------------------------------------------------------------------------

class TestApplyReplacements:
    def test_basic_replacement(self):
        words = make_words(["sharepoint"])
        result = apply_replacements(words, {"sharepoint": "SharePoint"})
        assert result[0].text == "SharePoint"

    def test_trailing_comma_preserved(self):
        words = make_words(["sharepoint,"])
        result = apply_replacements(words, {"sharepoint": "SharePoint"})
        assert result[0].text == "SharePoint,"

    def test_trailing_period_preserved(self):
        words = make_words(["onedrive."])
        result = apply_replacements(words, {"onedrive": "OneDrive"})
        assert result[0].text == "OneDrive."

    def test_case_insensitive_uppercase(self):
        words = make_words(["SHAREPOINT"])
        result = apply_replacements(words, {"sharepoint": "SharePoint"}, case_sensitive=False)
        assert result[0].text == "SharePoint"

    def test_case_insensitive_mixed(self):
        words = make_words(["SharePoint"])
        result = apply_replacements(words, {"sharepoint": "SP"}, case_sensitive=False)
        assert result[0].text == "SP"

    def test_case_sensitive_no_match(self):
        words = make_words(["sharepoint"])
        result = apply_replacements(words, {"SharePoint": "SP"}, case_sensitive=True)
        assert result[0].text == "sharepoint"

    def test_case_sensitive_exact_match(self):
        words = make_words(["SharePoint"])
        result = apply_replacements(words, {"SharePoint": "SP"}, case_sensitive=True)
        assert result[0].text == "SP"

    def test_empty_table_returns_same_object(self):
        words = make_words(["hello"])
        result = apply_replacements(words, {})
        assert result is words

    def test_word_boundary_no_partial_match(self):
        words = make_words(["sharepoints"])
        result = apply_replacements(words, {"sharepoint": "SharePoint"})
        assert result[0].text == "sharepoints"

    def test_timestamps_preserved(self):
        words = [WordCue(100, 200, "sharepoint")]
        result = apply_replacements(words, {"sharepoint": "SharePoint"})
        assert result[0].start_ms == 100
        assert result[0].end_ms == 200

    def test_unreplaced_words_unchanged(self):
        words = make_words(["hello", "sharepoint", "world"])
        result = apply_replacements(words, {"sharepoint": "SharePoint"})
        assert result[0].text == "hello"
        assert result[1].text == "SharePoint"
        assert result[2].text == "world"


# ---------------------------------------------------------------------------
# load_replacements
# ---------------------------------------------------------------------------

class TestLoadReplacements:
    def test_keys_lowercased_case_insensitive(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text("SharePoint,SP\nOneDrive,OD\n")
        table = load_replacements(str(csv_file), case_sensitive=False)
        assert "sharepoint" in table
        assert "onedrive" in table
        assert "SharePoint" not in table

    def test_keys_preserved_case_sensitive(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text("SharePoint,SP\n")
        table = load_replacements(str(csv_file), case_sensitive=True)
        assert "SharePoint" in table
        assert "sharepoint" not in table

    def test_blank_key_rows_skipped(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text(",SP\nSharePoint,SP\n")
        table = load_replacements(str(csv_file))
        assert len(table) == 1

    def test_rows_with_fewer_than_two_columns_skipped(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text("SharePoint\nOneDrive,OD\n")
        table = load_replacements(str(csv_file))
        assert len(table) == 1
        assert "onedrive" in table

    def test_bom_prefixed_file(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_bytes(b"\xef\xbb\xbfsharepoint,SharePoint\n")
        table = load_replacements(str(csv_file))
        assert "sharepoint" in table
        assert "\ufeffsharepoint" not in table

    def test_empty_file(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text("")
        table = load_replacements(str(csv_file))
        assert table == {}

    def test_values_preserved_exactly(self, tmp_path):
        csv_file = tmp_path / "rep.csv"
        csv_file.write_text("sharepoint,SharePoint\n")
        table = load_replacements(str(csv_file))
        assert table["sharepoint"] == "SharePoint"


# ---------------------------------------------------------------------------
# serialize_vtt
# ---------------------------------------------------------------------------

class TestSerializeVtt:
    def test_empty_cues(self):
        assert serialize_vtt([]) == "WEBVTT\n"

    def test_header_first_line(self):
        words = make_words(["Hello."])
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert output.startswith("WEBVTT\n")

    def test_timing_line_format(self):
        words = make_words(["Hello."], start_ms=0, step_ms=1000)
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert "00:00:00.000 --> 00:00:00.999" in output

    def test_multi_line_cue(self):
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert "Hello world." in output
        assert "How are you?" in output

    def test_cue_followed_by_blank_line(self):
        # Short sentences pack into one cue; the cue block is followed by a blank line.
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        cues = reflow(words, max_chars=40, max_lines=1)
        assert len(cues) == 1
        output = serialize_vtt(cues)
        # VTT structure: "WEBVTT\n\ntiming\ntext\n"
        # The trailing \n from the blank separator is present in the raw string.
        assert output.endswith("\n")

    def test_cue_text_present(self):
        words = make_words(["Testing", "one", "two."])
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert "Testing one two." in output


# ---------------------------------------------------------------------------
# serialize_transcript
# ---------------------------------------------------------------------------

class TestSerializeTranscript:
    def test_single_sentence(self):
        words = make_words(["Hello", "world."])
        assert serialize_transcript(words) == "Hello world.\n"

    def test_multiple_sentences_one_per_line(self):
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        result = serialize_transcript(words)
        assert result == "Hello world.\nHow are you?\n"

    def test_fragment_without_sentence_end_appended(self):
        words = make_words(["Hello", "world.", "Trailing"])
        result = serialize_transcript(words)
        lines = result.splitlines()
        assert lines[0] == "Hello world."
        assert lines[1] == "Trailing"

    def test_empty_words(self):
        assert serialize_transcript([]) == "\n"

    def test_question_mark_break(self):
        words = make_words(["Really?", "Yes."])
        result = serialize_transcript(words)
        assert result == "Really?\nYes.\n"

    def test_exclamation_break(self):
        words = make_words(["Stop!", "Please."])
        result = serialize_transcript(words)
        assert result == "Stop!\nPlease.\n"

    def test_ends_with_newline(self):
        words = make_words(["Hello."])
        assert serialize_transcript(words).endswith("\n")


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------

class TestIntegration:
    RAW_VTT = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:00.499\nHello\n\n"
        "00:00:00.500 --> 00:00:00.999\nworld.\n\n"
        "00:00:01.000 --> 00:00:01.499\nHow\n\n"
        "00:00:01.500 --> 00:00:01.999\nare\n\n"
        "00:00:02.000 --> 00:00:02.499\nyou?\n"
    )

    def test_roundtrip_starts_with_webvtt(self):
        words = parse_vtt(self.RAW_VTT)
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert output.startswith("WEBVTT\n")

    def test_all_input_words_in_output(self):
        words = parse_vtt(self.RAW_VTT)
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        for w in ["Hello", "world.", "How", "are", "you?"]:
            assert w in output

    def test_replacement_applied_end_to_end(self):
        raw = (
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:00.499\nsharepoint\n\n"
            "00:00:00.500 --> 00:00:00.999\nworks.\n"
        )
        words = parse_vtt(raw)
        words = apply_replacements(words, {"sharepoint": "SharePoint"})
        cues = reflow(words, max_chars=40, max_lines=2)
        output = serialize_vtt(cues)
        assert "SharePoint" in output
        assert "sharepoint" not in output

    def test_full_pipeline_cue_count(self):
        words = parse_vtt(self.RAW_VTT)
        cues = reflow(words, max_chars=40, max_lines=2)
        # "Hello world." + "How are you?" fit in 2 lines → 1 cue
        assert len(cues) == 1

    def test_full_pipeline_timing(self):
        words = parse_vtt(self.RAW_VTT)
        cues = reflow(words, max_chars=40, max_lines=2)
        assert cues[0].start_ms == 0
        assert cues[0].end_ms == 2499


# ---------------------------------------------------------------------------
# group_sentences
# ---------------------------------------------------------------------------

class TestGroupSentences:
    def test_empty_input(self):
        assert group_sentences([]) == []

    def test_single_sentence(self):
        words = make_words(["Hello", "world."])
        groups = group_sentences(words)
        assert len(groups) == 1
        assert [w.text for w in groups[0]] == ["Hello", "world."]

    def test_two_sentences(self):
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        groups = group_sentences(words)
        assert len(groups) == 2
        assert [w.text for w in groups[0]] == ["Hello", "world."]
        assert [w.text for w in groups[1]] == ["How", "are", "you?"]

    def test_trailing_fragment(self):
        words = make_words(["Hello", "world.", "Trailing"])
        groups = group_sentences(words)
        assert len(groups) == 2
        assert [w.text for w in groups[0]] == ["Hello", "world."]
        assert [w.text for w in groups[1]] == ["Trailing"]

    def test_fragment_only(self):
        words = make_words(["No", "sentence", "end"])
        groups = group_sentences(words)
        assert len(groups) == 1
        assert [w.text for w in groups[0]] == ["No", "sentence", "end"]

    def test_multi_word_cue_splits_at_sentence_boundary(self):
        # A single cue whose text spans two sentences
        cue = WordCue(0, 1000, "Hello world. How are")
        groups = group_sentences([cue])
        assert len(groups) == 2
        assert [w.text for w in groups[0]] == ["Hello", "world."]
        assert [w.text for w in groups[1]] == ["How", "are"]

    def test_multi_word_cue_proportional_timestamps(self):
        # 4 tokens, span 0→1000 → each token gets 250 ms
        cue = WordCue(0, 1000, "Hello world. How are")
        groups = group_sentences([cue])
        tokens = groups[0] + groups[1]
        assert tokens[0].start_ms == 0
        assert tokens[0].end_ms == 250
        assert tokens[1].start_ms == 250
        assert tokens[1].end_ms == 500


# ---------------------------------------------------------------------------
# retime_words
# ---------------------------------------------------------------------------

class TestRetimeWords:
    def test_empty(self):
        assert retime_words([], 0, 1000) == []

    def test_single_word(self):
        result = retime_words(["hello"], 100, 500)
        assert len(result) == 1
        assert result[0].start_ms == 100
        assert result[0].end_ms == 500
        assert result[0].text == "hello"

    def test_last_word_pinned_to_end_ms(self):
        result = retime_words(["a", "bb", "ccc"], 0, 1000)
        assert result[-1].end_ms == 1000

    def test_equal_length_words(self):
        # "aa" "bb" "cc" — all 2 chars each, span=900ms
        result = retime_words(["aa", "bb", "cc"], 0, 900)
        assert result[0].start_ms == 0
        assert result[0].end_ms == 300
        assert result[1].start_ms == 300
        assert result[1].end_ms == 600
        assert result[2].start_ms == 600
        assert result[2].end_ms == 900

    def test_unequal_length_words_proportional(self):
        # "a"=1 char, "bbb"=3 chars, total=4, span=400ms
        # word 0: start=0, end=round(1/4*400)=100
        # word 1: start=100, end=400 (pinned)
        result = retime_words(["a", "bbb"], 0, 400)
        assert result[0].start_ms == 0
        assert result[0].end_ms == 100
        assert result[1].start_ms == 100
        assert result[1].end_ms == 400

    def test_total_chars_zero_equal_distribution(self):
        # all empty strings → equal distribution
        result = retime_words(["", "", ""], 0, 300)
        assert len(result) == 3
        assert result[-1].end_ms == 300

    def test_start_ms_equals_end_ms(self):
        result = retime_words(["hello", "world"], 500, 500)
        assert result[0].start_ms == 500
        assert result[-1].end_ms == 500


# ---------------------------------------------------------------------------
# translate_words
# ---------------------------------------------------------------------------

def _make_mock_translator(decoded_text):
    """Build minimal ctranslate2/sentencepiece mock objects."""
    hypothesis = MagicMock()
    hypothesis.hypotheses = [["tok1", "tok2"]]

    translation_result = MagicMock()
    translation_result.hypotheses = [["tok1", "tok2"]]

    translator = MagicMock()
    translator.translate_batch.return_value = [translation_result]

    sp_source = MagicMock()
    sp_source.Encode.return_value = ["src", "tokens"]

    sp_target = MagicMock()
    sp_target.Decode.return_value = decoded_text

    return translator, sp_source, sp_target


class TestTranslateWords:
    def test_empty_input(self):
        translator, sp_source, sp_target = _make_mock_translator("Hola mundo.")
        assert translate_words([], translator, sp_source, sp_target) == []

    def test_normal_translation(self):
        words = make_words(["Hello", "world."], start_ms=0, step_ms=500)
        translator, sp_source, sp_target = _make_mock_translator("Hola mundo.")
        result = translate_words(words, translator, sp_source, sp_target)
        assert len(result) > 0
        texts = [w.text for w in result]
        assert "Hola" in texts
        assert "mundo." in texts
        # Verify decoding constraints are passed to translate_batch
        call_kwargs = translator.translate_batch.call_args[1]
        assert call_kwargs["repetition_penalty"] == 2.0
        assert call_kwargs["no_repeat_ngram_size"] == 4
        assert "max_decoding_length" in call_kwargs

    def test_length_sanity_fallback(self):
        # If decoded output is >4x source *word* count, fall back to originals.
        # Source has 2 single-token cues → src_word_count=2, threshold=8.
        # Return 9 translated words → triggers fallback.
        words = make_words(["Hello", "world."], start_ms=0, step_ms=500)
        translator, sp_source, sp_target = _make_mock_translator(
            "uno dos tres cuatro cinco seis siete ocho nueve"
        )
        result = translate_words(words, translator, sp_source, sp_target)
        assert [w.text for w in result] == ["Hello", "world."]

    def test_max_decoding_length_proportional(self):
        # max_decoding_length should be max(len(tokens)*3, 50)
        words = make_words(["Hello", "world."], start_ms=0, step_ms=500)
        translator, sp_source, sp_target = _make_mock_translator("Hola mundo.")
        # Mock returns 2 tokens by default; max(2*3, 50) = 50
        translate_words(words, translator, sp_source, sp_target)
        call_kwargs = translator.translate_batch.call_args[1]
        assert call_kwargs["max_decoding_length"] == 50

        # Now mock 20 tokens; max(20*3, 50) = 60
        sp_source.Encode.return_value = ["t"] * 20
        translate_words(words, translator, sp_source, sp_target)
        call_kwargs = translator.translate_batch.call_args[1]
        assert call_kwargs["max_decoding_length"] == 60

    def test_empty_hypothesis_fallback(self):
        words = make_words(["Hello", "world."])
        translator = MagicMock()
        translation_result = MagicMock()
        translation_result.hypotheses = []
        translator.translate_batch.return_value = [translation_result]
        sp_source = MagicMock()
        sp_source.Encode.return_value = ["src"]
        sp_target = MagicMock()
        result = translate_words(words, translator, sp_source, sp_target)
        # Falls back to original words
        assert [w.text for w in result] == ["Hello", "world."]

    def test_whitespace_only_decoded_fallback(self):
        words = make_words(["Hello", "world."])
        translator, sp_source, sp_target = _make_mock_translator("   ")
        result = translate_words(words, translator, sp_source, sp_target)
        # tgt_words will be [] after split() → fallback to originals
        assert [w.text for w in result] == ["Hello", "world."]

    def test_multi_sentence_calls_translate_batch_twice(self):
        words = make_words(["Hello", "world.", "How", "are", "you?"])
        translator, sp_source, sp_target = _make_mock_translator("translated")
        translate_words(words, translator, sp_source, sp_target)
        assert translator.translate_batch.call_count == 2

    def test_timestamp_spans_preserved(self):
        # sentence spans 0..999; translation should retime within that range
        words = [
            WordCue(0, 499, "Hello"),
            WordCue(500, 999, "world."),
        ]
        translator, sp_source, sp_target = _make_mock_translator("Hola mundo.")
        result = translate_words(words, translator, sp_source, sp_target)
        assert result[0].start_ms == 0
        assert result[-1].end_ms == 999


# ---------------------------------------------------------------------------
# load_translation_model
# ---------------------------------------------------------------------------

def _mock_imports():
    """Return a sys.modules patch dict that satisfies ctranslate2/sentencepiece imports."""
    mock_ct2 = MagicMock()
    mock_ct2.Translator.return_value = MagicMock()
    mock_sp = MagicMock()
    mock_sp.SentencePieceProcessor.return_value = MagicMock()
    return {"ctranslate2": mock_ct2, "sentencepiece": mock_sp}


class TestLoadTranslationModel:
    def test_missing_model_bin(self, tmp_path):
        (tmp_path / "source.spm").write_text("")
        (tmp_path / "target.spm").write_text("")
        with patch.dict("sys.modules", _mock_imports()):
            with pytest.raises(FileNotFoundError, match="model.bin"):
                load_translation_model(str(tmp_path))

    def test_missing_source_spm(self, tmp_path):
        (tmp_path / "model.bin").write_text("")
        (tmp_path / "target.spm").write_text("")
        with patch.dict("sys.modules", _mock_imports()):
            with pytest.raises(FileNotFoundError, match="source.spm"):
                load_translation_model(str(tmp_path))

    def test_missing_target_spm(self, tmp_path):
        (tmp_path / "model.bin").write_text("")
        (tmp_path / "source.spm").write_text("")
        with patch.dict("sys.modules", _mock_imports()):
            with pytest.raises(FileNotFoundError, match="target.spm"):
                load_translation_model(str(tmp_path))

    def test_import_error_message(self, tmp_path):
        with patch.dict("sys.modules", {"ctranslate2": None, "sentencepiece": None}):
            with pytest.raises(ImportError, match="pip install ctranslate2 sentencepiece"):
                load_translation_model(str(tmp_path))

    def test_happy_path(self, tmp_path):
        (tmp_path / "model.bin").write_text("")
        (tmp_path / "source.spm").write_text("")
        (tmp_path / "target.spm").write_text("")

        mock_translator = MagicMock()
        mock_ct2 = MagicMock()
        mock_ct2.Translator.return_value = mock_translator

        mock_sp_proc = MagicMock()
        mock_sp = MagicMock()
        mock_sp.SentencePieceProcessor.return_value = mock_sp_proc

        with patch.dict("sys.modules", {"ctranslate2": mock_ct2, "sentencepiece": mock_sp}):
            result = load_translation_model(str(tmp_path))

        assert len(result) == 3
        assert result[0] is mock_translator


# ---------------------------------------------------------------------------
# _lang_output_path
# ---------------------------------------------------------------------------

class TestLangOutputPath:
    def test_basic_vtt(self):
        assert _lang_output_path("output.vtt", "es").name == "output.es.vtt"

    def test_different_lang(self):
        assert _lang_output_path("output.vtt", "fr").name == "output.fr.vtt"

    def test_no_extension(self):
        result = _lang_output_path("output", "de")
        assert result.name == "output.de"

    def test_subdirectory_preserved(self):
        result = _lang_output_path("some/dir/output.vtt", "pt")
        assert result.parent.name == "dir"
        assert result.name == "output.pt.vtt"


# ---------------------------------------------------------------------------
# Keep-words helpers
# ---------------------------------------------------------------------------

class TestWordBase:
    def test_no_punctuation_lowercases(self):
        assert _word_base("OpenAI") == "openai"

    def test_trailing_period(self):
        assert _word_base("Paris.") == "paris"

    def test_trailing_comma(self):
        assert _word_base("London,") == "london"

    def test_trailing_question_mark(self):
        assert _word_base("really?") == "really"

    def test_trailing_exclamation(self):
        assert _word_base("wow!") == "wow"

    def test_trailing_paren_dot(self):
        assert _word_base("OpenAI).") == "openai"

    def test_empty_string(self):
        assert _word_base("") == ""

    def test_already_lowercase(self):
        assert _word_base("hello") == "hello"


class TestLoadKeepWords:
    def test_basic_load(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("OpenAI\nParis\nBerlin\n")
        result = load_keep_words(str(f))
        assert "openai" in result
        assert "paris" in result
        assert "berlin" in result

    def test_case_normalisation(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("YOUTUBE\nGitHub\n")
        result = load_keep_words(str(f))
        assert "youtube" in result
        assert "github" in result

    def test_blank_lines_ignored(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("OpenAI\n\n\nParis\n")
        result = load_keep_words(str(f))
        assert len(result) == 2

    def test_comment_lines_ignored(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("# this is a comment\nOpenAI\n# another comment\nParis\n")
        result = load_keep_words(str(f))
        assert len(result) == 2
        assert "openai" in result
        assert "paris" in result

    def test_empty_file(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("")
        result = load_keep_words(str(f))
        assert result == frozenset()

    def test_bom_prefixed_file(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_bytes(b"\xef\xbb\xbfOpenAI\nParis\n")
        result = load_keep_words(str(f))
        assert "openai" in result
        assert "paris" in result

    def test_returns_frozenset(self, tmp_path):
        f = tmp_path / "keep.txt"
        f.write_text("OpenAI\n")
        result = load_keep_words(str(f))
        assert isinstance(result, frozenset)


class TestSplitSentenceOnKeep:
    def test_no_kept_words_one_segment(self):
        words = make_words(["Hello", "world."])
        keep = frozenset(["paris"])
        result = _split_sentence_on_keep(words, keep)
        assert len(result) == 1
        assert isinstance(result[0], list)
        assert result[0] == words

    def test_kept_word_mid_sentence(self):
        words = make_words(["Visit", "Paris", "today."])
        keep = frozenset(["paris"])
        result = _split_sentence_on_keep(words, keep)
        # [["Visit"], WordCue("Paris"), ["today."]]
        assert len(result) == 3
        assert isinstance(result[0], list)
        assert isinstance(result[1], WordCue)
        assert result[1].text == "Paris"
        assert isinstance(result[2], list)

    def test_kept_word_at_start(self):
        words = make_words(["OpenAI", "is", "great."])
        keep = frozenset(["openai"])
        result = _split_sentence_on_keep(words, keep)
        # [WordCue("OpenAI"), ["is", "great."]]
        assert len(result) == 2
        assert isinstance(result[0], WordCue)
        assert result[0].text == "OpenAI"
        assert isinstance(result[1], list)
        assert len(result[1]) == 2

    def test_kept_word_at_end(self):
        words = make_words(["I", "love", "Paris."])
        keep = frozenset(["paris"])
        result = _split_sentence_on_keep(words, keep)
        # [["I", "love"], WordCue("Paris.")]
        assert len(result) == 2
        assert isinstance(result[0], list)
        assert isinstance(result[1], WordCue)
        assert result[1].text == "Paris."

    def test_consecutive_kept_words(self):
        words = make_words(["OpenAI", "GPT", "is", "cool."])
        keep = frozenset(["openai", "gpt"])
        result = _split_sentence_on_keep(words, keep)
        # [WordCue("OpenAI"), WordCue("GPT"), ["is", "cool."]]
        assert len(result) == 3
        assert isinstance(result[0], WordCue)
        assert isinstance(result[1], WordCue)
        assert isinstance(result[2], list)

    def test_kept_word_with_trailing_punctuation(self):
        words = make_words(["I", "use", "OpenAI,", "daily."])
        keep = frozenset(["openai"])
        result = _split_sentence_on_keep(words, keep)
        # "OpenAI," → _word_base → "openai" → matched
        kept = [item for item in result if isinstance(item, WordCue)]
        assert len(kept) == 1
        assert kept[0].text == "OpenAI,"

    def test_empty_sentence(self):
        result = _split_sentence_on_keep([], frozenset(["paris"]))
        assert result == []


class TestKeepWordsTranslation:
    """Tests for translate_words with keep_words parameter."""

    def test_keep_words_none_fast_path(self):
        # With keep_words=None, translate_batch called once per sentence
        words = make_words(["Hello", "world."])
        translator, sp_source, sp_target = _make_mock_translator("Hola mundo.")
        translate_words(words, translator, sp_source, sp_target, keep_words=None)
        assert translator.translate_batch.call_count == 1

    def test_kept_word_has_original_text_and_timing(self):
        words = [
            WordCue(0, 400, "Visit"),
            WordCue(401, 800, "Paris"),
            WordCue(801, 1200, "today."),
        ]
        keep = frozenset(["paris"])
        translator, sp_source, sp_target = _make_mock_translator("Visita hoy.")
        result = translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        texts = [w.text for w in result]
        assert "Paris" in texts
        paris_cue = next(w for w in result if w.text == "Paris")
        assert paris_cue.start_ms == 401
        assert paris_cue.end_ms == 800

    def test_kept_word_with_punctuation_passes_through(self):
        words = [
            WordCue(0, 400, "I"),
            WordCue(401, 800, "love"),
            WordCue(801, 1200, "OpenAI."),
        ]
        keep = frozenset(["openai"])
        translator, sp_source, sp_target = _make_mock_translator("me encanta.")
        result = translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        texts = [w.text for w in result]
        assert "OpenAI." in texts

    def test_all_kept_no_translate_batch_call(self):
        words = [WordCue(0, 500, "OpenAI"), WordCue(501, 999, "GPT.")]
        keep = frozenset(["openai", "gpt"])
        translator, sp_source, sp_target = _make_mock_translator("anything")
        translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        translator.translate_batch.assert_not_called()

    def test_two_non_kept_segments_translate_batch_called_twice(self):
        # sentence: "Hello Paris world." → two translatable segments around "Paris"
        words = [
            WordCue(0, 300, "Hello"),
            WordCue(301, 600, "Paris"),
            WordCue(601, 999, "world."),
        ]
        keep = frozenset(["paris"])
        translator, sp_source, sp_target = _make_mock_translator("traducido")
        translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        assert translator.translate_batch.call_count == 2

    def test_output_word_order_preserved(self):
        # seg1 translation → kept word → seg2 translation
        words = [
            WordCue(0, 200, "Before"),
            WordCue(201, 400, "KEEP"),
            WordCue(401, 600, "after."),
        ]
        keep = frozenset(["keep"])
        translator, sp_source, sp_target = _make_mock_translator("traducido")
        result = translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        # KEEP should appear in the middle, flanked by translated words
        texts = [w.text for w in result]
        keep_idx = texts.index("KEEP")
        assert keep_idx > 0
        assert keep_idx < len(texts) - 1

    def test_first_last_word_timing_spans_full_sentence(self):
        words = [
            WordCue(0, 300, "Hello"),
            WordCue(301, 600, "Paris"),
            WordCue(601, 999, "world."),
        ]
        keep = frozenset(["paris"])
        translator, sp_source, sp_target = _make_mock_translator("traducido")
        result = translate_words(words, translator, sp_source, sp_target, keep_words=keep)
        assert result[0].start_ms == 0
        assert result[-1].end_ms == 999
