"""
test_translate_transcript.py — tests for translate_transcript.py

Only parse_transcript() is new logic; everything else delegates to vtt_fixer
functions that are already covered by test_vtt_fixer.py.
"""

import pytest
from translate_transcript import parse_transcript
from vtt_fixer import WordCue, is_sentence_end


class TestParseTranscript:
    def test_single_word(self):
        words = parse_transcript("Hello.")
        assert len(words) == 1
        assert words[0].text == "Hello."

    def test_sentence_punctuation_preserved(self):
        words = parse_transcript("Hello world.")
        assert words[-1].text == "world."
        assert is_sentence_end(words[-1].text)

    def test_multiple_sentences(self):
        words = parse_transcript("Hello world.\nHow are you?")
        texts = [w.text for w in words]
        assert texts == ["Hello", "world.", "How", "are", "you?"]

    def test_blank_lines_ignored(self):
        words = parse_transcript("Hello.\n\nWorld.")
        assert len(words) == 2

    def test_sequential_timestamps(self):
        words = parse_transcript("one two three")
        assert words[0].start_ms < words[1].start_ms < words[2].start_ms

    def test_returns_word_cues(self):
        words = parse_transcript("test")
        assert all(isinstance(w, WordCue) for w in words)

    def test_empty_string(self):
        assert parse_transcript("") == []

    def test_whitespace_only(self):
        assert parse_transcript("   \n  \n") == []

    def test_multiple_spaces_between_words(self):
        words = parse_transcript("one   two")
        assert len(words) == 2
        assert [w.text for w in words] == ["one", "two"]
