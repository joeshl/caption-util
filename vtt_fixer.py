#!/usr/bin/env python3
"""
vtt_fixer.py — regroup word-level WebVTT cues into display-quality captions.

Designed for output from whisper.cpp --max-len 1, which emits one cue per
word with precise per-word timestamps.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class WordCue:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class Line:
    words: list[WordCue] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def start_ms(self) -> int:
        return self.words[0].start_ms

    @property
    def end_ms(self) -> int:
        return self.words[-1].end_ms


@dataclass
class OutputCue:
    lines: list[Line] = field(default_factory=list)

    @property
    def start_ms(self) -> int:
        return self.lines[0].start_ms

    @property
    def end_ms(self) -> int:
        return self.lines[-1].end_ms


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

_TS_RE = re.compile(r"(\d+):(\d{2}):(\d{2})\.(\d{3})")


def parse_ts(ts: str) -> int:
    """Parse a WebVTT timestamp string into integer milliseconds."""
    m = _TS_RE.search(ts)
    if not m:
        raise ValueError(f"Cannot parse timestamp: {ts!r}")
    h, mi, s, ms = (int(x) for x in m.groups())
    return (h * 3600 + mi * 60 + s) * 1000 + ms


def fmt_ts(ms: int) -> str:
    """Format integer milliseconds as HH:MM:SS.mmm."""
    total_s, millis = divmod(ms, 1000)
    total_m, secs = divmod(total_s, 60)
    hours, mins = divmod(total_m, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}.{millis:03d}"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_vtt(raw: str) -> list[WordCue]:
    """Parse raw VTT text into a list of WordCues (one per word)."""
    lines = raw.splitlines()
    cues: list[WordCue] = []

    i = 0
    # Skip WEBVTT header line(s) and leading blanks
    while i < len(lines) and not lines[i].startswith("WEBVTT"):
        i += 1
    i += 1  # skip the WEBVTT line itself

    while i < len(lines):
        line = lines[i]

        # Skip blank lines
        if not line.strip():
            i += 1
            continue

        # Skip numeric cue identifiers
        if line.strip().isdigit():
            i += 1
            continue

        # Timing line
        if "-->" in line:
            parts = line.split("-->")
            start_ms = parse_ts(parts[0])
            end_ms = parse_ts(parts[1])
            i += 1

            # Collect text lines until blank or end of file
            text_parts: list[str] = []
            while i < len(lines) and lines[i].strip():
                text_parts.append(lines[i].strip())
                i += 1

            text = " ".join(text_parts)
            if text:
                cues.append(WordCue(start_ms=start_ms, end_ms=end_ms, text=text))
            continue

        # Anything else: skip
        i += 1

    return cues


# ---------------------------------------------------------------------------
# Word replacements
# ---------------------------------------------------------------------------

def load_replacements(path: str, case_sensitive: bool = False) -> dict[str, str]:
    """Load a two-column CSV of (original, replacement) pairs.

    Keys are stored lower-cased unless case_sensitive is True.
    Lines with fewer than two columns or a blank key are silently skipped.
    """
    table: dict[str, str] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip():
                key = row[0].strip() if case_sensitive else row[0].strip().lower()
                table[key] = row[1].strip()
    return table


def apply_replacements(
    words: list[WordCue],
    table: dict[str, str],
    case_sensitive: bool = False,
) -> list[WordCue]:
    """Return a new list of WordCues with replacements applied.

    Matching is case-insensitive by default. Pass case_sensitive=True to
    match only the exact capitalisation in the dictionary.
    Trailing punctuation attached to a word (e.g. "sharepoint,") is preserved
    around the replacement ("SharePoint,").
    """
    if not table:
        return words
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in table) + r")\b",
        flags,
    )
    def _replace(m: re.Match) -> str:
        key = m.group(0) if case_sensitive else m.group(0).lower()
        return table[key]
    result: list[WordCue] = []
    for cue in words:
        result.append(WordCue(start_ms=cue.start_ms, end_ms=cue.end_ms, text=pattern.sub(_replace, cue.text)))
    return result


# ---------------------------------------------------------------------------
# Reflowing
# ---------------------------------------------------------------------------

_SENT_END_RE = re.compile(r'[.?!]["\']?\)?$')
_PAUSE_RE = re.compile(r'[,;]$')

_PAUSE_THRESHOLD = 0.70  # break at a pause only when line is this full


def is_sentence_end(word: str) -> bool:
    """Return True if *word* ends a sentence (ends with . ? ! optionally + quote/paren)."""
    return bool(_SENT_END_RE.search(word))


def is_pause(word: str) -> bool:
    """Return True if *word* ends with a comma or semicolon."""
    return bool(_PAUSE_RE.search(word))


def pack_line(words: list[WordCue], max_chars: int) -> tuple[list[WordCue], list[WordCue]]:
    """
    Greedily consume words from the front while the joined text fits max_chars.
    Returns (line_words, remaining_words).
    Always consumes at least one word.

    Hard breaks: sentence-ending punctuation (.?!) always ends the line.
    Soft breaks: comma/semicolon ends the line when the line is already at
    least _PAUSE_THRESHOLD full.
    """
    if not words:
        return [], []

    taken: list[WordCue] = [words[0]]
    if is_sentence_end(words[0].text):
        return taken, words[1:]
    for word in words[1:]:
        candidate = " ".join(w.text for w in taken) + " " + word.text
        if len(candidate) <= max_chars:
            taken.append(word)
            if is_sentence_end(word.text):
                break
            if is_pause(word.text) and len(candidate) >= max_chars * _PAUSE_THRESHOLD:
                break
        else:
            break

    remaining = words[len(taken):]
    return taken, remaining


def reflow(
    words: list[WordCue],
    max_chars: int = 40,
    max_lines: int = 2,
) -> list[OutputCue]:
    """
    Regroup word-level cues into display-quality OutputCues.

    Strategy: greedy line packing up to max_lines per cue.
    Line breaks are handled by pack_line() (hard breaks at .?!, soft breaks
    at ,; when the line is sufficiently full).
    Avoids single-word lines wherever possible by merging orphans back onto
    the previous line with a 15% flex on max_chars.
    """
    cues: list[OutputCue] = []
    remaining = list(words)

    while remaining:
        cue_lines: list[Line] = []

        while remaining and len(cue_lines) < max_lines:
            line_words, after = pack_line(remaining, max_chars)
            cue_lines.append(Line(words=line_words))
            remaining = after

        # Handle potential single-word orphan on the next iteration boundary:
        # if the next cue would start with exactly one word that can fit on
        # the last line of this cue (with 15% flex), merge it in.
        flex = int(max_chars * 1.15)
        if remaining and len(remaining) >= 1 and cue_lines:
            next_word = remaining[0]
            # Check if merging would create a single-word-only next line
            # by seeing whether the remainder after this word can pack >= 2 words
            # or the remainder is empty.
            after_next = remaining[1:]
            next_would_be_orphan = (
                not after_next  # last word overall
                or (len(after_next) >= 1 and len(pack_line(after_next, max_chars)[0]) == 0)
            )

            # If the next pack produces just 1 word, try to absorb it.
            next_pack, _ = pack_line(remaining, max_chars)
            if len(next_pack) == 1:
                last_line = cue_lines[-1]
                candidate = last_line.text + " " + next_word.text
                if len(candidate) <= flex:
                    # Merge orphan onto last line
                    last_line.words.append(next_word)
                    remaining = after_next

        if cue_lines:
            cues.append(OutputCue(lines=cue_lines))

    return cues


# ---------------------------------------------------------------------------
# Serializer
# ---------------------------------------------------------------------------

def serialize_transcript(words: list[WordCue]) -> str:
    """Serialize words as a plain-text transcript, one sentence per line."""
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word.text)
        if is_sentence_end(word.text):
            lines.append(" ".join(current))
            current = []
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines) + "\n"


def serialize_vtt(cues: list[OutputCue]) -> str:
    """Serialize OutputCues back to WebVTT format."""
    parts = ["WEBVTT", ""]

    for cue in cues:
        timing = f"{fmt_ts(cue.start_ms)} --> {fmt_ts(cue.end_ms)}"
        parts.append(timing)
        for line in cue.lines:
            parts.append(line.text)
        parts.append("")  # blank line separator

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regroup word-level WebVTT cues into display-quality captions."
    )
    parser.add_argument("input", help="Input VTT file path")
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: stdout)",
        default=None,
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=40,
        help="Maximum characters per line (default: 40)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=2,
        help="Maximum lines per cue (default: 2)",
    )
    parser.add_argument(
        "--dict",
        metavar="CSV",
        default=None,
        help="Two-column CSV of word replacements (original, replacement)",
    )
    parser.add_argument(
        "--dict-case-sensitive",
        action="store_true",
        default=False,
        help="Match dictionary entries case-sensitively (default: case-insensitive)",
    )
    parser.add_argument(
        "--transcript",
        action="store_true",
        default=False,
        help="Also write a plain-text transcript (.txt), one sentence per line",
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8-sig") as f:
        raw = f.read()

    words = parse_vtt(raw)
    if args.dict:
        words = apply_replacements(
            words,
            load_replacements(args.dict, case_sensitive=args.dict_case_sensitive),
            case_sensitive=args.dict_case_sensitive,
        )
    cues = reflow(words, max_chars=args.max_chars, max_lines=args.max_lines)
    output = serialize_vtt(cues)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        if args.transcript:
            txt_path = Path(args.output).with_suffix(".txt")
            txt_path.write_text(serialize_transcript(words), encoding="utf-8")
    else:
        sys.stdout.write(output)
        if args.transcript:
            txt_path = Path(args.input).with_suffix(".txt")
            txt_path.write_text(serialize_transcript(words), encoding="utf-8")


if __name__ == "__main__":
    main()
