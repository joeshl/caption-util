# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A single-file Python utility (`vtt_fixer.py`) that regroups word-level WebVTT cues — produced by `whisper.cpp --max-len 1` — into display-quality captions. No third-party dependencies; requires Python 3.7+.

## Running

```bash
# Basic usage (output to stdout)
python3 vtt_fixer.py input.vtt

# Write to file
python3 vtt_fixer.py input.vtt -o fixed.vtt

# Tune line width and cue height
python3 vtt_fixer.py input.vtt --max-chars 42 --max-lines 2
```

## Architecture

Everything lives in `vtt_fixer.py`. The pipeline is linear:

```
raw VTT text
  → parse_vtt()     → list[WordCue]      (one entry per input cue/word)
  → reflow()        → list[OutputCue]    (grouped for display)
  → serialize_vtt() → VTT string
```

**Data model** (dataclasses, times in integer milliseconds throughout):
- `WordCue(start_ms, end_ms, text)` — one word from the input file
- `Line(words)` — a horizontal row of words; `.text`, `.start_ms`, `.end_ms` are computed properties
- `OutputCue(lines)` — one displayed caption block; `.start_ms`/`.end_ms` delegate to first/last line

**Key design decisions in `reflow()`:**
- Greedy line packing via `pack_line()` — fills to `max_chars`, always consumes ≥ 1 word
- Sentence-boundary flush — when a packed line ends with `.?!` (and has ≥ 2 words) the cue closes immediately rather than waiting for `max_lines`
- Orphan absorption — if the next `pack_line()` call would yield only 1 word, it is merged onto the last line of the current cue with a 15% flex allowance on `max_chars`

**Timestamp handling:** `parse_ts` / `fmt_ts` convert between `HH:MM:SS.mmm` strings and integer ms. Integer arithmetic avoids float drift. Input is opened with `encoding="utf-8-sig"` to strip Windows BOM; `str.splitlines()` handles CRLF.
