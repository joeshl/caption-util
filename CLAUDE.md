# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Two Python utilities for producing display-quality WebVTT captions from video files. Requires Python 3.7+. No third-party dependencies for the core pipeline; translation requires `ctranslate2` and `sentencepiece`.

- `vtt_fixer.py` — regroups word-level WebVTT cues (produced by `whisper.cpp --max-len 1`) into display-quality captions
- `caption.py` — end-to-end pipeline: video → WAV (ffmpeg) → word-level VTT (whisper.cpp) → display VTT (vtt_fixer)

## Running

```bash
# Basic usage (output to stdout)
python3 vtt_fixer.py input.vtt

# Write to file
python3 vtt_fixer.py input.vtt -o fixed.vtt

# Tune line width and cue height
python3 vtt_fixer.py input.vtt --max-chars 40 --max-lines 2

# Apply word replacements (two-column CSV: original,replacement)
python3 vtt_fixer.py input.vtt --dict replacements.csv

# Also write a plain-text transcript (one sentence per line)
python3 vtt_fixer.py input.vtt -o fixed.vtt --transcript

# Translate to Spanish and French (writes fixed.es.vtt, fixed.fr.vtt)
python3 vtt_fixer.py input.vtt -o fixed.vtt \
  --translate es fr \
  --translation-model ~/models/opus-mt-en-{lang}

# End-to-end from video
python3 caption.py video.mp4 --model ~/models/ggml-large.bin

# End-to-end with translation
python3 caption.py video.mp4 --model ~/models/ggml-large.bin \
  --translate es fr \
  --translation-model ~/models/opus-mt-en-{lang}
```

Defaults for `caption.py` can be set in `.captionrc` (INI format, `[caption]` section):

```ini
[caption]
model      = ~/models/ggml-large.bin
whisper    = whisper-cli
max_chars  = 40
max_lines  = 2
dict                = replacements.csv
dict_case_sensitive = false
transcript          = false
# translate          = es fr
# translation_model  = ~/models/opus-mt-en-{lang}
# source_language    = en
# keep_words         = keep.txt
```

## Architecture

### vtt_fixer.py pipeline

```
raw VTT text
  → parse_vtt()            → list[WordCue]      (one entry per input cue/word)
  → apply_replacements()   → list[WordCue]      (optional word substitutions)
  → [for each --translate lang]:
       translate_words()   → list[WordCue]      (sentence-level translation + retime)
       reflow()            → list[OutputCue]    (grouped for display)
       serialize_vtt()     → output.{lang}.vtt
  → [no --translate]:
       reflow()            → list[OutputCue]    (grouped for display)
       serialize_vtt()     → VTT string
  → serialize_transcript() → plain-text string  (optional, one sentence per line)
```

**Data model** (dataclasses, times in integer milliseconds throughout):
- `WordCue(start_ms, end_ms, text)` — one word from the input file
- `Line(words)` — a horizontal row of words; `.text`, `.start_ms`, `.end_ms` are computed properties
- `OutputCue(lines)` — one displayed caption block; `.start_ms`/`.end_ms` delegate to first/last line

**Key design decisions in `pack_line()`:**
- Greedy packing — fills to `max_chars` (default 40), always consumes ≥ 1 word
- Hard break — stops after a word ending with `.?!` only when the candidate line is ≥ 50% full (`_SENT_END_THRESHOLD`); short sentences keep packing
- Soft break — stops after a word ending with `,` or `;` when the line is ≥ 70% full (`_PAUSE_THRESHOLD`)

**Key design decisions in `reflow()`:**
- Cues flush at sentence boundaries when the completed line is ≥ 50% of `max_chars`; a single short line (< 50%) defers the flush and continues packing into the next sentence
- Orphan balancing — if the next `pack_line()` call would yield only 1 non-sentence-ending word, all words in the current cue plus the orphan are redistributed across two lines of roughly equal character length

**Word replacements (`load_replacements` / `apply_replacements`):**
- CSV file with two columns: original term, replacement
- Matching is case-insensitive by default; pass `case_sensitive=True` to match exact capitalisation
- Keys are stored lower-cased in case-insensitive mode, as-is in case-sensitive mode
- Regex uses `\b` word boundaries; trailing punctuation on matched words is preserved

**Transcript output (`serialize_transcript`):**
- Iterates the `list[WordCue]` directly (before reflowing), so line breaks are independent of caption layout
- Emits one sentence per line, breaking after any word matched by `is_sentence_end()` (`.?!`)
- Output path is derived from the VTT output path (or input path when writing to stdout), with `.txt` extension

**Translation (`group_sentences` / `retime_words` / `load_translation_model` / `translate_words`):**
- Uses ctranslate2 + sentencepiece; no model bundled — see model setup notes below
- Model directory pattern: `--translation-model ~/models/opus-mt-en-{lang}`; `{lang}` is substituted per target language
- OPUS-MT models are pair-specific (e.g. `opus-mt-en-es` only does EN→ES); no prefix tokens are passed to `translate_batch`
- Sentence grouping: `group_sentences()` splits on `is_sentence_end()` boundaries; trailing fragment forms its own group
- Retiming: `retime_words()` distributes translated tokens proportionally by character count across the original sentence's ms range; last word pinned to `end_ms` exactly; falls back to equal distribution when all tokens are empty
- Fallback: if `translate_batch` returns an empty hypothesis list or decoding yields only whitespace, the original source words are used for that sentence
- Multi-language loop: `translate_words()` is called once per target language; the pre-translation `words` list is the shared input
- Output paths: `_lang_output_path("output.vtt", "es")` → `output.es.vtt`; lang code inserted before final extension

**Timestamp handling:** `parse_ts` / `fmt_ts` convert between `HH:MM:SS.mmm` strings and integer ms. Integer arithmetic avoids float drift. Input is opened with `encoding="utf-8-sig"` to strip Windows BOM; `str.splitlines()` handles CRLF.

## Translation model setup

Install deps (one-time):

```bash
pip install ctranslate2 sentencepiece transformers
pip install torch --index-url https://download.pytorch.org/whl/cpu  # for conversion only
```

For each target language, convert the model weights then download the sentencepiece files separately (`ct2-transformers-converter` does not copy them):

```bash
ct2-transformers-converter \
  --model Helsinki-NLP/opus-mt-en-es \
  --output_dir ~/models/opus-mt-en-es \
  --force
curl -L -o ~/models/opus-mt-en-es/source.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/source.spm"
curl -L -o ~/models/opus-mt-en-es/target.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/target.spm"
```

Use `ct2-transformers-converter` (not `ct2-opus-mt-converter`). Helsinki-NLP models on HuggingFace are in MarianMT/transformers format; `ct2-opus-mt-converter` expects the original OPUS-MT format and will fail with a `decoder.yml` error. Each model directory must contain exactly `model.bin`, `source.spm`, and `target.spm`.
