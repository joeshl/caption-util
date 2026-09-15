# caption-util — Rebuild Specification

This document fully specifies the caption-util project so it can be rebuilt from scratch. It is organized as editable sections; adjust anything before submitting it back to Claude.

---

## Overview

Two Python scripts (Python 3.7+) that produce display-quality WebVTT caption files from video.

- **`vtt_fixer.py`** — post-processing library + CLI. Takes word-level VTT (one word per cue, as produced by `whisper.cpp --max-len 1`) and regroups words into readable caption cues. Also handles word replacements, transcript output, and optional translation.
- **`caption.py`** — end-to-end pipeline CLI. Drives ffmpeg + whisper.cpp, then calls into `vtt_fixer` for post-processing.

No third-party dependencies for the core pipeline. Translation requires `ctranslate2` and `sentencepiece`.

---

## Files to produce

```
vtt_fixer.py          # core library + CLI
caption.py            # pipeline CLI
tests/test_vtt_fixer.py  # pytest suite (mirrors function-level specs below)
pytest.ini            # testpaths=tests, pythonpath=.
```

---

## Data model (`vtt_fixer.py`)

All times are **integer milliseconds** throughout. No floats in timestamps.

### `WordCue`
Dataclass. Fields:
- `start_ms: int`
- `end_ms: int`
- `text: str`

### `Line`
Dataclass. Field:
- `words: list[WordCue]` (default empty list)

Computed properties (no stored state):
- `text -> str` — `" ".join(w.text for w in self.words)`
- `start_ms -> int` — `self.words[0].start_ms`
- `end_ms -> int` — `self.words[-1].end_ms`

### `OutputCue`
Dataclass. Field:
- `lines: list[Line]` (default empty list)

Computed properties:
- `start_ms -> int` — `self.lines[0].start_ms`
- `end_ms -> int` — `self.lines[-1].end_ms`

---

## Function specifications (`vtt_fixer.py`)

### Timestamp helpers

#### `parse_ts(ts: str) -> int`
Parses a WebVTT timestamp string (`HH:MM:SS.mmm`) into integer milliseconds.
- Uses regex `(\d+):(\d{2}):(\d{2})\.(\d{3})` with `.search()` so it tolerates surrounding text.
- Raises `ValueError` if no match.

#### `fmt_ts(ms: int) -> str`
Formats integer milliseconds as `HH:MM:SS.mmm` (zero-padded).

---

### Parser

#### `parse_vtt(raw: str) -> list[WordCue]`
Parses raw VTT text (already decoded; BOM stripped by caller via `encoding="utf-8-sig"`).

Behavior:
- Uses `str.splitlines()` — handles both LF and CRLF.
- Skips lines until the `WEBVTT` header line, then skips that line.
- In the body, skips blank lines and lines where `line.strip().isdigit()` (numeric cue IDs).
- A timing line contains `-->`. Splits on `-->`, parses both sides with `parse_ts`.
- After a timing line, collects non-blank lines as text parts, joins with `" "`.
- If the joined text is non-empty, appends `WordCue(start_ms, end_ms, text)`.
- If the input has no `WEBVTT` line, returns `[]`.

---

### Word replacements

#### `load_replacements(path: str, case_sensitive: bool = False) -> dict[str, str]`
Reads a two-column CSV (original, replacement).
- Opens with `encoding="utf-8-sig"` to strip Windows BOM.
- Skips rows with fewer than 2 columns or a blank (after strip) first column.
- In case-insensitive mode (default): stores keys lowercased.
- In case-sensitive mode: stores keys as-is.
- Values are stripped of whitespace.

#### `apply_replacements(words: list[WordCue], table: dict[str, str], case_sensitive: bool = False) -> list[WordCue]`
Returns a new list of `WordCue` with text substitutions applied.
- **If `table` is empty, returns the same list object unchanged** (no copy).
- Builds a single regex: `\b(key1|key2|...)\b` from all keys in `table`.
- Flags: `re.IGNORECASE` when `case_sensitive=False`, else no flags.
- Trailing punctuation on matched words is preserved (e.g. `"sharepoint,"` → `"SharePoint,"`).
- In case-insensitive mode, the lookup key is `m.group(0).lower()`; in sensitive mode, `m.group(0)`.
- Timestamps on each cue are preserved unchanged.

---

### Line-break helpers

#### Constants
- `_PAUSE_THRESHOLD = 0.70`
- `_SENT_END_RE = re.compile(r'[.?!]["\']?\)?$')`
- `_PAUSE_RE = re.compile(r'[,;]$')`

#### `is_sentence_end(word: str) -> bool`
Returns True if the word ends with `.`, `?`, or `!`, optionally followed by `"`, `'`, or `)`.

#### `is_pause(word: str) -> bool`
Returns True if the word ends with `,` or `;`.

---

### Reflowing

#### `pack_line(words: list[WordCue], max_chars: int) -> tuple[list[WordCue], list[WordCue]]`
Greedy line packing. Returns `(line_words, remaining_words)`.

Rules (applied in order):
1. Empty input → `([], [])`.
2. Always takes at least 1 word.
3. **Hard break on first word**: if `words[0]` is a sentence end, return `([words[0]], words[1:])` immediately.
4. For each subsequent word:
   - Form `candidate = " ".join(taken_texts) + " " + word.text`
   - If `len(candidate) <= max_chars`: append word to taken.
     - If word is a sentence end: **stop** (hard break).
     - Else if word is a pause and `len(candidate) >= max_chars * _PAUSE_THRESHOLD`: **stop** (soft break).
   - Else (candidate too long): **stop**, do not take word.
5. `remaining = words[len(taken):]`

#### `reflow(words: list[WordCue], max_chars: int = 40, max_lines: int = 2) -> list[OutputCue]`
Groups word-level cues into display `OutputCue` objects.

Algorithm:
```
remaining = list(words)
while remaining:
    cue_lines = []
    while remaining and len(cue_lines) < max_lines:
        line_words, remaining = pack_line(remaining, max_chars)
        cue_lines.append(Line(words=line_words))

    # Orphan absorption
    flex = int(max_chars * 1.15)
    if remaining and cue_lines:
        next_pack, _ = pack_line(remaining, max_chars)
        if len(next_pack) == 1:
            next_word = remaining[0]
            candidate = cue_lines[-1].text + " " + next_word.text
            if len(candidate) <= flex:
                cue_lines[-1].words.append(next_word)
                remaining = remaining[1:]

    if cue_lines:
        cues.append(OutputCue(lines=cue_lines))
```

Key behaviors:
- No early cue flush at sentence boundaries; line breaks from `pack_line` are sufficient.
- Orphan absorption fires whenever `pack_line` on the remaining words would yield exactly 1 word, and that word can fit on the last line of the current cue within the 15% flex allowance.
- Orphan absorption applies even when `max_lines=1`.

---

### Serializers

#### `serialize_vtt(cues: list[OutputCue]) -> str`
Produces a WebVTT string.
- Starts with `"WEBVTT"` then `""` (blank line), joined with `"\n"`.
- For each cue: timing line (`fmt_ts(start) --> fmt_ts(end)`), then each `line.text`, then `""` (blank).
- Empty input → `"WEBVTT\n"` (header only, no trailing blank).

#### `serialize_transcript(words: list[WordCue]) -> str`
Produces plain text, one sentence per line.
- Iterates words directly (before reflowing), so layout is independent of caption grouping.
- Accumulates words; flushes to a line after any `is_sentence_end()` word.
- Any trailing words (no sentence end) form a final line.
- Empty input → `"\n"` (a single newline).
- Always ends with `"\n"`.

---

### Translation

#### `group_sentences(words: list[WordCue]) -> list[list[WordCue]]`
Splits a flat word list into sentence groups at `is_sentence_end()` boundaries.
- Empty input → `[]`.
- Trailing words after the last sentence end form their own group.
- **Multi-token cues** (cue text contains spaces): each space-separated token is treated as a sub-word. Timestamps are distributed proportionally across the cue's span: `sub_start = cue.start_ms + int(span * j / n)`, `sub_end = cue.start_ms + int(span * (j+1) / n)`. Each sub-token is checked for `is_sentence_end` individually.

#### `retime_words(word_texts: list[str], start_ms: int, end_ms: int) -> list[WordCue]`
Distributes translated token strings across `[start_ms, end_ms]` proportionally by character count.
- Empty input → `[]`.
- `span = end_ms - start_ms`; `total_chars = sum(len(t) for t in word_texts)`.
- If `total_chars == 0`: equal distribution — `step = span // n`; last word pinned to `end_ms`.
- Otherwise: for word `i`, `ws = start_ms + round(cumulative / total_chars * span)`, `we = start_ms + round((cumulative + len(text)) / total_chars * span)`. Last word's `end_ms` is always pinned to `end_ms` exactly.

#### `load_translation_model(model_path: str) -> tuple`
Loads a ctranslate2 OPUS-MT model from a directory.
- Lazy-imports `ctranslate2` and `sentencepiece`; raises `ImportError` with install instructions if missing.
- Verifies `model.bin`, `source.spm`, `target.spm` exist; raises `FileNotFoundError` with the missing file's path if not.
- Returns `(translator, sp_source, sp_target)` where translator is `ctranslate2.Translator(str(model_dir), device="cpu")` and the two processors are `sentencepiece.SentencePieceProcessor` instances with `.Load()` called.

#### `translate_words(words, translator, sp_source, sp_target, source_language="en", target_language="es") -> list[WordCue]`
Translates word-level cues sentence by sentence.

Algorithm per sentence:
1. `src_text = " ".join(w.text for w in sentence)`
2. `tokens = sp_source.Encode(src_text, out_type=str)`
3. `max_out = max(len(tokens) * 3, 50)`
4. Call `translator.translate_batch([tokens], max_decoding_length=max_out, repetition_penalty=2.0, no_repeat_ngram_size=4)`
5. **Fallback to source** if: result empty, `result[0].hypotheses` empty, or decoded text splits to empty.
6. Decode: `tgt_text = sp_target.Decode(result[0].hypotheses[0])`; split on whitespace to get `tgt_words`.
7. **Length sanity check**: `src_word_count = sum(len(w.text.split()) for w in sentence)`. If `len(tgt_words) > src_word_count * 4`:
   - Attempt salvage: iterate `tgt_words[:src_word_count*3]`, collect until `is_sentence_end()`.
   - If salvaged list ends with a sentence end, use it.
   - Otherwise fall back to source words.
8. `retime_words(tgt_words, sentence[0].start_ms, sentence[-1].end_ms)` and extend output.

Note: `source_language` and `target_language` parameters are accepted for API compatibility but not forwarded to `translate_batch` (OPUS-MT models are pair-specific, no prefix tokens needed).

#### `_lang_output_path(base: str, lang: str) -> Path`
Inserts the language code before the final extension.
- `"output.vtt"` + `"es"` → `Path("output.es.vtt")`
- Preserves parent directories.

---

## CLI — `vtt_fixer.py`

```
usage: vtt_fixer.py [-h] [-o OUTPUT] [--max-chars N] [--max-lines N]
                    [--dict CSV] [--dict-case-sensitive] [--transcript]
                    [--translate LANG [LANG ...]] [--translation-model PATTERN]
                    [--source-language LANG]
                    input
```

Arguments:
| Argument | Default | Description |
|---|---|---|
| `input` | required | Input VTT file path |
| `-o / --output` | stdout | Output file path |
| `--max-chars` | 40 | Maximum characters per line |
| `--max-lines` | 2 | Maximum lines per cue |
| `--dict CSV` | None | Two-column CSV of word replacements |
| `--dict-case-sensitive` | False | Case-sensitive dictionary matching |
| `--transcript` | False | Also write `.txt` transcript |
| `--translate LANG...` | None | Target language code(s) |
| `--translation-model PATTERN` | None | Model path pattern with `{lang}` placeholder |
| `--source-language LANG` | `en` | Source language code |

Error: `--translation-model` is required when `--translate` is set.

**Output routing:**
- No `--translate`: write (or print) one VTT. With `-o`, also write `.txt` if `--transcript`. Without `-o`, write `.txt` next to input file if `--transcript`.
- With `--translate`: always write one VTT per language to `_lang_output_path(base, lang)`. If `-o` is given, also write the base (source language) reflowed VTT to that path. Transcript goes to the `.txt` sibling of each output.

Input file opened with `encoding="utf-8-sig"`.

---

## CLI — `caption.py`

```
usage: caption.py [-h] [-o OUTPUT] [--check] [--whisper PATH] [--ffmpeg PATH] [--model PATH]
                  [--max-chars N] [--max-lines N] [--dict CSV]
                  [--dict-case-sensitive] [--transcript] [--keep-tmp]
                  [--translate LANG ...] [--translation-model PATTERN]
                  [--source-language LANG]
                  [input]
```

`input` is optional only when `--check` is set.

**Pipeline:**
1. `<ffmpeg> -y -i <input> -ar 16000 -ac 1 -c:a pcm_s16le <stem>.wav` → 16 kHz mono WAV
2. `<whisper> --model <model> --file <wav> --output-vtt --max-len 1 --split-on-word --output-file <stem>_raw` → `<stem>_raw.vtt`
3. Parse + reflow via `vtt_fixer` → write output VTT(s) and optional transcript(s)

**Executable discovery:** `--ffmpeg` and `--whisper` each accept either a path to
an existing file or a bare command name to resolve via `shutil.which()` (PATH
lookup, `.exe`/`PATHEXT`-aware on Windows). Before the pipeline runs, both
executables and the model file (`Path.is_file()`) are validated; a missing
dependency raises a clear `sys.exit()` error naming the flag/config key to set,
instead of failing partway through the pipeline. `resolve_executable()` (no
`sys.exit`) is the pure resolver; `require_executable()` wraps it with the
fail-fast error for pipeline use.

**`--check`:** validates the environment and exits without running the
pipeline (`input` is not required). Reports one `OK`/`FAILED` line per item
and exits `0` only if all pass:
1. Python — `sys.version_info >= (3, 7)`
2. `ffmpeg` — resolvable via `resolve_executable()` and executable (`os.access(X_OK)`)
3. whisper.cpp binary — same check as ffmpeg
4. Model file — configured, `is_file()`, and readable (`os.access(R_OK)`)
5. Output directory — writable (`os.access(W_OK)`); directory is
   `Path(--output).parent` if given, else the input file's parent, else `cwd()`

Intermediate files (`<stem>.wav`, `<stem>_raw.vtt`) are deleted after completion unless `--keep-tmp` is set. Deletion uses `unlink(missing_ok=True)` in a `finally` block.

**Config file:** `.captionrc` (INI format, `[caption]` section) in the working directory. All CLI arguments have config-file equivalents. Config values are used as defaults; CLI flags override them.

| Config key | CLI flag | Default |
|---|---|---|
| `model` | `--model` | (required) |
| `whisper` | `--whisper` | `whisper-cli` |
| `ffmpeg` | `--ffmpeg` | `ffmpeg` |
| `max_chars` | `--max-chars` | 50 |
| `max_lines` | `--max-lines` | 2 |
| `dict` | `--dict` | None |
| `dict_case_sensitive` | `--dict-case-sensitive` | false |
| `transcript` | `--transcript` | false |
| `translate` | `--translate` | None |
| `translation_model` | `--translation-model` | None |
| `source_language` | `--source-language` | `en` |

Boolean config values are truthy when the string (lowercased) is `"1"`, `"true"`, or `"yes"`. `translate` config value is split on whitespace; empty string resolves to `None`.

Output path defaults to `<input>.vtt` (same directory as input, stem + `.vtt`). Intermediate files go into the output file's parent directory.

Each pipeline step prints `[label] command` before running and calls `sys.exit()` on non-zero return codes.

---

## `pytest.ini`

```ini
[pytest]
testpaths = tests
pythonpath = .
```

---

## Test suite (`tests/test_vtt_fixer.py`)

The test file tests all public functions in `vtt_fixer.py`. Key behaviors that must be covered:

- `parse_ts` / `fmt_ts`: zero, seconds, minutes, hours, milliseconds, combined, roundtrip, invalid input raises `ValueError`
- `parse_vtt`: two words, numeric cue IDs skipped, CRLF, BOM-stripped input (BOM is handled upstream), empty file, empty string
- `is_sentence_end` / `is_pause`: parametrized with expected True/False cases including edge cases (empty string, `Mr.`, quote+period)
- `pack_line`: empty, greedy packing, hard breaks (`.?!`), oversized single word always taken, soft break fires at/above threshold, soft break does not fire below threshold, semicolon soft break, single word, all words fit
- `reflow`: empty, basic grouping, `max_lines=1`, orphan absorption fires within flex, orphan absorption rejected beyond flex, timing correctness for single and multi-cue output, many words multiple cues
- `apply_replacements`: basic, trailing comma/period preserved, case-insensitive variants, case-sensitive no match and exact match, empty table returns same object, word boundary prevents partial match, timestamps preserved
- `load_replacements`: case-insensitive lowercases keys, case-sensitive preserves keys, blank key skipped, short rows skipped, BOM-prefixed file, empty file, values preserved exactly
- `serialize_vtt`: empty → `"WEBVTT\n"`, header present, timing format, multi-line cue, blank-line separator between cues
- `serialize_transcript`: single sentence, multiple sentences (one per line), trailing fragment, empty → `"\n"`, ends with `"\n"`
- `group_sentences`: empty, single sentence, two sentences, trailing fragment, fragment only, multi-word cue splits at sentence boundary, proportional timestamps for multi-token cue
- `retime_words`: empty, single word, last word pinned to `end_ms`, equal-length words, unequal proportional, total_chars=0 equal fallback, start=end
- `translate_words`: empty input, normal translation (correct texts and decoding constraint kwargs), length sanity fallback (>4× source words), max_decoding_length calculation, empty hypothesis fallback, whitespace-only decoded fallback, multi-sentence calls translate_batch N times, timestamp spans preserved
- `load_translation_model`: missing each required file raises `FileNotFoundError` mentioning filename, missing imports raise `ImportError` with pip install message, happy path returns 3-tuple
- `_lang_output_path`: basic, different lang, no extension, subdirectory preserved

Use `unittest.mock.MagicMock` and `patch.dict("sys.modules", ...)` for translation model tests. No external files required except `load_replacements` tests (use `tmp_path` fixture).

Helper: `make_words(texts, start_ms=0, step_ms=500)` → list of `WordCue` with sequential non-overlapping timestamps.

---

## External dependencies

**Core (no install needed):** `argparse`, `csv`, `re`, `sys`, `dataclasses`, `pathlib`, `configparser`, `subprocess`

**Translation (optional):**
```bash
pip install ctranslate2 sentencepiece
```

**Translation model conversion (one-time setup):**
```bash
pip install transformers torch --index-url https://download.pytorch.org/whl/cpu
ct2-transformers-converter \
  --model Helsinki-NLP/opus-mt-en-es \
  --output_dir ~/models/opus-mt-en-es \
  --force
curl -L -o ~/models/opus-mt-en-es/source.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/source.spm"
curl -L -o ~/models/opus-mt-en-es/target.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/target.spm"
```

Each model directory must contain exactly: `model.bin`, `source.spm`, `target.spm`.

**System tools required at runtime:** `ffmpeg`, `whisper-cli` (or custom path via `--whisper`)
