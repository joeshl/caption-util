# Caption Business Rules

This file defines the display and processing rules for caption output. Edit these rules to adjust captioning behavior; corresponding constants and logic in `vtt_fixer.py` should be updated to match.

---

## Line Layout

- **Max characters per line:** 40 (configurable via `--max-chars`)
- **Max lines per caption block (cue):** 2 (configurable via `--max-lines`)
- Lines are filled greedily — as many words as fit are added before breaking.
- A line always takes at least one word, even if that word alone exceeds the character limit.

---

## Line Break Rules

### Hard breaks (always break here)
A line ends immediately after any word that ends a sentence. Sentence-ending characters are:
- Period `.`
- Question mark `?`
- Exclamation point `!`
- Any of the above optionally followed by a closing quote (`"` or `'`) or closing parenthesis `)`

### Soft breaks (break only when line is sufficiently full)
A line ends at a natural pause if the line is already **70% full** (i.e., at least 28 characters for the default 40-char limit). Pause characters are:
- Comma `,`
- Semicolon `;`

If the line is less than 70% full, the comma or semicolon is kept and packing continues.

---

## Cue (Caption Block) Rules

- Cues are filled greedily up to the max-lines limit.
- There is **no early cue break at sentence boundaries** — a sentence end only breaks the current line, not the cue. The next sentence continues filling the same cue until it's full.

### Orphan absorption
If the next line to be packed would contain only **1 word** (an orphan), that word is merged onto the last line of the current cue instead of starting a new cue, provided the merged line fits within **115% of the max-chars limit** (i.e., 46 characters at the default 40-char setting). This prevents awkward single-word captions.

---

## Word Replacements

- Replacements are loaded from a two-column CSV: `original, replacement`.
- Matching is **case-insensitive by default**; use `--dict-case-sensitive` for exact matching.
- Matching uses whole-word boundaries — partial matches inside longer words are not replaced.
- Trailing punctuation attached to a matched word (e.g. `sharepoint,`) is preserved after replacement (e.g. `SharePoint,`).
- Lines with a blank key or fewer than two columns are silently ignored.

---

## Transcript Output

- One sentence per line, where a sentence ends at `.`, `?`, or `!`.
- Trailing fragments (text after the last sentence-ending word) appear as their own line.
- The transcript is derived from the word-level input, before any caption layout — so line wrapping has no effect on transcript sentence grouping.
- Output file path is the same as the VTT output (or input when writing to stdout), with a `.txt` extension.

---

## Translation

- Translation is sentence-level: words are grouped into sentences, each sentence is translated as a unit, then translated tokens are retimed across the original sentence's time range.
- Timing is distributed **proportionally by character count**. Falls back to equal distribution if all tokens are empty.
- The last token in a translated sentence is pinned to the exact end timestamp of the original sentence.
- If a translation returns empty output, the **original source words are used** for that sentence (no silent drop).
- **Loop guard:** if the translated output exceeds 4× the source sentence word count, the translation is considered a repetition loop. The program attempts to salvage output by truncating at the first sentence-ending token within a 3× word budget. If no clean sentence end is found, the original source words are used.
- Multiple target languages can be specified; each produces a separate output file (e.g. `output.es.vtt`, `output.fr.vtt`).
- Translation uses OPUS-MT models in ctranslate2 format (pair-specific, no prefix tokens needed).

---

## Timestamp Handling

- All timestamps are stored and computed as **integer milliseconds** throughout the pipeline to avoid floating-point drift.
- Input files are read as UTF-8 with BOM stripping (`utf-8-sig`) to handle Windows-generated files.
- Both Unix (`\n`) and Windows (`\r\n`) line endings are handled.
