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

_PAUSE_THRESHOLD = 0.70     # break at a pause only when line is this full
_SENT_END_THRESHOLD = 0.50  # break at sentence end only when line is this full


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

    Hard breaks: sentence-ending punctuation (.?!) ends the line only when the
    candidate text is at least _SENT_END_THRESHOLD full (50%); short sentences
    keep packing.
    Soft breaks: comma/semicolon ends the line when the line is already at
    least _PAUSE_THRESHOLD full (70%).
    """
    if not words:
        return [], []

    taken: list[WordCue] = [words[0]]
    if is_sentence_end(words[0].text) and len(words[0].text) >= max_chars * _SENT_END_THRESHOLD:
        return taken, words[1:]
    for word in words[1:]:
        candidate = " ".join(w.text for w in taken) + " " + word.text
        if len(candidate) <= max_chars:
            taken.append(word)
            if is_sentence_end(word.text) and len(candidate) >= max_chars * _SENT_END_THRESHOLD:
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
    Line breaks are handled by pack_line() (hard breaks at .?! when >= 50%
    full, soft breaks at ,; when >= 70% full).
    Cues flush at sentence boundaries unless the cue is a single short line
    (< 50% full), in which case packing continues into the next sentence.
    Orphan avoidance: when the next pack would yield only 1 word, all words
    in the current cue plus the orphan are redistributed across two lines of
    roughly equal character length.
    """
    cues: list[OutputCue] = []
    remaining = list(words)

    while remaining:
        cue_lines: list[Line] = []

        while remaining and len(cue_lines) < max_lines:
            line_words, after = pack_line(remaining, max_chars)
            new_line = Line(words=line_words)
            cue_lines.append(new_line)
            remaining = after

            # Flush cue at sentence end unless it's a single short line.
            if line_words and is_sentence_end(line_words[-1].text):
                if not (len(cue_lines) == 1 and len(new_line.text) < max_chars * 0.50):
                    break

        # Orphan balancing: if the next pack produces only 1 non-sentence-ending
        # word, redistribute all words in this cue plus the orphan across two
        # balanced lines. Sentence-ending single packs are complete sentences,
        # not orphans, so they start their own cue.
        if remaining and cue_lines and max_lines >= 2:
            next_pack, _ = pack_line(remaining, max_chars)
            if len(next_pack) == 1 and not is_sentence_end(next_pack[0].text):
                all_words = [w for line in cue_lines for w in line.words] + [remaining[0]]
                after_next = remaining[1:]

                best_split = 1
                best_diff = float('inf')
                for i in range(1, len(all_words)):
                    line1_text = " ".join(w.text for w in all_words[:i])
                    line2_text = " ".join(w.text for w in all_words[i:])
                    diff = abs(len(line1_text) - len(line2_text))
                    if diff < best_diff:
                        best_diff = diff
                        best_split = i

                cue_lines = [
                    Line(words=all_words[:best_split]),
                    Line(words=all_words[best_split:]),
                ]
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
# Translation
# ---------------------------------------------------------------------------

def group_sentences(words: list[WordCue]) -> list[list[WordCue]]:
    """Split flat word list into sentence groups at is_sentence_end() boundaries.

    Trailing words after the last sentence-end form a final group.
    Returns [] for empty input.

    When a cue's text contains multiple space-separated tokens (e.g. the input
    is already-reflowed VTT rather than raw word-level VTT), each token is
    checked individually for sentence-end markers.  Sub-tokens are assigned
    proportionally-distributed timestamps within the parent cue's span so that
    subsequent retiming has a sensible basis.
    """
    groups: list[list[WordCue]] = []
    current: list[WordCue] = []
    for cue in words:
        sub_tokens = cue.text.split()
        if len(sub_tokens) <= 1:
            # Single-token cue — original behaviour
            current.append(cue)
            if is_sentence_end(cue.text):
                groups.append(current)
                current = []
        else:
            # Multi-token cue: distribute timestamps and check each token
            n = len(sub_tokens)
            span = cue.end_ms - cue.start_ms
            for j, tok in enumerate(sub_tokens):
                sub_start = cue.start_ms + int(span * j / n)
                sub_end = cue.start_ms + int(span * (j + 1) / n)
                current.append(WordCue(sub_start, sub_end, tok))
                if is_sentence_end(tok):
                    groups.append(current)
                    current = []
    if current:
        groups.append(current)
    return groups


def retime_words(word_texts: list[str], start_ms: int, end_ms: int) -> list[WordCue]:
    """Distribute translated token strings across [start_ms, end_ms] proportionally by char count.

    Last word is pinned to end_ms exactly. Falls back to equal distribution
    when total_chars == 0.
    """
    if not word_texts:
        return []
    span = end_ms - start_ms
    total_chars = sum(len(t) for t in word_texts)
    result: list[WordCue] = []
    if total_chars == 0:
        n = len(word_texts)
        step = span // n if n else 0
        for i, text in enumerate(word_texts):
            ws = start_ms + i * step
            we = start_ms + (i + 1) * step if i < n - 1 else end_ms
            result.append(WordCue(start_ms=ws, end_ms=we, text=text))
        return result
    cumulative = 0
    for i, text in enumerate(word_texts):
        ws = start_ms + round(cumulative / total_chars * span)
        cumulative += len(text)
        we = start_ms + round(cumulative / total_chars * span)
        if i == len(word_texts) - 1:
            we = end_ms
        result.append(WordCue(start_ms=ws, end_ms=we, text=text))
    return result


def _word_base(text: str) -> str:
    """Strip trailing punctuation and lowercase for keep-list lookups.

    E.g. ``"OpenAI."`` → ``"openai"``, ``"Paris,"`` → ``"paris"``.
    """
    return re.sub(r'[.?!,;:\'")\-]+$', '', text).lower()


def load_keep_words(path: str) -> frozenset:
    """Load a newline-delimited file of words to keep untranslated.

    Lines starting with ``#`` and blank lines are ignored.
    All terms are lowercased for case-insensitive matching.
    Returns a ``frozenset`` for O(1) membership testing.
    Multi-word entries are not supported; matching is word-by-word.
    """
    terms: set[str] = set()
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith('#'):
                terms.add(stripped.lower())
    return frozenset(terms)


def _split_sentence_on_keep(sentence: list, keep_words: frozenset) -> list:
    """Split a sentence into alternating translatable segments and kept WordCues.

    Returns a list of items where each item is either:
    - ``list[WordCue]`` — a run of words to be translated
    - ``WordCue`` — a single kept word to pass through unchanged

    Empty translatable runs are omitted. Caller distinguishes by
    ``isinstance(item, WordCue)``.
    """
    if not sentence:
        return []
    result = []
    current_run: list = []
    for word in sentence:
        if _word_base(word.text) in keep_words:
            if current_run:
                result.append(current_run)
                current_run = []
            result.append(word)
        else:
            current_run.append(word)
    if current_run:
        result.append(current_run)
    return result


def _translate_segment(segment: list, translator, sp_source, sp_target,
                        src_word_count: int) -> list:
    """Translate a segment of WordCues and retime the result.

    Parameters
    ----------
    segment:
        The ``WordCue`` list to translate.
    src_word_count:
        Total word count of the **containing sentence** (not just the segment),
        so the 4× fallback threshold stays consistent when keep-words split a
        sentence into multiple segments.

    Returns ``list[WordCue]`` retimed to ``segment[0].start_ms`` /
    ``segment[-1].end_ms``.  Falls back to the original segment words when the
    model returns empty output or a looping translation.
    """
    src_text = " ".join(w.text for w in segment)
    tokens = sp_source.Encode(src_text, out_type=str)
    max_out = max(len(tokens) * 2, 50)
    result = translator.translate_batch(
        [tokens],
        beam_size=5,
        max_decoding_length=max_out,
        repetition_penalty=2.0,
        no_repeat_ngram_size=4,
    )
    if not result or not result[0].hypotheses:
        return list(segment)
    tgt_text = sp_target.Decode(result[0].hypotheses[0])
    tgt_words = tgt_text.split()
    if not tgt_words:
        return list(segment)
    # Guard against repetition loops that survive the decoder constraints.
    if len(tgt_words) > src_word_count * 2:
        budget = round(src_word_count * 1.5)
        salvaged: list[str] = []
        for w in tgt_words[:budget]:
            salvaged.append(w)
            if is_sentence_end(w):
                break
        if salvaged and is_sentence_end(salvaged[-1]):
            tgt_words = salvaged
        else:
            return list(segment)
    return retime_words(tgt_words, segment[0].start_ms, segment[-1].end_ms)


def load_translation_model(model_path: str) -> tuple:
    """Load a ctranslate2 OPUS-MT model from the given directory.

    The directory must contain model.bin, source.spm, and target.spm.
    Returns (translator, sp_source, sp_target).
    """
    try:
        import ctranslate2
        import sentencepiece
    except ImportError as exc:
        raise ImportError(
            "Translation requires 'ctranslate2' and 'sentencepiece'. "
            "Install with: pip install ctranslate2 sentencepiece"
        ) from exc
    model_dir = Path(model_path)
    for required in ("model.bin", "source.spm", "target.spm"):
        if not (model_dir / required).exists():
            raise FileNotFoundError(f"Translation model file not found: {model_dir / required}")
    translator = ctranslate2.Translator(str(model_dir), device="cpu")
    sp_source = sentencepiece.SentencePieceProcessor()
    sp_source.Load(str(model_dir / "source.spm"))
    sp_target = sentencepiece.SentencePieceProcessor()
    sp_target.Load(str(model_dir / "target.spm"))
    return translator, sp_source, sp_target


def translate_words(words, translator, sp_source, sp_target,
                    source_language="en", target_language="es",
                    keep_words=None):
    """Translate word-level cues using a ctranslate2 OPUS-MT model.

    Groups words into sentences, translates each as a unit, then retimes
    the translated tokens to span the original sentence's millisecond range.
    source_language and target_language are accepted for API consistency but
    not forwarded to translate_batch — OPUS-MT models are pair-specific and
    require no prefix tokens.
    Falls back to original words for any sentence the model returns empty.

    Decoding constraints passed to translate_batch:
      - beam_size=5: wider beam search for higher quality translations
      - repetition_penalty=2.0: exponentially penalises repeated tokens
      - no_repeat_ngram_size=4: hard-blocks any 4-token n-gram from repeating
      - max_decoding_length: capped at max(len(tokens)*2, 50) to prevent loops
    An additional length sanity check falls back to source words if the decoded
    output exceeds 2× the source sentence word count.

    keep_words: optional frozenset of lowercase terms to pass through
    untranslated.  When provided, each sentence is split at kept-word
    boundaries via _split_sentence_on_keep(); kept words retain their original
    text and timing; surrounding runs are translated and retimed normally.
    """
    if not words:
        return []
    sentences = group_sentences(words)
    output: list[WordCue] = []
    for sentence in sentences:
        if not sentence:
            continue
        src_word_count = sum(len(w.text.split()) for w in sentence)
        if not keep_words:
            output.extend(_translate_segment(sentence, translator, sp_source, sp_target,
                                             src_word_count))
        else:
            for part in _split_sentence_on_keep(sentence, keep_words):
                if isinstance(part, WordCue):
                    output.append(part)
                else:
                    output.extend(_translate_segment(part, translator, sp_source,
                                                     sp_target, src_word_count))
    return output


def _lang_output_path(base: str, lang: str) -> Path:
    """Compute the per-language output path: output.vtt → output.es.vtt."""
    p = Path(base)
    return p.parent / f"{p.stem}.{lang}{p.suffix}"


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
    parser.add_argument(
        "--translate", metavar="LANG", nargs="+", default=None,
        help="Target language code(s) for translation (e.g. es fr). Requires --translation-model.")
    parser.add_argument(
        "--translation-model", metavar="PATTERN", default=None,
        help="Path pattern for ct2-converted OPUS-MT model dir. Use {lang} as placeholder, "
             "e.g. ~/models/opus-mt-en-{lang}. Required when --translate is set.")
    parser.add_argument(
        "--source-language", metavar="LANG", default="en",
        help="Source language code for translation (default: en).")
    parser.add_argument(
        "--keep-words", metavar="FILE", default=None,
        help="Newline-delimited list of words to keep untranslated (case-insensitive). "
             "Only active with --translate.",
    )
    args = parser.parse_args()

    if args.translate and not args.translation_model:
        parser.error("--translation-model is required when --translate is set")

    with open(args.input, encoding="utf-8-sig") as f:
        raw = f.read()

    words = parse_vtt(raw)
    if args.dict:
        words = apply_replacements(
            words,
            load_replacements(args.dict, case_sensitive=args.dict_case_sensitive),
            case_sensitive=args.dict_case_sensitive,
        )
    if args.translate:
        print(
            "WARNING: Translation support is experimental and may produce poor results. "
            "Use with caution.",
            file=sys.stderr,
        )
        # one output file per language; cannot use stdout with multiple outputs
        base = args.output if args.output else args.input
        keep_words = load_keep_words(args.keep_words) if args.keep_words else None
        # Also write the base (English) reflowed VTT when -o is given
        if args.output:
            en_cues = reflow(words, max_chars=args.max_chars, max_lines=args.max_lines)
            Path(args.output).write_text(serialize_vtt(en_cues), encoding="utf-8")
            if args.transcript:
                Path(args.output).with_suffix(".txt").write_text(
                    serialize_transcript(words), encoding="utf-8")
        for lang in args.translate:
            model_path = str(Path(args.translation_model.format(lang=lang)).expanduser())
            translator, sp_source, sp_target = load_translation_model(model_path)
            translated = translate_words(words, translator, sp_source, sp_target,
                                         source_language=args.source_language,
                                         target_language=lang,
                                         keep_words=keep_words)
            cues = reflow(translated, max_chars=args.max_chars, max_lines=args.max_lines)
            out_path = _lang_output_path(base, lang)
            out_path.write_text(serialize_vtt(cues), encoding="utf-8")
            if args.transcript:
                out_path.with_suffix(".txt").write_text(
                    serialize_transcript(translated), encoding="utf-8")
    else:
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
