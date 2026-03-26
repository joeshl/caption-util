#!/usr/bin/env python3
"""
translate_transcript.py — translate a plain-text transcript using OPUS-MT models.

NOTE: This tool is experimental. Translation quality may be poor and results
should be reviewed carefully before use.

Input:  plain-text .txt file (one sentence per line, as produced by vtt_fixer --transcript)
Output: translated .txt file per language, e.g. transcript.es.txt

Uses the same translation machinery as vtt_fixer.py.
Settings for translate, translation_model, source_language, and keep_words
are read from .captionrc ([caption] section) and can be overridden on the CLI.
"""

from __future__ import annotations

import argparse
import configparser
import sys
from pathlib import Path

import vtt_fixer

CONFIG_FILE = ".captionrc"


def load_config() -> configparser.SectionProxy | dict:
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE)
    return cfg["caption"] if "caption" in cfg else {}


def parse_transcript(text: str) -> list[vtt_fixer.WordCue]:
    """Convert plain-text transcript into WordCues with synthetic timestamps.

    Timestamps are not meaningful here — they are only needed because
    translate_words() operates on WordCue lists.  The serialization step
    discards them.
    """
    words: list[vtt_fixer.WordCue] = []
    t = 0
    for line in text.splitlines():
        for word in line.split():
            words.append(vtt_fixer.WordCue(start_ms=t, end_ms=t + 100, text=word))
            t += 100
    return words


def main() -> None:
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Translate a plain-text transcript to one or more languages.",
        epilog=f"Defaults can be set in ./{CONFIG_FILE} under a [caption] section.",
    )
    parser.add_argument("input", help="Input .txt transcript file")
    parser.add_argument(
        "-o", "--output",
        metavar="FILE",
        default=None,
        help="Base output path (default: <input>). Language code is inserted before "
             "the extension, e.g. -o out.txt → out.es.txt.",
    )
    parser.add_argument(
        "--translate", metavar="LANG", nargs="+",
        default=cfg.get("translate", "").split() or None,
        help="Target language code(s) (e.g. es fr). Requires --translation-model.",
    )
    parser.add_argument(
        "--translation-model", metavar="PATTERN",
        default=cfg.get("translation_model"),
        help="Path pattern for ct2-converted OPUS-MT model dir. "
             "Use {lang} as placeholder, e.g. ~/models/opus-mt-en-{lang}.",
    )
    parser.add_argument(
        "--source-language", metavar="LANG",
        default=cfg.get("source_language", "en"),
        help="Source language code (default: en).",
    )
    parser.add_argument(
        "--keep-words", metavar="FILE",
        default=cfg.get("keep_words"),
        help="Newline-delimited list of words to keep untranslated (case-insensitive).",
    )
    args = parser.parse_args()

    print(
        "WARNING: Translation support is experimental and may produce poor results. "
        "Use with caution.",
        file=sys.stderr,
    )

    if not args.translate:
        parser.error("--translate is required (or set 'translate' in .captionrc)")
    if not args.translation_model:
        parser.error("--translation-model is required (or set 'translation_model' in .captionrc)")

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: input file not found: {input_path}")

    text = input_path.read_text(encoding="utf-8-sig")
    words = parse_transcript(text)
    if not words:
        sys.exit("Error: transcript is empty")

    base = args.output if args.output else str(input_path)
    keep_words = vtt_fixer.load_keep_words(args.keep_words) if args.keep_words else None

    for lang in args.translate:
        model_path = str(Path(args.translation_model.format(lang=lang)).expanduser())
        print(f"[translate] loading model for {lang} from {model_path}…", flush=True)
        translator, sp_source, sp_target = vtt_fixer.load_translation_model(model_path)
        print(f"[translate] translating to {lang}…", flush=True)
        translated = vtt_fixer.translate_words(
            words, translator, sp_source, sp_target,
            source_language=args.source_language,
            target_language=lang,
            keep_words=keep_words,
        )
        out_path = vtt_fixer._lang_output_path(base, lang)
        out_path.write_text(vtt_fixer.serialize_transcript(translated), encoding="utf-8")
        print(f"[done] written to {out_path}")


if __name__ == "__main__":
    main()
