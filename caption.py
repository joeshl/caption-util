#!/usr/bin/env python3
"""
caption.py — end-to-end captioning pipeline for video files.

Pipeline:
  1. ffmpeg:      MP4 (or any video) → 16 kHz mono WAV
  2. whisper.cpp: WAV → word-level VTT  (--max-len 1)
  3. vtt_fixer:   word-level VTT → display-quality VTT
"""

from __future__ import annotations

import argparse
import configparser
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import vtt_fixer

CONFIG_FILE = ".captionrc"

_LANG_TAG_RE = re.compile(r'_[a-z]{2,3}(-[A-Z]{2,3})?$')


def load_config() -> configparser.SectionProxy | dict:
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE)
    return cfg["caption"] if "caption" in cfg else {}


def resolve_executable(configured: str) -> str | None:
    """Resolve a configured executable name/path to an actual path, or None.

    Accepts either a path to an existing file or a bare command name to be
    looked up on PATH (handles .exe/PATHEXT on Windows via shutil.which).
    """
    expanded = Path(configured).expanduser()
    if expanded.is_file():
        return str(expanded)
    return shutil.which(configured)


def require_executable(label: str, configured: str, flag: str, key: str) -> str:
    """Like resolve_executable, but exits with an actionable error if not found."""
    resolved = resolve_executable(configured)
    if resolved is None:
        sys.exit(
            f"Error: {label} not found: '{configured}'. "
            f"Install it or set --{flag} / the '{key}' key in .captionrc."
        )
    return resolved


def _check_environment(args) -> bool:
    ok = True

    if sys.version_info >= (3, 7):
        print(f"[check] Python: OK ({sys.version.split()[0]})")
    else:
        print(f"[check] Python: FAILED (found {sys.version.split()[0]}, need 3.7+)")
        ok = False

    for label, configured, flag, key in [
        ("ffmpeg", args.ffmpeg, "ffmpeg", "ffmpeg"),
        ("whisper.cpp binary", args.whisper, "whisper", "whisper"),
    ]:
        resolved = resolve_executable(configured)
        if resolved and os.access(resolved, os.X_OK):
            print(f"[check] {label}: OK ({resolved})")
        else:
            print(
                f"[check] {label}: FAILED (not found or not executable: '{configured}'; "
                f"set --{flag} or '{key}' in .captionrc)"
            )
            ok = False

    if not args.model:
        print("[check] model file: FAILED (not configured; set --model or 'model' in .captionrc)")
        ok = False
    else:
        model_path = Path(args.model).expanduser()
        if model_path.is_file() and os.access(model_path, os.R_OK):
            print(f"[check] model file: OK ({model_path})")
        else:
            print(f"[check] model file: FAILED (not found or unreadable: {model_path})")
            ok = False

    if args.output:
        out_dir = Path(args.output).parent
    elif args.input:
        out_dir = Path(args.input).parent
    else:
        out_dir = Path.cwd()
    if out_dir.is_dir() and os.access(out_dir, os.W_OK):
        print(f"[check] output directory: OK ({out_dir.resolve()})")
    else:
        print(f"[check] output directory: FAILED (not writable: {out_dir})")
        ok = False

    return ok


def run(cmd: list[str], label: str) -> None:
    print(f"[{label}] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        sys.exit(f"[{label}] failed with exit code {result.returncode}")


def main() -> None:
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Convert a video file to display-quality WebVTT captions.",
        epilog=f"Defaults can be set in ./{CONFIG_FILE} under a [caption] section.",
    )
    parser.add_argument("input", nargs="?", help="Input video file (e.g. video.mp4)")
    parser.add_argument(
        "-o", "--output",
        help="Output VTT file path (default: <input>.vtt)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the environment (Python, ffmpeg, whisper, model, output "
             "directory) and exit without processing input",
    )
    parser.add_argument(
        "--whisper",
        default=cfg.get("whisper", "whisper-cli"),
        help="Path to whisper.cpp binary (default: whisper-cli)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=cfg.get("ffmpeg", "ffmpeg"),
        help="Path to ffmpeg binary (default: ffmpeg, discovered on PATH)",
    )
    parser.add_argument(
        "--model",
        default=cfg.get("model"),
        help="Path to whisper.cpp model file (.bin)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=cfg.getint("max_chars", 50) if hasattr(cfg, "getint") else int(cfg.get("max_chars", 50)),
        help="Max characters per caption line (default: 50)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=cfg.getint("max_lines", 2) if hasattr(cfg, "getint") else int(cfg.get("max_lines", 2)),
        help="Max lines per caption cue (default: 2)",
    )
    parser.add_argument(
        "--dict",
        metavar="CSV",
        default=cfg.get("dict"),
        help="Two-column CSV of word replacements (original, replacement)",
    )
    parser.add_argument(
        "--dict-case-sensitive",
        action="store_true",
        default=cfg.get("dict_case_sensitive", "").lower() in ("1", "true", "yes"),
        help="Match dictionary entries case-sensitively (default: case-insensitive)",
    )
    parser.add_argument(
        "--transcript",
        action="store_true",
        default=cfg.get("transcript", "").lower() in ("1", "true", "yes"),
        help="Also write a plain-text transcript (.txt), one sentence per line",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep intermediate WAV and raw VTT files after completion",
    )
    parser.add_argument(
        "--translate", metavar="LANG", nargs="+",
        default=cfg.get("translate", "").split() or None,
        help="Target language code(s) for translation (e.g. es fr). Requires --translation-model.")
    parser.add_argument(
        "--translation-model", metavar="PATTERN",
        default=cfg.get("translation_model"),
        help="Path pattern for ct2-converted OPUS-MT model dir (use {lang} as placeholder).")
    parser.add_argument(
        "--source-language", metavar="LANG",
        default=cfg.get("source_language", "en"),
        help="Source language code for translation (default: en).")
    parser.add_argument(
        "--lang-tag",
        action="store_true",
        default=cfg.get("lang_tag", "").lower() in ("1", "true", "yes"),
        help="Append language tag to auto-derived output filenames (e.g. video_en-US.vtt).",
    )
    parser.add_argument(
        "--keep-words",
        metavar="FILE",
        default=cfg.get("keep_words"),
        help="Newline-delimited list of words to keep untranslated (case-insensitive). "
             "Only active with --translate.",
    )
    args = parser.parse_args()

    if args.check:
        sys.exit(0 if _check_environment(args) else 1)

    if not args.input:
        parser.error("input is required (or use --check to validate the environment)")

    if not args.model:
        parser.error("--model is required (or set 'model' in .captionrc)")

    if args.translate and not args.translation_model:
        parser.error("--translation-model is required when --translate is set")

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: input file not found: {input_path}")

    args.model = str(Path(args.model).expanduser())
    if not Path(args.model).is_file():
        sys.exit(f"Error: model file not found: {args.model}")

    ffmpeg_path = require_executable("ffmpeg", args.ffmpeg, "ffmpeg", "ffmpeg")
    whisper_path = require_executable("whisper.cpp binary", args.whisper, "whisper", "whisper")

    stem = input_path.stem
    clean_stem = _LANG_TAG_RE.sub("", stem)  # strip any existing lang tag
    if args.output:
        output_path = Path(args.output)
    elif args.lang_tag:
        output_path = input_path.with_name(f"{clean_stem}_{args.source_language}.vtt")
    else:
        output_path = input_path.with_suffix(".vtt")
    work_dir = output_path.parent

    wav_path = work_dir / f"{stem}.wav"
    raw_vtt_base = work_dir / f"{stem}_raw"
    raw_vtt_path = raw_vtt_base.with_suffix(".vtt")

    try:
        # Step 1: convert video to 16 kHz mono WAV for whisper.cpp
        run([
            ffmpeg_path, "-y",
            "-i", str(input_path),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(wav_path),
        ], "ffmpeg")

        # Step 2: transcribe with whisper.cpp, one word per cue
        run([
            whisper_path,
            "--model", args.model,
            "--file", str(wav_path),
            "--output-vtt",
            "--max-len", "1",
            "--split-on-word",
            "--output-file", str(raw_vtt_base),
        ], "whisper")

        if not raw_vtt_path.exists():
            sys.exit(
                f"Error: whisper.cpp did not produce {raw_vtt_path}\n"
                "Check that --output-vtt and --output-file are supported by your build."
            )

        # Step 3: reflow word-level cues into display-quality captions
        print("[vtt_fixer] reflowing cues…", flush=True)
        raw = raw_vtt_path.read_text(encoding="utf-8-sig")
        words = vtt_fixer.parse_vtt(raw)
        if args.dict:
            words = vtt_fixer.apply_replacements(
                words,
                vtt_fixer.load_replacements(args.dict, case_sensitive=args.dict_case_sensitive),
                case_sensitive=args.dict_case_sensitive,
            )
        # Always write the base (English) reflowed VTT
        cues = vtt_fixer.reflow(words, max_chars=args.max_chars, max_lines=args.max_lines)
        output_path.write_text(vtt_fixer.serialize_vtt(cues), encoding="utf-8")
        print(f"[done] captions written to {output_path}")
        if args.transcript:
            txt_path = output_path.with_suffix(".txt")
            txt_path.write_text(vtt_fixer.serialize_transcript(words), encoding="utf-8")
            print(f"[done] transcript written to {txt_path}")

        if args.translate:
            print(
                "WARNING: Translation support is experimental and may produce poor results. "
                "Use with caution.",
                file=sys.stderr,
            )
            keep_words = vtt_fixer.load_keep_words(args.keep_words) if args.keep_words else None
            for lang in args.translate:
                model_lang = lang.split("-")[0]
                model_path = str(Path(args.translation_model.format(lang=model_lang)).expanduser())
                print(f"[translate] loading model for {lang} from {model_path}…", flush=True)
                translator, sp_source, sp_target = vtt_fixer.load_translation_model(model_path)
                print(f"[translate] translating to {lang}…", flush=True)
                translated = vtt_fixer.translate_words(
                    words, translator, sp_source, sp_target,
                    source_language=args.source_language, target_language=lang,
                    keep_words=keep_words)
                cues = vtt_fixer.reflow(translated, max_chars=args.max_chars, max_lines=args.max_lines)
                if args.lang_tag:
                    out_path = output_path.parent / f"{clean_stem}_{lang}.vtt"
                else:
                    out_path = vtt_fixer._lang_output_path(str(output_path), lang)
                out_path.write_text(vtt_fixer.serialize_vtt(cues), encoding="utf-8")
                print(f"[done] captions written to {out_path}")
                if args.transcript:
                    txt_path = out_path.with_suffix(".txt")
                    txt_path.write_text(vtt_fixer.serialize_transcript(translated), encoding="utf-8")
                    print(f"[done] transcript written to {txt_path}")

    finally:
        if not args.keep_tmp:
            wav_path.unlink(missing_ok=True)
            raw_vtt_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
