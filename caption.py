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
import subprocess
import sys
from pathlib import Path

import vtt_fixer

CONFIG_FILE = ".captionrc"


def load_config() -> configparser.SectionProxy | dict:
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE)
    return cfg["caption"] if "caption" in cfg else {}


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
    parser.add_argument("input", help="Input video file (e.g. video.mp4)")
    parser.add_argument(
        "-o", "--output",
        help="Output VTT file path (default: <input>.vtt)",
    )
    parser.add_argument(
        "--whisper",
        default=cfg.get("whisper", "whisper-cli"),
        help="Path to whisper.cpp binary (default: whisper-cli)",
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
    args = parser.parse_args()

    if not args.model:
        parser.error("--model is required (or set 'model' in .captionrc)")

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: input file not found: {input_path}")

    args.model = str(Path(args.model).expanduser())

    output_path = Path(args.output) if args.output else input_path.with_suffix(".vtt")
    work_dir = output_path.parent
    stem = input_path.stem

    wav_path = work_dir / f"{stem}.wav"
    raw_vtt_base = work_dir / f"{stem}_raw"
    raw_vtt_path = raw_vtt_base.with_suffix(".vtt")

    try:
        # Step 1: convert video to 16 kHz mono WAV for whisper.cpp
        run([
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            str(wav_path),
        ], "ffmpeg")

        # Step 2: transcribe with whisper.cpp, one word per cue
        run([
            args.whisper,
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
        cues = vtt_fixer.reflow(words, max_chars=args.max_chars, max_lines=args.max_lines)
        output_path.write_text(vtt_fixer.serialize_vtt(cues), encoding="utf-8")
        print(f"[done] captions written to {output_path}")

        if args.transcript:
            txt_path = output_path.with_suffix(".txt")
            txt_path.write_text(vtt_fixer.serialize_transcript(words), encoding="utf-8")
            print(f"[done] transcript written to {txt_path}")

    finally:
        if not args.keep_tmp:
            wav_path.unlink(missing_ok=True)
            raw_vtt_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
