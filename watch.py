#!/usr/bin/env python3
"""
watch.py — Watch a directory for new video files and caption them automatically.

Polls a directory at a configurable interval, runs caption.py on each new video
file found, and tracks which files have already been processed.
"""

import argparse
import configparser
import signal
import subprocess
import sys
import time
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────

CONFIG_FILE = ".captionrc"
DEFAULT_EXTENSIONS = "mp4,mov,mkv,avi,webm"
DEFAULT_INTERVAL = 10
DEFAULT_STABILITY_WAIT = 3
ERROR_LOG_NAME = ".watch_errors"


# ── Configuration ──────────────────────────────────────────────────────────────

def _load_config():
    cfg = configparser.ConfigParser()
    cfg.read(CONFIG_FILE)
    caption = cfg["caption"] if "caption" in cfg else {}
    watch = cfg["watch"] if "watch" in cfg else {}
    return caption, watch


# ── Logging ────────────────────────────────────────────────────────────────────

def _log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)


# ── File tracking ──────────────────────────────────────────────────────────────

def _output_path(video_path, output_dir):
    """Return the expected VTT output path for a given video file."""
    base = output_dir if output_dir else video_path.parent
    return base / video_path.with_suffix(".vtt").name


def _is_already_done(video_path, output_dir):
    return _output_path(video_path, output_dir).exists()


def _load_error_log(watch_dir):
    error_file = watch_dir / ERROR_LOG_NAME
    if not error_file.exists():
        return set()
    return set(error_file.read_text(encoding="utf-8").splitlines())


def _append_error_log(watch_dir, video_path):
    error_file = watch_dir / ERROR_LOG_NAME
    with error_file.open("a", encoding="utf-8") as f:
        f.write(str(video_path.resolve()) + "\n")


# ── File discovery ─────────────────────────────────────────────────────────────

def _find_videos(watch_dir, extensions, recursive):
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in watch_dir.glob(pattern)
        if p.is_file() and p.suffix.lstrip(".").lower() in extensions
    )


# ── Stability check ────────────────────────────────────────────────────────────

def _is_stable(path, wait):
    """Return True if the file exists, is non-empty, and its size is unchanged after `wait` seconds."""
    try:
        size_before = path.stat().st_size
        if size_before == 0:
            return False
        time.sleep(wait)
        return path.stat().st_size == size_before
    except OSError:
        return False


# ── Caption dispatch ───────────────────────────────────────────────────────────

def _build_cmd(video_path, args):
    caption_py = Path(args.caption_py).expanduser().resolve()
    cmd = [sys.executable, str(caption_py), str(video_path)]

    cmd += ["--model", args.model]

    if args.output_dir:
        out = Path(args.output_dir) / video_path.with_suffix(".vtt").name
        cmd += ["-o", str(out)]

    if args.whisper:
        cmd += ["--whisper", args.whisper]
    if args.ffmpeg:
        cmd += ["--ffmpeg", args.ffmpeg]

    cmd += ["--max-chars", str(args.max_chars)]
    cmd += ["--max-lines", str(args.max_lines)]

    if args.dict:
        cmd += ["--dict", args.dict]
    if args.dict_case_sensitive:
        cmd.append("--dict-case-sensitive")
    if args.transcript:
        cmd.append("--transcript")

    if args.translate:
        cmd += ["--translate"] + args.translate
        cmd += ["--translation-model", args.translation_model]
        if args.source_language:
            cmd += ["--source-language", args.source_language]

    if args.keep_words:
        cmd += ["--keep-words", args.keep_words]

    return cmd


def _run_caption(video_path, args):
    cmd = _build_cmd(video_path, args)
    result = subprocess.run(cmd)
    return result.returncode == 0


# ── Main watch loop ────────────────────────────────────────────────────────────

_shutdown = False


def _handle_sigint(signum, frame):
    global _shutdown
    _shutdown = True
    print()  # newline after ^C
    _log("Shutdown requested — finishing current file then exiting.")


def _watch(args):
    watch_dir = Path(args.watch_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    extensions = {e.strip().lower() for e in args.extensions.split(",")}

    if not watch_dir.is_dir():
        sys.exit(f"Error: watch directory does not exist: {watch_dir}")

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, _handle_sigint)

    ext_display = args.extensions
    _log(f"Watching {watch_dir}  (interval={args.interval}s  extensions={ext_display})")

    while not _shutdown:
        error_log = _load_error_log(watch_dir)
        videos = _find_videos(watch_dir, extensions, args.recursive)

        for video in videos:
            if _shutdown:
                break

            abs_str = str(video.resolve())

            if not args.reprocess and abs_str in error_log:
                continue

            if not args.reprocess and _is_already_done(video, output_dir):
                continue

            if not _is_stable(video, args.stability_wait):
                _log(f"Skipping (still writing): {video.name}")
                continue

            _log(f"Processing: {video.name}")
            success = _run_caption(video, args)

            if success:
                out = _output_path(video, output_dir)
                _log(f"Done: {video.name} \u2192 {out.name}")
            else:
                _log(f"Error: {video.name} \u2014 caption.py failed (added to {ERROR_LOG_NAME})")
                _append_error_log(watch_dir, video)

        if not _shutdown:
            time.sleep(args.interval)

    _log("Exited.")


# ── Argument parsing ───────────────────────────────────────────────────────────

def _parse_args():
    caption_cfg, watch_cfg = _load_config()

    parser = argparse.ArgumentParser(
        description=(
            "Watch a directory for new video files and caption them automatically. "
            "Runs caption.py on each new file found."
        ),
    )

    # Watch settings
    parser.add_argument(
        "watch_dir",
        nargs="?",
        default=watch_cfg.get("watch_dir"),
        help="Directory to monitor for new video files",
    )
    parser.add_argument(
        "--output-dir",
        default=watch_cfg.get("output_dir"),
        metavar="DIR",
        help="Where to write VTT files (default: same directory as each video)",
    )
    parser.add_argument(
        "--extensions",
        default=watch_cfg.get("extensions", DEFAULT_EXTENSIONS),
        metavar="LIST",
        help=f"Comma-separated video file extensions to watch (default: {DEFAULT_EXTENSIONS})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(watch_cfg.get("interval", DEFAULT_INTERVAL)),
        metavar="SECS",
        help=f"Seconds between directory scans (default: {DEFAULT_INTERVAL})",
    )
    parser.add_argument(
        "--stability-wait",
        type=float,
        dest="stability_wait",
        default=float(watch_cfg.get("stability_wait", DEFAULT_STABILITY_WAIT)),
        metavar="SECS",
        help=f"Seconds a file's size must be stable before processing (default: {DEFAULT_STABILITY_WAIT})",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=watch_cfg.get("recursive", "false").lower() == "true",
        help="Also watch subdirectories",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        default=watch_cfg.get("reprocess", "false").lower() == "true",
        help="Reprocess files even if output VTT already exists or previously errored",
    )
    parser.add_argument(
        "--caption-py",
        dest="caption_py",
        default=str(Path(__file__).parent / "caption.py"),
        metavar="PATH",
        help="Path to caption.py (default: sibling of watch.py)",
    )

    # caption.py pass-through settings
    _default_translate = caption_cfg.get("translate", "").split() or None

    parser.add_argument(
        "--model",
        default=caption_cfg.get("model"),
        metavar="PATH",
        help="Path to whisper.cpp model file (.bin)",
    )
    parser.add_argument(
        "--whisper",
        default=caption_cfg.get("whisper"),
        metavar="PATH",
        help="Path to whisper.cpp binary (default: whisper-cli)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=caption_cfg.get("ffmpeg"),
        metavar="PATH",
        help="Path to ffmpeg binary (default: ffmpeg, discovered on PATH)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        dest="max_chars",
        default=int(caption_cfg.get("max_chars", 50)),
        metavar="N",
        help="Max characters per caption line (default: 50)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        dest="max_lines",
        default=int(caption_cfg.get("max_lines", 2)),
        metavar="N",
        help="Max lines per caption cue (default: 2)",
    )
    parser.add_argument(
        "--dict",
        default=caption_cfg.get("dict"),
        metavar="CSV",
        help="Two-column CSV of word replacements",
    )
    parser.add_argument(
        "--dict-case-sensitive",
        action="store_true",
        dest="dict_case_sensitive",
        default=caption_cfg.get("dict_case_sensitive", "false").lower() == "true",
        help="Match dictionary entries case-sensitively",
    )
    parser.add_argument(
        "--transcript",
        action="store_true",
        default=caption_cfg.get("transcript", "false").lower() == "true",
        help="Also write a plain-text transcript (.txt) for each video",
    )
    parser.add_argument(
        "--translate",
        nargs="+",
        default=_default_translate,
        metavar="LANG",
        help="Target language code(s) for translation, e.g. es fr",
    )
    parser.add_argument(
        "--translation-model",
        dest="translation_model",
        default=caption_cfg.get("translation_model"),
        metavar="PATTERN",
        help="Path pattern for OPUS-MT model dir (use {lang} as placeholder)",
    )
    parser.add_argument(
        "--source-language",
        dest="source_language",
        default=caption_cfg.get("source_language", "en"),
        metavar="LANG",
        help="Source language code for translation (default: en)",
    )
    parser.add_argument(
        "--keep-words",
        dest="keep_words",
        default=caption_cfg.get("keep_words"),
        metavar="FILE",
        help="File of words to keep untranslated",
    )

    args = parser.parse_args()

    if not args.watch_dir:
        parser.error(
            "watch_dir is required (positional argument or watch_dir in [watch] section of .captionrc)"
        )
    if not args.model:
        parser.error(
            "--model is required (or set model in [caption] section of .captionrc)"
        )
    if args.translate and not args.translation_model:
        parser.error("--translation-model is required when --translate is set")

    return args


def main():
    args = _parse_args()
    _watch(args)


if __name__ == "__main__":
    main()
