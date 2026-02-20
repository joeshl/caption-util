# caption-util

Tools for generating display-quality WebVTT captions from video files.

## Tools

### `caption.py` — end-to-end pipeline

Takes a video file and produces a polished `.vtt` caption file in one command.

**Pipeline:**
1. **ffmpeg** — converts video to 16 kHz mono WAV
2. **whisper.cpp** — transcribes audio to word-level VTT (`--max-len 1 --split-on-word`)
3. **vtt_fixer** — regroups word-level cues into display-quality captions

**Requirements:**
- Python 3.7+
- [ffmpeg](https://ffmpeg.org/) in your `PATH`
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) binary and a model file

**Usage:**

```bash
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin -o captions.vtt
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin --whisper /usr/local/bin/whisper-cli
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | *(required)* | Path to whisper.cpp model file (`.bin`) |
| `--whisper` | `whisper-cli` | Path to whisper.cpp binary |
| `-o / --output` | `<input>.vtt` | Output VTT file path |
| `--max-chars` | `50` | Max characters per caption line |
| `--max-lines` | `2` | Max lines per caption cue |
| `--keep-tmp` | off | Keep intermediate WAV and raw VTT files |

### `vtt_fixer.py` — reflow only

If you already have a word-level VTT file from whisper.cpp, you can run the reflow step directly:

```bash
python3 vtt_fixer.py input.vtt
python3 vtt_fixer.py input.vtt -o fixed.vtt
python3 vtt_fixer.py input.vtt --max-chars 42 --max-lines 2
```

## Configuration

Copy `.captionrc.example` to `.captionrc` in your working directory to set default values:

```bash
cp .captionrc.example .captionrc
```

Then edit `.captionrc` with your paths. CLI flags always override config values. The `.captionrc` file is gitignored so it won't be committed.

## samples/

Drop test video files into `samples/` — the directory is gitignored so nothing in it will be committed.
