# caption-util

Tools for generating display-quality WebVTT captions from video files.

## Tools

### `caption.py` — end-to-end pipeline

Takes a video file and produces a polished `.vtt` caption file in one command.

**Pipeline:**
1. **ffmpeg** — converts video to 16 kHz mono WAV
2. **whisper.cpp** — transcribes audio to word-level VTT (`--max-len 1 --split-on-word`)
3. **vtt_fixer** — regroups word-level cues into display-quality captions
4. **translation** *(optional)* — translates captions to one or more target languages

**Requirements:**
- Python 3.7+
- [ffmpeg](https://ffmpeg.org/) in your `PATH`
- [whisper.cpp](https://github.com/ggerganov/whisper.cpp) binary and a model file

**Why whisper.cpp?**

The pipeline depends on per-word timestamps — one VTT cue per word — which is what `vtt_fixer` uses to regroup words into well-formatted caption cues. whisper.cpp produces these via `--max-len 1 --split-on-word`, and is the fastest option available, particularly on Apple Silicon where it uses Metal GPU acceleration.

The main alternative would be [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (a Python/ctranslate2 port), which also supports word-level timestamps and would remove the need for an external binary. The trade-off is speed: on Apple Silicon, faster-whisper runs on CPU only and is noticeably slower than whisper.cpp with Metal. On other hardware the gap is smaller.

## Setup (macOS)

### 1. Install dependencies

Install [Homebrew](https://brew.sh) if you don't have it, then install ffmpeg and whisper.cpp:

```bash
brew install ffmpeg whisper-cpp
```

> **Note:** `brew install whisper-cpp` installs the `whisper-cli` binary, which is what caption.py calls by default.

### 2. Download a Whisper model

Models live in a directory of your choice (e.g. `~/models`). Larger models are more accurate but slower. The `base.en` model is a good starting point:

```bash
mkdir -p ~/models
curl -L -o ~/models/ggml-base.en.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
```

Other available English models: `ggml-tiny.en.bin` (\~75 MB, fastest), `ggml-small.en.bin` (\~466 MB), `ggml-medium.en.bin` (\~1.5 GB), `ggml-large-v3-turbo.bin` (\~1.5 GB, fast and accurate), `ggml-large-v3.bin` (\~3 GB, most accurate). Swap the filename in the URL above.

### 3. Clone this repo

```bash
git clone https://github.com/joeshl/caption-util.git
cd caption-util
```

No additional Python packages are needed for basic captioning — Python 3 (included with macOS) is sufficient. A virtual environment is only required if you want [translation support](#translation-experimental).

See [Usage](#usage) for how to run `caption.py`, `watch.py`, and `vtt_fixer.py`.

## Setup (Windows)

### 1. Install dependencies

**Python 3.7+** — install from [python.org](https://www.python.org/downloads/) (check "Add python.exe to PATH" during setup) or via winget:

```powershell
winget install Python.Python.3.12
```

**ffmpeg:**

```powershell
winget install Gyan.FFmpeg
```

> **Note:** Open a new terminal after installing so the updated `PATH` takes effect.

**whisper.cpp:** there's no package manager install for Windows. Download a prebuilt binary from the [whisper.cpp Releases page](https://github.com/ggerganov/whisper.cpp/releases). Plain version tags (e.g. `v1.9.4`) are source-only — look for one of the CI "nightly" build tags instead, which attach actual Windows zips (e.g. `whisper-bin-x64.zip` for a plain CPU build; BLAS/CUDA variants are also available). Extract the zip and note the folder containing `whisper-cli.exe` — either add that folder to `PATH`, or pass the full path via `--whisper`.

### 2. Download a Whisper model

Models live in a directory of your choice (e.g. `~\models`). Larger models are more accurate but slower. The `base.en` model is a good starting point:

```powershell
mkdir ~\models
curl.exe -L -o $HOME\models\ggml-base.en.bin `
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
```

> **Note:** PowerShell aliases `curl` to `Invoke-WebRequest`, which doesn't accept `-L -o` the same way. Call `curl.exe` explicitly (Windows 10/11 ship a real curl binary), or use `Invoke-WebRequest -Uri ... -OutFile ...` instead.

Other available English models: `ggml-tiny.en.bin` (\~75 MB, fastest), `ggml-small.en.bin` (\~466 MB), `ggml-medium.en.bin` (\~1.5 GB), `ggml-large-v3-turbo.bin` (\~1.5 GB, fast and accurate), `ggml-large-v3.bin` (\~3 GB, most accurate). Swap the filename in the URL above.

### 3. Clone this repo

```powershell
git clone https://github.com/joeshl/caption-util.git
cd caption-util
```

No additional Python packages are needed for basic captioning. A virtual environment is only required if you want [translation support](#translation-experimental).

See [Usage](#usage) for how to run `caption.py`, `watch.py`, and `vtt_fixer.py`.

## Usage

### `caption.py` — end-to-end pipeline

**Usage:**

```bash
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin -o captions.vtt
python3 caption.py video.mp4 --model ~/models/ggml-base.en.bin --whisper /usr/local/bin/whisper-cli

# With translation
python3 caption.py video.mp4 --model ~/models/ggml-large.bin \
  --translate es fr \
  --translation-model ~/models/opus-mt-en-{lang}
# Writes: video.es.vtt  video.fr.vtt

# With language tags on output filenames (locale codes supported)
python3 caption.py video.mp4 --model ~/models/ggml-large.bin \
  --source-language en-US --lang-tag
# Writes: video_en-US.vtt

python3 caption.py video.mp4 --model ~/models/ggml-large.bin \
  --source-language en-US --lang-tag \
  --translate es-MX fr-FR \
  --translation-model ~/models/opus-mt-en-{lang}
# Writes: video_en-US.vtt  video_es-MX.vtt  video_fr-FR.vtt
```

On Windows (PowerShell):

```powershell
python caption.py video.mp4 --model ~\models\ggml-base.en.bin
python caption.py video.mp4 --model ~\models\ggml-base.en.bin -o captions.vtt
python caption.py video.mp4 --model ~\models\ggml-base.en.bin --whisper C:\whisper\whisper-cli.exe

# With translation
python caption.py video.mp4 --model ~\models\ggml-large.bin `
  --translate es fr `
  --translation-model ~\models\opus-mt-en-{lang}
# Writes: video.es.vtt  video.fr.vtt

# With language tags on output filenames (locale codes supported)
python caption.py video.mp4 --model ~\models\ggml-large.bin `
  --source-language en-US --lang-tag
# Writes: video_en-US.vtt

python caption.py video.mp4 --model ~\models\ggml-large.bin `
  --source-language en-US --lang-tag `
  --translate es-MX fr-FR `
  --translation-model ~\models\opus-mt-en-{lang}
# Writes: video_en-US.vtt  video_es-MX.vtt  video_fr-FR.vtt
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | *(required)* | Path to whisper.cpp model file (`.bin`) |
| `--whisper` | `whisper-cli` | Path to whisper.cpp binary |
| `--ffmpeg` | `ffmpeg` | Path to ffmpeg binary (discovered on PATH if just a name) |
| `-o / --output` | `<input>.vtt` | Output VTT file path |
| `--max-chars` | `50` | Max characters per caption line |
| `--max-lines` | `2` | Max lines per caption cue |
| `--dict` | — | Two-column CSV of word replacements |
| `--transcript` | off | Also write a plain-text transcript (`.txt`) |
| `--source-language` | `en` | Source language code; used as filename tag with `--lang-tag` |
| `--lang-tag` | off | Append language tag to auto-derived output filenames (e.g. `video_en-US.vtt`) |
| `--translate` | — | *(experimental)* Target language code(s), e.g. `es-MX fr-FR` |
| `--translation-model` | — | *(experimental)* Path pattern for OPUS-MT model dir (use `{lang}` as placeholder) |
| `--keep-tmp` | off | Keep intermediate WAV and raw VTT files |
| `--check` | off | Validate the environment (Python, ffmpeg, whisper, model, output dir) and exit |

**Checking your setup:**

```bash
python3 caption.py --check
python3 caption.py --check --model ~/models/ggml-base.en.bin -o ~/captions/out.vtt
```

On Windows (PowerShell):

```powershell
python caption.py --check
python caption.py --check --model ~\models\ggml-base.en.bin -o ~\captions\out.vtt
```

Runs no pipeline steps — just reports `OK`/`FAILED` for each dependency and
exits `0` if everything checks out, `1` otherwise. No `input` file is
required with `--check`.

### `watch.py` — watch folder

Monitors a directory for new video files and captions them automatically. Runs as a long-lived process, polling at a configurable interval.

```bash
python3 watch.py ~/inbox --model ~/models/ggml-base.en.bin
python3 watch.py ~/inbox --model ~/models/ggml-base.en.bin --output-dir ~/captions
python3 watch.py ~/inbox --model ~/models/ggml-base.en.bin --interval 30 --recursive
```

On Windows (PowerShell):

```powershell
python watch.py ~\inbox --model ~\models\ggml-base.en.bin
python watch.py ~\inbox --model ~\models\ggml-base.en.bin --output-dir ~\captions
python watch.py ~\inbox --model ~\models\ggml-base.en.bin --interval 30 --recursive
```

Press Ctrl-C to stop. The watcher finishes any file currently in progress before exiting.

**How it works:**
- Scans the watch directory every `--interval` seconds for new video files
- Skips files whose output VTT already exists (re-run with `--reprocess` to override)
- Waits until a file's size is stable for `--stability-wait` seconds before processing (handles files still being copied)
- On failure, logs the file path to `.watch_errors` in the watch directory and skips it on future scans

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `watch_dir` | *(required)* | Directory to monitor |
| `--output-dir` | same as video | Where to write VTT files |
| `--extensions` | `mp4,mov,mkv,avi,webm` | Comma-separated file extensions to watch |
| `--interval` | `10` | Seconds between directory scans |
| `--stability-wait` | `3` | Seconds a file's size must be stable before processing |
| `--recursive` | off | Also watch subdirectories |
| `--reprocess` | off | Reprocess files even if output VTT already exists or previously errored |
| `--model`, `--whisper`, `--max-chars`, etc. | *(same as caption.py)* | Passed through to caption.py |

All `caption.py` options are supported and pass-through directly. `watch_dir` and all watch settings can also be set in `.captionrc` — see [Configuration](#configuration).

### `vtt_fixer.py` — reflow only

If you already have a word-level VTT file from whisper.cpp, you can run the reflow step directly:

```bash
python3 vtt_fixer.py input.vtt
python3 vtt_fixer.py input.vtt -o fixed.vtt
python3 vtt_fixer.py input.vtt --max-chars 42 --max-lines 2

# With translation
python3 vtt_fixer.py input.vtt -o fixed.vtt \
  --translate es fr \
  --translation-model ~/models/opus-mt-en-{lang}
# Writes: fixed.es.vtt  fixed.fr.vtt
```

On Windows (PowerShell):

```powershell
python vtt_fixer.py input.vtt
python vtt_fixer.py input.vtt -o fixed.vtt
python vtt_fixer.py input.vtt --max-chars 42 --max-lines 2

# With translation
python vtt_fixer.py input.vtt -o fixed.vtt `
  --translate es fr `
  --translation-model ~\models\opus-mt-en-{lang}
# Writes: fixed.es.vtt  fixed.fr.vtt
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `-o / --output` | stdout | Output VTT file path |
| `--max-chars` | `40` | Max characters per caption line |
| `--max-lines` | `2` | Max lines per caption cue |
| `--dict` | — | Two-column CSV of word replacements |
| `--dict-case-sensitive` | off | Match dictionary entries case-sensitively |
| `--transcript` | off | Also write a plain-text transcript (`.txt`) |
| `--translate` | — | *(experimental)* Target language code(s), e.g. `es fr de` |
| `--translation-model` | — | *(experimental)* Path pattern for OPUS-MT model dir (use `{lang}` as placeholder) |
| `--source-language` | `en` | *(experimental)* Source language code |

## Translation *(experimental)*

> **This feature is experimental.** Translation quality may be poor and output should be reviewed carefully before use. The translation pipeline is under active development and not yet recommended for production use.

Translation uses [ctranslate2](https://github.com/OpenNMT/CTranslate2) with [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP) models. Captions are grouped into sentences, each sentence is translated as a unit, and the translated words are retimed to span the same millisecond range as the original.

A separate output file is written per target language. Without `--lang-tag`: `output.es.vtt`, `output.fr.vtt`, etc. With `--lang-tag` and locale codes: `output_es-MX.vtt`, `output_fr-FR.vtt`, etc.

### Setup (one-time)

**Create a virtual environment and install Python dependencies:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Also install these for the one-time model conversion step below:
.venv/bin/pip install transformers
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On Windows (PowerShell), use `python` and `.venv\Scripts\pip` instead:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# Also install these for the one-time model conversion step below:
.venv\Scripts\pip install transformers
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then activate the environment before running scripts:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

> **Note:** If PowerShell blocks the activation script with an execution-policy error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first (applies only to the current window).

**Download and convert a model** for each target language (two steps):

```bash
# 1. Convert model weights to ctranslate2 format
ct2-transformers-converter \
  --model Helsinki-NLP/opus-mt-en-es \
  --output_dir ~/models/opus-mt-en-es \
  --force

# 2. Download the sentencepiece tokenizer files (not copied by the converter)
curl -L -o ~/models/opus-mt-en-es/source.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/source.spm"
curl -L -o ~/models/opus-mt-en-es/target.spm \
  "https://huggingface.co/Helsinki-NLP/opus-mt-en-es/resolve/main/target.spm"
```

Repeat for each language, substituting the language code (e.g. `opus-mt-en-fr`, `opus-mt-en-de`).

Use `ct2-transformers-converter` (not `ct2-opus-mt-converter`) — the Helsinki-NLP
models on HuggingFace are in MarianMT/transformers format, not the original OPUS-MT format. Browse available language pairs at [Helsinki-NLP on HuggingFace](https://huggingface.co/Helsinki-NLP) — search `opus-mt-en-XX` for the language code you want.

The `{lang}` placeholder in `--translation-model` is substituted per language, so one pattern covers all targets as long as the model directories follow the `opus-mt-en-{lang}` naming convention.

## Configuration

Copy `.captionrc.example` to `.captionrc` in your working directory to set default values:

```bash
cp .captionrc.example .captionrc
```

Then edit `.captionrc` with your paths. CLI flags always override config values. The `.captionrc` file is gitignored so it won't be committed.

`watch.py` reads both the `[caption]` section (for caption defaults) and an optional `[watch]` section:

```ini
[watch]
watch_dir      = ~/inbox
output_dir     = ~/captions
extensions     = mp4,mov,mkv,avi,webm
interval       = 10
stability_wait = 3
recursive      = false
reprocess      = false
```

## samples/

Drop test video files into `samples/` — the directory is gitignored so nothing in it will be committed.
