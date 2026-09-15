# Testing

## Setup

Create a project-local virtual environment and install pytest:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pytest
# optional: coverage support
pip install pytest-cov
```

## Running the tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

Run just one class:
```bash
pytest tests/test_vtt_fixer.py::TestPackLine -v
```

Run with coverage:
```bash
pytest tests/ --cov=vtt_fixer --cov-report=term-missing
```

## Scope

`tests/test_vtt_fixer.py` covers all post-processing logic in `vtt_fixer.py`:
timestamp helpers, VTT parser, word replacements, `pack_line`, `reflow`,
`serialize_vtt`, `serialize_transcript`, and a round-trip integration test.

`tests/test_caption.py` covers `resolve_executable()`, the only pure logic in
`caption.py`. The rest of `caption.py` is not tested here because it
orchestrates external binaries (ffmpeg, whisper.cpp) that require heavy
mocking.
