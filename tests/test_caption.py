"""
test_caption.py — tests for caption.py

Only resolve_executable() is pure, testable logic; the rest of caption.py
orchestrates external binaries (ffmpeg, whisper.cpp) via subprocess and is
exercised manually, not here (see TESTING.md).
"""

import pytest

from caption import resolve_executable


class TestResolveExecutable:
    def test_existing_file_path_used_directly(self, tmp_path):
        exe = tmp_path / "ffmpeg"
        exe.write_text("")
        assert resolve_executable("ffmpeg", str(exe), "ffmpeg", "ffmpeg") == str(exe)

    def test_bare_name_resolved_via_path(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
        assert resolve_executable("ffmpeg", "ffmpeg", "ffmpeg", "ffmpeg") == "/usr/bin/ffmpeg"

    def test_not_found_raises_systemexit_with_actionable_message(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        with pytest.raises(SystemExit) as exc_info:
            resolve_executable("ffmpeg", "missing-binary", "ffmpeg", "ffmpeg")
        message = str(exc_info.value)
        assert "missing-binary" in message
        assert "--ffmpeg" in message
        assert "'ffmpeg'" in message
