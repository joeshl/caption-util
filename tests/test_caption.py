"""
test_caption.py — tests for caption.py

Only resolve_executable() / require_executable() / _check_environment() are
pure(ish), testable logic; the rest of caption.py orchestrates external
binaries (ffmpeg, whisper.cpp) via subprocess and is exercised manually, not
here (see TESTING.md).
"""

from argparse import Namespace

import pytest

from caption import _check_environment, require_executable, resolve_executable


class TestResolveExecutable:
    def test_existing_file_path_used_directly(self, tmp_path):
        exe = tmp_path / "ffmpeg"
        exe.write_text("")
        assert resolve_executable(str(exe)) == str(exe)

    def test_bare_name_resolved_via_path(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)
        assert resolve_executable("ffmpeg") == "/usr/bin/ffmpeg"

    def test_not_found_returns_none(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        assert resolve_executable("missing-binary") is None


class TestRequireExecutable:
    def test_found_returns_path(self, tmp_path):
        exe = tmp_path / "ffmpeg"
        exe.write_text("")
        assert require_executable("ffmpeg", str(exe), "ffmpeg", "ffmpeg") == str(exe)

    def test_not_found_raises_systemexit_with_actionable_message(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        with pytest.raises(SystemExit) as exc_info:
            require_executable("ffmpeg", "missing-binary", "ffmpeg", "ffmpeg")
        message = str(exc_info.value)
        assert "missing-binary" in message
        assert "--ffmpeg" in message
        assert "'ffmpeg'" in message


class TestCheckEnvironment:
    def _args(self, tmp_path, **overrides):
        model = tmp_path / "model.bin"
        model.write_text("")
        defaults = dict(
            ffmpeg="ffmpeg", whisper="whisper-cli",
            model=str(model), output=None, input=None,
        )
        defaults.update(overrides)
        return Namespace(**defaults)

    def test_all_pass(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr("os.access", lambda *a, **k: True)
        args = self._args(tmp_path, input=str(tmp_path / "video.mp4"))
        assert _check_environment(args) is True
        out = capsys.readouterr().out
        assert "FAILED" not in out

    def test_missing_model_fails_but_reports_other_checks(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr("os.access", lambda *a, **k: True)
        args = self._args(tmp_path, model=None, input=str(tmp_path / "video.mp4"))
        assert _check_environment(args) is False
        out = capsys.readouterr().out
        assert "model file: FAILED" in out
        assert "ffmpeg: OK" in out
        assert "output directory: OK" in out
