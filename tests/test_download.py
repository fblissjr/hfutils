"""Tests for shared download module."""

import io
from unittest.mock import patch

from hfutils.providers.download import download_file, get_file_metadata


class _FakeResponse:
    """Minimal fake HTTP response for testing."""

    def __init__(self, data: bytes, headers: dict | None = None, url: str = "", status: int = 200):
        self._data = io.BytesIO(data)
        self.headers = headers or {}
        self.url = url
        self.status = status

    def read(self, n=-1):
        return self._data.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class TestDownloadFile:
    def test_downloads_to_dest(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        data = b"x" * 1000

        with patch("urllib.request.urlopen", return_value=_FakeResponse(data)):
            result = download_file("https://example.com/file", dest, total_size=1000)

        assert result is True
        assert dest.exists()
        assert dest.read_bytes() == data

    def test_skips_already_complete(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"x" * 500)

        with patch("urllib.request.urlopen") as mock_open:
            result = download_file("https://example.com/file", dest, total_size=500)

        assert result is True
        mock_open.assert_not_called()

    def test_resumes_partial(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"A" * 300)
        remaining = b"B" * 200

        with patch("urllib.request.urlopen", return_value=_FakeResponse(remaining, status=206)) as mock_open:
            result = download_file("https://example.com/file", dest, total_size=500)

        assert result is True
        assert len(dest.read_bytes()) == 500
        # Verify Range header was set
        req = mock_open.call_args[0][0]
        assert req.get_header("Range") == "bytes=300-"

    def test_restarts_when_server_ignores_range(self, tmp_path):
        """A server/CDN that doesn't honor Range returns 200 with the full
        body instead of 206 with just the remainder -- appending that after
        the existing partial bytes would corrupt the file. Must restart
        from scratch instead."""
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"A" * 300)
        full_body = b"C" * 500

        with patch("urllib.request.urlopen", return_value=_FakeResponse(full_body, status=200)):
            result = download_file("https://example.com/file", dest, total_size=500)

        assert result is True
        assert dest.read_bytes() == full_body

    def test_resume_message_uses_format_size(self, tmp_path, capsys):
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"A" * 300)
        remaining = b"B" * 200

        with patch("urllib.request.urlopen", return_value=_FakeResponse(remaining, status=206)):
            download_file("https://example.com/file", dest, total_size=500, show_progress=False)

        out = capsys.readouterr().out
        assert "300 B" in out
        assert " MB" not in out

    def test_returns_false_on_error(self, tmp_path):
        dest = tmp_path / "model.safetensors"

        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("fail")):
            result = download_file("https://example.com/file", dest, total_size=100)

        assert result is False


class TestGetFileMetadata:
    def test_extracts_filename_from_content_disposition(self):
        headers = {
            "Content-Length": "1024",
            "Content-Disposition": 'attachment; filename="model_v2.safetensors"',
        }
        resp = _FakeResponse(b"", headers=headers, url="https://example.com/dl")

        with patch("urllib.request.urlopen", return_value=resp):
            size, filename = get_file_metadata("https://example.com/dl")

        assert size == 1024
        assert filename == "model_v2.safetensors"

    def test_extracts_filename_from_url(self):
        headers = {"Content-Length": "2048"}
        resp = _FakeResponse(b"", headers=headers, url="https://example.com/files/model.gguf")

        with patch("urllib.request.urlopen", return_value=resp):
            size, filename = get_file_metadata("https://example.com/files/model.gguf")

        assert size == 2048
        assert filename == "model.gguf"

    def test_returns_zeros_on_error(self):
        import urllib.error
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("fail")):
            size, filename = get_file_metadata("https://example.com/dl")

        assert size == 0
        assert filename == ""


_LOGIN_PAGE = b'<!doctype html>\n<html lang="en"><head><title>Sign in</title></head></html>'


class TestDownloadRejectsNonFileResponses:
    """CivitAI answers an unauthenticated request for a login-gated model
    with a redirect chain ending at an HTML login page (200 OK). urllib
    follows it, and the old loop wrote that page into the .safetensors
    destination and reported success."""

    def test_html_response_fails_without_creating_dest(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        resp = _FakeResponse(
            _LOGIN_PAGE,
            headers={"Content-Type": "text/html; charset=utf-8"},
            url="https://auth.civitai.com/login?returnUrl=x",
        )

        with patch("urllib.request.urlopen", return_value=resp):
            result = download_file("https://civitai.com/api/download/models/1", dest, total_size=10_000)

        assert result is False
        assert not dest.exists()

    def test_html_response_leaves_real_partial_untouched(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        partial = b"\x10\x00\x00\x00\x00\x00\x00\x00" + b"A" * 300
        dest.write_bytes(partial)
        resp = _FakeResponse(_LOGIN_PAGE, headers={"Content-Type": "text/html"}, status=200)

        with patch("urllib.request.urlopen", return_value=resp):
            result = download_file("https://example.com/file", dest, total_size=10_000)

        assert result is False
        assert dest.read_bytes() == partial

    def test_html_partial_from_earlier_failure_is_not_resumed(self, tmp_path):
        """A leftover login page must not be treated as a partial download:
        resuming would append real bytes after the HTML."""
        dest = tmp_path / "model.safetensors"
        dest.write_bytes(_LOGIN_PAGE)
        body = b"x" * 1000

        with patch("urllib.request.urlopen", return_value=_FakeResponse(body)) as mock_open:
            result = download_file("https://example.com/file", dest, total_size=1000)

        assert result is True
        assert mock_open.call_args[0][0].get_header("Range") is None
        assert dest.read_bytes() == body


class TestDownloadAuthNotForwarded:
    """urllib copies every request header except Content-Length/Type onto a
    redirect, so an API key sent to civitai.com would also reach the
    storage host it redirects to. The key must stay on the first hop."""

    def test_authorization_dropped_on_redirect_range_kept(self, tmp_path):
        import urllib.request

        dest = tmp_path / "model.safetensors"
        dest.write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00" + b"A" * 100)

        with patch("urllib.request.urlopen", return_value=_FakeResponse(b"B" * 92, status=206)) as mock_open:
            download_file(
                "https://civitai.com/api/download/models/1",
                dest,
                total_size=200,
                headers={"Authorization": "Bearer secret"},
            )

        req = mock_open.call_args[0][0]
        assert req.get_header("Authorization") == "Bearer secret"

        # Run the request through urllib's own redirect logic.
        redirected = urllib.request.HTTPRedirectHandler().redirect_request(
            req, None, 307, "Temporary Redirect", {}, "https://storage.example.com/obj?sig=abc"
        )
        assert redirected is not None
        assert redirected.get_header("Authorization") is None
        assert redirected.get_header("Range") == "bytes=108-"


class TestDownloadRefusesHttpsDowngrade:
    def test_redirect_to_plain_http_fails_without_writing(self, tmp_path):
        dest = tmp_path / "model.safetensors"
        resp = _FakeResponse(b"x" * 100, headers={"Content-Type": "application/octet-stream"},
                             url="http://storage.example.com/obj")

        with patch("urllib.request.urlopen", return_value=resp):
            result = download_file("https://civitai.com/api/download/models/1", dest, total_size=100)

        assert result is False
        assert not dest.exists()


class TestSha256File:
    def test_matches_hashlib(self, tmp_path):
        import hashlib
        from hfutils.providers.download import sha256_file

        p = tmp_path / "f.bin"
        data = bytes(range(256)) * 5000
        p.write_bytes(data)
        assert sha256_file(p, show_progress=False) == hashlib.sha256(data).hexdigest()
