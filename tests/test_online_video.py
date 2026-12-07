import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cloud"))
import online_video as ov


@pytest.mark.parametrize(("url", "expected"), [
    ("https://cdn.example.com/a.mp4", "direct_file"),
    ("https://drive.google.com/file/d/abc123/view", "google_drive"),
    ("https://www.dropbox.com/s/abc/video?dl=0", "dropbox"),
    ("https://1drv.ms/v/s!abc", "onedrive"),
    ("https://www.youtube.com/watch?v=abc123", "youtube"),
    ("https://youtu.be/abc123", "youtube"),
    ("https://www.tiktok.com/@creator/video/123", "social"),
    ("https://instagram.com/reel/123", "social"),
    ("https://x.com/user/status/123", "social"),
    ("https://facebook.com/watch?v=123", "social"),
    ("https://www.twitch.tv/videos/123", "twitch_kick"),
    ("https://kick.com/channel", "twitch_kick"),
    ("https://vimeo.com/123", "other_platform"),
    ("https://youtube.com.evil.com/watch?v=123", "other_platform"),
])
def test_classify_url(url, expected):
    assert ov.classify_url(url) == expected


def test_youtube_url_cleaning_keeps_video_and_timestamp():
    result = ov.clean_youtube_url(
        "https://www.youtube.com/watch?v=abc123&list=PL123&start_radio=1&index=4&t=90"
    )
    parsed = urlparse(result)
    assert parsed.query == "v=abc123&t=90"


def test_drive_share_link_normalization():
    assert ov.normalize_share_url("https://drive.google.com/file/d/FILE_ID/view?usp=sharing") == (
        "https://drive.google.com/uc?export=download&id=FILE_ID"
    )


def test_dropbox_share_link_normalization():
    assert ov.normalize_share_url("https://www.dropbox.com/s/abc/video.mp4?dl=0") == (
        "https://www.dropbox.com/s/abc/video.mp4?dl=1"
    )


def _resolver_for(host, _port):
    if host in ("127.0.0.1", "localhost", "::1"):
        ip = "127.0.0.1" if host != "::1" else "::1"
    else:
        ip = "93.184.216.34"
    return [(None, None, None, None, (ip, 0))]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/video.mp4",
    "http://localhost/video.mp4",
    "http://10.0.0.2/video.mp4",
    "http://192.168.1.10/video.mp4",
])
def test_ssrf_rejects_private_and_local_addresses(monkeypatch, url):
    monkeypatch.setattr(ov.socket, "getaddrinfo", _resolver_for)
    with pytest.raises(ov.UnsupportedUrl):
        ov._validate_public_url(url)


class FakeResponse:
    def __init__(self, status=200, headers=None, chunks=(), text=""):
        self.status_code = status
        self.headers = headers or {}
        self._chunks = chunks
        self.text = text
        self.closed = False

    def iter_content(self, chunk_size=1024):
        yield from self._chunks

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append((url, kwargs))
        return self.responses.pop(0)


def test_redirect_to_private_ip_is_rejected(monkeypatch):
    monkeypatch.setattr(ov.socket, "getaddrinfo", _resolver_for)
    session = FakeSession([FakeResponse(
        status=302, headers={"Location": "http://127.0.0.1/private.mp4"}
    )])
    with pytest.raises(ov.UnsupportedUrl):
        ov._safe_get(session, "https://public.example/video.mp4")
    assert len(session.urls) == 1


@pytest.mark.parametrize(("sample", "exception"), [
    ("HTTP Error 403: Forbidden", ov.PlatformBlocked),
    ("The downloaded file is empty", ov.PlatformBlocked),
    ("Video unavailable. This video is not available", ov.PlatformBlocked),
    ("Please sign in to confirm your age", ov.PlatformBlocked),
    ("Private video", ov.PrivateOrRestricted),
    ("Video is longer than 30 minutes", ov.TooLong),
    ("File is larger than max-filesize", ov.TooLarge),
    ("Unsupported URL", ov.UnsupportedUrl),
    ("The read operation timed out", ov.NetworkError),
    ("unclassified downloader failure", ov.Unknown),
])
def test_failure_mapping(sample, exception):
    assert isinstance(ov.map_ytdlp_error(sample), exception)


def test_streaming_size_limit_enforced(tmp_path):
    response = FakeResponse(
        headers={"Content-Type": "video/mp4"},
        chunks=[b"x" * 8, b"y" * 8],
    )
    with pytest.raises(ov.TooLarge):
        ov._download_response(response, tmp_path / "too_big.mp4", max_bytes=10)
    assert not (tmp_path / "too_big.mp4").exists()


def test_streaming_download_writes_video(tmp_path):
    payload = b"v" * (ov.MIN_MEDIA_BYTES + 10)
    response = FakeResponse(
        headers={"Content-Type": "video/mp4", "Content-Length": str(len(payload))},
        chunks=[payload[:1000], payload[1000:]],
    )
    target = ov._download_response(response, tmp_path / "video.mp4")
    assert target.exists()
    assert target.stat().st_size == len(payload)


def test_download_uses_mocked_requests_for_direct_video(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(ov.socket, "getaddrinfo", _resolver_for)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: type("Probe", (), {"returncode": 0, "stdout": "12.0", "stderr": ""})())
    payload = b"v" * (ov.MIN_MEDIA_BYTES + 5)
    response = FakeResponse(
        headers={"Content-Type": "video/mp4", "Content-Length": str(len(payload))},
        chunks=[payload],
    )
    session = FakeSession([response])
    result, info = ov.download_online_video(
        "https://cdn.example.com/clip.mp4", tmp_path, session=session
    )
    assert result.exists()
    assert result.stat().st_size == len(payload)
    assert info["source_type"] == "direct_file"
    assert session.urls[0][1]["allow_redirects"] is False
    assert response.closed


def test_youtube_uses_mocked_ytdlp_with_clean_single_video_url(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import subprocess

    monkeypatch.setattr(ov.socket, "getaddrinfo", _resolver_for)
    html = FakeResponse(headers={"Content-Type": "text/html"}, text="<html>video page</html>")
    session = FakeSession([html])
    captured = {}

    class FakeYoutubeDL:
        def __init__(self, options):
            captured["options"] = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=True):
            captured["url"] = url
            target = Path(captured["options"]["outtmpl"].replace("%(ext)s", "mp4"))
            target.write_bytes(b"v" * (ov.MIN_MEDIA_BYTES + 10))
            return {"title": "test", "duration": 10}

    fake_ytdlp = SimpleNamespace(
        YoutubeDL=FakeYoutubeDL,
        utils=SimpleNamespace(
            match_filter_func=lambda _expr: lambda _info, _incomplete: None,
            DownloadError=RuntimeError,
        ),
    )
    monkeypatch.setattr(
        subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="10.0", stderr=""),
    )
    result, info = ov.download_online_video(
        "https://www.youtube.com/watch?v=abc123&list=playlist&start_radio=1&index=2&t=42",
        tmp_path, session=session, ytdlp_module=fake_ytdlp,
    )
    assert result.exists()
    assert captured["url"] == "https://www.youtube.com/watch?v=abc123&t=42"
    assert captured["options"]["noplaylist"] is True
    assert "cookiefile" not in captured["options"]
    assert info["title"] == "test"
    assert html.closed
