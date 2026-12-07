"""Safe online video acquisition for Clipify AI Cloud Studio.

This module deliberately does not authenticate to platforms or bypass their
access controls. Cloud-hosted platforms may block datacenter IP addresses.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests

logger = logging.getLogger("clipify.online_video")
MAX_BYTES = 1024 * 1024 * 1024
MAX_SECONDS = 30 * 60
MIN_MEDIA_BYTES = 64 * 1024
USER_AGENT = "ClipifyAI/1.0 (public media URL fetcher)"
VIDEO_TYPES = ("video/", "application/octet-stream", "binary/octet-stream")
MEDIA_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}


class OnlineVideoError(Exception):
    """Base exception with a concise user-facing message."""


class PlatformBlocked(OnlineVideoError):
    pass


class PrivateOrRestricted(OnlineVideoError):
    pass


class TooLong(OnlineVideoError):
    pass


class TooLarge(OnlineVideoError):
    pass


class UnsupportedUrl(OnlineVideoError):
    pass


class NetworkError(OnlineVideoError):
    pass


class Unknown(OnlineVideoError):
    pass


def _host_in(host: str, domains: tuple[str, ...]) -> bool:
    host = (host or "").lower().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in domains)


def classify_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path.lower()
    if _host_in(host, ("drive.google.com", "docs.google.com")):
        return "google_drive"
    if _host_in(host, ("dropbox.com", "dropboxusercontent.com")):
        return "dropbox"
    if path.endswith(tuple(MEDIA_SUFFIXES)):
        return "direct_file"
    if _host_in(host, ("1drv.ms", "onedrive.live.com", "sharepoint.com")):
        return "onedrive"
    if _host_in(host, ("youtube.com", "youtu.be", "youtube-nocookie.com")):
        return "youtube"
    if _host_in(host, ("tiktok.com", "instagram.com", "x.com", "twitter.com", "facebook.com", "fb.watch")):
        return "social"
    if _host_in(host, ("twitch.tv", "kick.com")):
        return "twitch_kick"
    if host and parsed.scheme in ("http", "https"):
        return "other_platform"
    return "other_platform"


def clean_youtube_url(url: str) -> str:
    parsed = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
             if k not in {"list", "start_radio", "index"}]
    return urlunparse(parsed._replace(query=urlencode(query)))


def normalize_share_url(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if _host_in(host, ("drive.google.com", "docs.google.com")):
        match = re.search(r"/file/d/([A-Za-z0-9_-]+)", parsed.path)
        if not match:
            params = dict(parse_qsl(parsed.query))
            file_id = params.get("id")
        else:
            file_id = match.group(1)
        if not file_id:
            raise UnsupportedUrl("This Google Drive link is not a supported file-share link.")
        return "https://drive.google.com/uc?export=download&id=" + file_id
    if _host_in(host, ("dropbox.com",)):
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        query["dl"] = "1"
        return urlunparse(parsed._replace(query=urlencode(query)))
    return url


def _validate_public_url(url: str, resolver=None) -> str:
    resolver = resolver or socket.getaddrinfo
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UnsupportedUrl("Enter a valid public http:// or https:// URL.")
    host = parsed.hostname.lower().rstrip(".")
    if parsed.username or parsed.password:
        raise UnsupportedUrl("URLs containing embedded credentials are not supported.")
    if host == "localhost" or host.endswith((".local", ".internal")):
        raise UnsupportedUrl("Local and private network URLs are not supported.")
    try:
        addresses = {item[4][0] for item in resolver(host, None)}
    except OSError as exc:
        raise NetworkError("The video host could not be reached.") from exc
    if not addresses:
        raise UnsupportedUrl("The URL host did not resolve to a public address.")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError as exc:
            raise UnsupportedUrl("The URL resolved to an invalid address.") from exc
        if not ip.is_global:
            raise UnsupportedUrl("Private or local network URLs are not supported.")
    return host


def _safe_get(session, url: str, *, stream=True, timeout=(10, 25), max_redirects=5):
    current = url
    for _ in range(max_redirects + 1):
        _validate_public_url(current)
        response = session.get(current, stream=stream, allow_redirects=False,
                               timeout=timeout, headers={"User-Agent": USER_AGENT})
        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise NetworkError("The download server returned an invalid redirect.")
            from urllib.parse import urljoin
            current = urljoin(current, location)
            continue
        if response.status_code >= 400:
            status = response.status_code
            response.close()
            if status == 403:
                raise PlatformBlocked("This platform is blocking downloads from the hosted cloud server. Upload the video file instead, or use Clipify desktop from your own internet connection.")
            if status in (401, 404):
                raise PrivateOrRestricted("This share link is not public or the platform denied access. Check sharing permissions, or upload the video file instead.")
            if status == 429:
                raise NetworkError("The file host is temporarily rate-limiting downloads. Try again later.")
            raise NetworkError(f"The file host returned HTTP {status}.")
        return response
    raise NetworkError("The download link redirected too many times.")


def _is_video_response(response) -> bool:
    content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    return content_type.startswith("video/") or content_type in VIDEO_TYPES


def _download_response(response, destination: Path, max_bytes=MAX_BYTES) -> Path:
    content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    if not _is_video_response(response):
        raise UnsupportedUrl("This link did not return a video file. Use a direct video link or a public Drive/Dropbox share link.")
    length = response.headers.get("Content-Length")
    if length:
        try:
            if int(length) > max_bytes:
                raise TooLarge("Video exceeds the 1 GB cloud download limit.")
        except ValueError:
            pass
    total = 0
    try:
        with destination.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise TooLarge("Video exceeds the 1 GB cloud download limit.")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if total < MIN_MEDIA_BYTES:
        destination.unlink(missing_ok=True)
        raise PlatformBlocked("The platform did not provide a complete downloadable video file.")
    return destination


def _drive_confirm_download(url: str, work: Path, session):
    response = _safe_get(session, url)
    if _is_video_response(response):
        try:
            return _download_response(response, work / "online_drive_video.mp4")
        finally:
            response.close()
    content_type = (response.headers.get("Content-Type") or "").lower()
    body = response.text[:200000] if "text/html" in content_type else ""
    response.close()
    if not body:
        raise PrivateOrRestricted("This Google Drive file is not publicly downloadable. Change its sharing access or upload the video.")
    # Google Drive's public large-file warning contains a confirmation token.
    token = re.search(r'name=["\']confirm["\']\s+value=["\']([^"\']+)', body)
    action = re.search(r'<form[^>]+action=["\']([^"\']+)', body, re.I)
    if not token:
        if "request access" in body.lower() or "sign in" in body.lower():
            raise PrivateOrRestricted("This Google Drive file is not public. Set access to 'Anyone with the link' or upload it.")
        raise UnsupportedUrl("Google Drive did not return a public downloadable video file.")
    from urllib.parse import urljoin, parse_qsl
    target = urljoin(url, action.group(1)) if action else url
    query = dict(parse_qsl(urlparse(target).query, keep_blank_values=True))
    query["confirm"] = token.group(1)
    target = urlunparse(urlparse(target)._replace(query=urlencode(query)))
    response = _safe_get(session, target)
    try:
        return _download_response(response, work / "online_drive_video.mp4")
    finally:
        response.close()


def _download_direct(url: str, work: Path, session, *, drive=False):
    if drive:
        return _drive_confirm_download(url, work, session)
    response = _safe_get(session, url)
    try:
        suffix = Path(urlparse(url).path).suffix.lower()
        if suffix not in MEDIA_SUFFIXES and not _is_video_response(response):
            raise UnsupportedUrl("This URL does not serve a video file.")
        return _download_response(response, work / ("online_direct" + (suffix if suffix in MEDIA_SUFFIXES else ".mp4")))
    finally:
        response.close()


def _verify_media_file(video: Path) -> Path:
    import subprocess
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video)], capture_output=True, text=True, timeout=20)
    if probe.returncode or not probe.stdout.strip():
        video.unlink(missing_ok=True)
        raise UnsupportedUrl("The downloaded file is not a valid playable video.")
    try:
        duration = float(probe.stdout.strip())
    except ValueError as exc:
        video.unlink(missing_ok=True)
        raise UnsupportedUrl("The downloaded file has invalid video metadata.") from exc
    if duration > MAX_SECONDS:
        video.unlink(missing_ok=True)
        raise TooLong("Online videos must be 30 minutes or shorter.")
    return video


def map_ytdlp_error(message: str):
    text = (message or "").lower()
    if any(x in text for x in ("http error 403", "403 forbidden", "forbidden", "empty file",
                               "downloaded file is empty", "sign in", "login required",
                               "confirm you're not a bot", "bot check", "http error 429")):
        return PlatformBlocked("This platform is blocking downloads from the hosted cloud server. Upload the video file instead, or use Clipify's desktop app from your own internet connection.")
    if any(x in text for x in ("video unavailable", "this video is not available", "video is not available")):
        return PlatformBlocked("YouTube did not make this video available to Clipify's hosted server. The link may be unavailable, private, region-restricted, or blocked for cloud downloads. First check that it plays publicly in a private browser window. If it does, upload the video file here or use Clipify Desktop from your own internet connection.")
    if any(x in text for x in ("private video", "members-only", "not available in your country",
                               "this video is private", "age-restricted", "login")):
        return PrivateOrRestricted("This video is private or restricted. Make sure it is publicly accessible, or upload a video file you are allowed to use.")
    if any(x in text for x in ("longer than", "duration limit", "30 minutes")):
        return TooLong("Online videos must be 30 minutes or shorter.")
    if any(x in text for x in ("file is larger", "max-filesize", "maximum file size", "1 gb")):
        return TooLarge("Video exceeds the 1 GB cloud download limit.")
    if any(x in text for x in ("unsupported url", "not a valid url", "no suitable extractor")):
        return UnsupportedUrl("This video link is not supported. Try a direct video file, public Drive/Dropbox link, or upload the file.")
    if "90-second cloud time limit" in text or any(x in text for x in ("timed out", "connection reset", "name or service not known", "temporary failure", "network is unreachable")):
        return NetworkError("The video host could not be reached. Check the link and try again.")
    return Unknown("Could not download this video. It may be unsupported or the platform may restrict cloud downloads. Upload the video file instead.")


def download_online_video(url: str, work: Path, *, session=None, ytdlp_module=None):
    """Fetch public direct/cloud files with requests; use yt-dlp for supported platforms."""
    from urllib.parse import urlparse
    session = session or requests.Session()
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    kind = classify_url(url)
    logger.info("online_video host=%s type=%s attempt=0 outcome=start failure_class=none", host, kind)
    normalized = normalize_share_url(url)
    normalized_kind = classify_url(normalized)
    try:
        if normalized_kind == "direct_file":
            return _verify_media_file(_download_direct(normalized, Path(work), session)), {"title": Path(urlparse(normalized).path).name, "source_type": "direct_file"}
        if normalized_kind == "google_drive":
            drive_url = normalize_share_url(normalized)
            return _verify_media_file(_download_direct(drive_url, Path(work), session, drive=True)), {"title": "Google Drive video", "source_type": "google_drive"}
        if normalized_kind == "dropbox":
            direct = normalize_share_url(normalized)
            return _verify_media_file(_download_direct(direct, Path(work), session)), {"title": "Dropbox video", "source_type": "dropbox"}
        if normalized_kind in ("youtube", "social", "twitch_kick", "other_platform", "onedrive"):
            # First give direct media responses a chance; HTML pages fall through.
            try:
                direct = _verify_media_file(_download_direct(url, Path(work), session))
                logger.info("online_video host=%s type=%s attempt=1 outcome=success failure_class=none", host, kind)
                return direct, {"title": Path(urlparse(url).path).name or "Online video", "source_type": kind}
            except UnsupportedUrl:
                pass
        else:
            raise UnsupportedUrl("This URL type is not supported.")
    except OnlineVideoError as exc:
        logger.info("online_video host=%s type=%s attempt=1 outcome=failed failure_class=%s", host, kind, type(exc).__name__)
        raise
    if ytdlp_module is None:
        try:
            import yt_dlp as ytdlp_module
        except ImportError as exc:
            raise Unknown("Online video support is not installed. Please retry after the app rebuilds.") from exc
    target_url = clean_youtube_url(url) if kind == "youtube" else url
    format_choices = ("bestvideo*+bestaudio/best", "best", "bestvideo+bestaudio/best")
    deadline = time.monotonic() + 90
    failures = []
    for attempt, selector in enumerate(dict.fromkeys(format_choices), 1):
        if time.monotonic() >= deadline:
            break
        attempt_dir = Path(work) / f"online_attempt_{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        options = {
            "format": selector, "outtmpl": str(attempt_dir / "source.%(ext)s"),
            "noplaylist": True, "quiet": True, "no_warnings": True,
            "merge_output_format": "mp4", "restrictfilenames": True,
            "socket_timeout": 10, "retries": 0, "fragment_retries": 0,
            "max_filesize": MAX_BYTES, "continuedl": False, "overwrites": True,
        }
        def enforce_deadline(_status):
            if time.monotonic() >= deadline:
                raise ytdlp_module.utils.DownloadError("Online video download exceeded the 90-second cloud time limit.")
        options["progress_hooks"] = [enforce_deadline]
        try:
            with ytdlp_module.YoutubeDL(options) as ydl:
                info = ydl.extract_info(target_url, download=True)
            if not info:
                raise Unknown("The platform returned no video information.")
            if info.get("_type") == "playlist":
                raise UnsupportedUrl("Playlists are not supported. Paste a link to one video.")
            if info.get("duration") and info["duration"] > MAX_SECONDS:
                raise TooLong("Online videos must be 30 minutes or shorter.")
            files = [p for p in attempt_dir.rglob("*") if p.is_file()]
            valid = [p for p in files if p.stat().st_size >= MIN_MEDIA_BYTES and p.suffix.lower() in MEDIA_SUFFIXES]
            if not valid:
                raise PlatformBlocked("The platform returned an empty or incomplete video file.")
            video = max(valid, key=lambda p: p.stat().st_size)
            if video.stat().st_size > MAX_BYTES:
                raise TooLarge("Video exceeds the 1 GB cloud download limit.")
            import subprocess
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
                                   capture_output=True, text=True, timeout=15)
            if probe.returncode or not probe.stdout.strip():
                raise PlatformBlocked("The platform did not provide a complete downloadable video file.")
            final = Path(work) / ("online_source" + video.suffix.lower())
            final.write_bytes(video.read_bytes())
            logger.info("online_video host=%s type=%s attempt=%s outcome=success failure_class=none", host, kind, attempt)
            return final, info
        except OnlineVideoError as exc:
            failure = exc
        except Exception as exc:
            failure = map_ytdlp_error(str(exc))
        failures.append(failure)
        logger.info("online_video host=%s type=%s attempt=%s outcome=failed failure_class=%s", host, kind, attempt, type(failure).__name__)
        import shutil
        shutil.rmtree(attempt_dir, ignore_errors=True)
        if isinstance(failure, (TooLong, TooLarge, PrivateOrRestricted, UnsupportedUrl, PlatformBlocked)):
            raise failure
    if failures:
        raise failures[-1]
    raise NetworkError("The video download took too long. Try again or upload the video file.")
