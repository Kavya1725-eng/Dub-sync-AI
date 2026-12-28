"""
DubSync AI - Production-Grade URL Video Ingestion Subsystem
Module: services/url_video_service.py

Provides secure, provider-adapter based video ingestion from online URLs:
- YouTube (Standard, Shorts, youtu.be)
- Instagram (Reels, Posts, TV)
- Facebook (Watch, Reels, Videos)
- Direct video URLs (.mp4, .webm, .mov, .mkv, streaming video endpoints)

Security & Integrity Guarantees:
1. Strict Anti-SSRF Validation: Blocks loopback, private RFC1918, link-local, cloud metadata, and non-routable IPs.
2. Scheme Enforcement: http/https only (no file://, gopher://, ftp://).
3. Resource Limits: Size limit (MAX_URL_VIDEO_SIZE_MB), Duration limit (MAX_URL_VIDEO_DURATION_SECONDS), Timeout.
4. Physical Video Stream Verification: Validates container, streams, resolution, and playable frames via FFprobe/OpenCV.
5. Deterministic Error Handling & Cleanup: Deletes partial/temporary files on any failure.
"""

import errno
import os
import re
import socket
import ipaddress
import urllib.parse
import uuid
import time
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Callable

import cv2
import requests

from utils.logger import logger
from config import BaseConfig
from services.upload_service import format_size_limit, verify_video_stream_decodable


# ==============================================================================
# Exceptions
# ==============================================================================

class URLVideoServiceError(Exception):
    """Base exception for all URL video ingestion errors."""
    pass


class SSRFSecurityError(URLVideoServiceError):
    """Raised when a URL attempts to access private, local, or restricted network resources."""
    pass


class UnsupportedURLError(URLVideoServiceError):
    """Raised when the URL is malformed or from an unsupported provider."""
    pass


class VideoDownloadError(URLVideoServiceError):
    """Raised when a video fails to download, is restricted, private, or unavailable."""
    pass


class VideoSizeLimitExceededError(URLVideoServiceError):
    """Raised when the video file size exceeds configured upload limits."""
    pass


class VideoDurationExceededError(URLVideoServiceError):
    """Raised when the video duration exceeds configured limits."""
    pass


class CorruptedDownloadedVideoError(URLVideoServiceError):
    """Raised when the downloaded file is not a valid, decodable video."""
    pass


# ==============================================================================
# Data Structures
# ==============================================================================

@dataclass
class URLVideoMetadata:
    """Standardized metadata container for an inspected or downloaded online video."""
    url: str
    provider: str                      # 'youtube', 'instagram', 'facebook', 'direct'
    title: str
    original_filename: str
    downloaded_path: Optional[str] = None
    file_size_bytes: int = 0
    duration_seconds: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    fps: float = 0.0
    video_codec: str = ""
    audio_codec: str = ""
    thumbnail_url: Optional[str] = None
    is_downloaded: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "url": self.url,
            "provider": self.provider,
            "title": self.title,
            "original_filename": self.original_filename,
            "downloaded_path": self.downloaded_path,
            "file_size_bytes": self.file_size_bytes,
            "duration_seconds": round(self.duration_seconds, 2),
            "resolution": list(self.resolution),
            "fps": round(self.fps, 2),
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "thumbnail_url": self.thumbnail_url,
            "is_downloaded": self.is_downloaded,
            "details": self.details,
        }


# ==============================================================================
# Anti-SSRF Security Guard
# ==============================================================================

class SSRFValidator:
    """
    Validates URLs against Server-Side Request Forgery (SSRF) vectors.
    Blocks private IP ranges, loopback, link-local, cloud metadata services, and unusual schemes.
    """

    ALLOWED_SCHEMES = {"http", "https"}

    BLOCKED_HOSTNAMES = {
        "localhost",
        "127.0.0.1",
        "::1",
        "0.0.0.0",
        "metadata.google.internal",
        "instance-data",
        "169.254.169.254"
    }

    NAT64_PREFIX = ipaddress.ip_network("64:ff9b::/96")

    @classmethod
    def validate_url(cls, url_str: str) -> str:
        """
        Parses and validates a URL string. Raises SSRFSecurityError or UnsupportedURLError if invalid.
        Returns the sanitized canonical URL.
        """
        if not url_str or not isinstance(url_str, str):
            raise UnsupportedURLError("URL string must not be empty.")

        clean_url = url_str.strip()

        try:
            parsed = urllib.parse.urlparse(clean_url)
        except Exception as e:
            raise UnsupportedURLError(f"Malformed URL: {e}")

        # 1. Scheme Check
        if parsed.scheme.lower() not in cls.ALLOWED_SCHEMES:
            raise UnsupportedURLError(
                f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS protocols are permitted."
            )

        # 2. Hostname Check
        hostname = parsed.hostname
        if not hostname:
            raise UnsupportedURLError("URL must contain a valid domain name or hostname.")

        hostname_lower = hostname.lower()

        if hostname_lower in cls.BLOCKED_HOSTNAMES:
            raise SSRFSecurityError(f"Access to '{hostname}' is blocked for security reasons.")

        # Check raw IP directly if hostname is an IP literal
        try:
            direct_ip = ipaddress.ip_address(hostname_lower)
            is_nat64 = direct_ip.version == 6 and direct_ip in cls.NAT64_PREFIX
            if (
                direct_ip.is_private
                or direct_ip.is_loopback
                or direct_ip.is_link_local
                or direct_ip.is_multicast
                or direct_ip.is_unspecified
                or (direct_ip.is_reserved and not is_nat64)
            ):
                raise SSRFSecurityError(
                    f"Direct IP access to internal/private network ({hostname}) is prohibited."
                )
            if str(direct_ip) == "169.254.169.254":
                raise SSRFSecurityError("Access to cloud metadata endpoints is blocked.")
        except ValueError:
            # Hostname is a domain name, not an IP literal
            pass

        # 3. DNS Resolution & IP Range Check
        try:
            addr_info = socket.getaddrinfo(hostname, None)
            for item in addr_info:
                ip_str = item[4][0]
                ip_obj = ipaddress.ip_address(ip_str)
                is_nat64 = ip_obj.version == 6 and ip_obj in cls.NAT64_PREFIX

                # Check for private, loopback, reserved, multicast, or link-local IPs
                if (
                    ip_obj.is_private
                    or ip_obj.is_loopback
                    or ip_obj.is_link_local
                    or ip_obj.is_multicast
                    or ip_obj.is_unspecified
                    or (ip_obj.is_reserved and not is_nat64)
                ):
                    raise SSRFSecurityError(
                        f"URL resolves to an internal or non-routable IP address ({ip_str}). Access is blocked."
                    )
                
                # Check AWS/GCP/Azure link-local metadata address (169.254.169.254)
                if ip_str == "169.254.169.254":
                    raise SSRFSecurityError("Access to cloud metadata endpoints is blocked.")

        except socket.gaierror as ge:
            logger.debug(f"DNS lookup skipped or failed for '{hostname}': {ge}")

        return clean_url


# ==============================================================================
# Base Provider Adapter
# ==============================================================================

class BaseURLAdapter(ABC):
    """Abstract base adapter for platform-specific video URL ingestion."""

    @abstractmethod
    def can_handle(self, url: str) -> bool:
        """Returns True if this adapter is designed to handle the given URL."""
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Returns provider identifier name ('youtube', 'instagram', 'facebook', 'direct')."""
        pass

    @abstractmethod
    def inspect_url(self, url: str, timeout: int = 15) -> URLVideoMetadata:
        """Inspects URL metadata (title, duration, thumbnail) without full download."""
        pass

    @abstractmethod
    def download_video(
        self,
        url: str,
        target_dir: Path,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        """Downloads the video file to target_dir with strict progress and limits."""
        pass


# ==============================================================================
# Direct Video URL Adapter (.mp4, .webm, .mov, .mkv, Direct HTTP streams)
# ==============================================================================

class DirectVideoAdapter(BaseURLAdapter):
    """Adapter for direct video links and HTTP media streams."""

    DIRECT_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}

    def can_handle(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.lower()
        if any(path.endswith(ext) for ext in self.DIRECT_EXTENSIONS):
            return True
        # If no specific social provider domain matches, treat as potential direct link
        return False

    def get_provider_name(self) -> str:
        return "direct"

    def inspect_url(self, url: str, timeout: int = 15) -> URLVideoMetadata:
        parsed = urllib.parse.urlparse(url)
        path_name = Path(parsed.path).name or "direct_video.mp4"
        clean_title = Path(path_name).stem.replace("_", " ").title()

        content_length = 0
        try:
            head_res = requests.head(url, allow_redirects=True, timeout=timeout)
            if head_res.status_code >= 400:
                raise VideoDownloadError(f"Direct video URL returned HTTP status {head_res.status_code}.")
            if head_res.status_code == 200:
                content_length = int(head_res.headers.get("Content-Length", 0))
        except Exception as e:
            if isinstance(e, URLVideoServiceError):
                raise
            logger.warning(f"Direct video URL inspection warning: {e}")

        return URLVideoMetadata(
            url=url,
            provider="direct",
            title=clean_title,
            original_filename=path_name,
            file_size_bytes=content_length,
            is_downloaded=False
        )

    def download_video(
        self,
        url: str,
        target_dir: Path,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        unique_id = uuid.uuid4().hex[:12]
        parsed = urllib.parse.urlparse(url)
        ext = Path(parsed.path).suffix.lower() or ".mp4"
        if ext not in self.DIRECT_EXTENSIONS:
            ext = ".mp4"

        dest_file = target_dir / f"direct_{unique_id}{ext}"
        part_file = target_dir / f".direct_{unique_id}{ext}.part"

        if progress_callback:
            progress_callback("Connecting to direct video source...", 10)

        try:
            with requests.get(url, stream=True, timeout=timeout_seconds, allow_redirects=True) as r:
                r.raise_for_status()
                total_size = int(r.headers.get("Content-Length", 0))
                if total_size > max_size_bytes:
                    raise VideoSizeLimitExceededError(
                        f"Video file size ({format_size_limit(total_size)}) exceeds the maximum allowed limit ({format_size_limit(max_size_bytes)})."
                    )

                try:
                    min_buf = int(getattr(BaseConfig, "MIN_FREE_DISK_BUFFER_BYTES", 256 * 1024 * 1024))
                    free_bytes = shutil.disk_usage(target_dir).free
                    if free_bytes <= min_buf or (total_size > 0 and free_bytes < total_size + min_buf):
                        raise VideoDownloadError("Insufficient disk space on the server to download this video.")
                except VideoDownloadError:
                    raise
                except Exception:
                    pass

                downloaded = 0
                with open(part_file, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded > max_size_bytes:
                                raise VideoSizeLimitExceededError(
                                    f"Download exceeded maximum size limit of {format_size_limit(max_size_bytes)}."
                                )
                            if total_size > 0 and progress_callback:
                                pct = 10 + int((downloaded / total_size) * 75)
                                progress_callback(f"Downloading direct video stream ({downloaded / (1024*1024):.1f}MB)...", min(85, pct))
                    f.flush()

            os.replace(str(part_file), str(dest_file))
            return URLVideoMetadata(
                url=url,
                provider="direct",
                title=f"Direct Video {unique_id}",
                original_filename=dest_file.name,
                downloaded_path=str(dest_file),
                file_size_bytes=dest_file.stat().st_size,
                is_downloaded=True
            )

        except OSError as os_err:
            for p in (part_file, dest_file):
                if p.exists():
                    p.unlink(missing_ok=True)
            if os_err.errno == errno.ENOSPC:
                raise VideoDownloadError("Insufficient disk space on the server while downloading this video.") from os_err
            raise VideoDownloadError(f"Direct stream download interrupted: {str(os_err)}") from os_err
        except Exception as e:
            for p in (part_file, dest_file):
                if p.exists():
                    p.unlink(missing_ok=True)
            if isinstance(e, (VideoSizeLimitExceededError, VideoDownloadError)):
                raise
            raise VideoDownloadError(f"Direct stream download failed: {str(e)}") from e


# ==============================================================================
# yt-dlp Based Public Social Media Adapters (YouTube, Instagram, Facebook)
# ==============================================================================

class YtDlpBaseAdapter(BaseURLAdapter):
    """Base class leveraging yt-dlp for supported public social platforms."""

    @staticmethod
    def _classify_ytdlp_error(exc: Exception, provider_name: str, action: str = "import") -> Tuple[str, bool]:
        """
        Classify a yt-dlp/network exception into a clear user-facing message
        and whether it is transient/retryable. Never labels every failure as private.
        """
        raw = str(exc or "").strip()
        low = raw.lower()
        platform = "YouTube" if provider_name == "youtube" else provider_name.capitalize()

        # 1. Anti-bot / CAPTCHA / automated-access verification gate (NOT a private video!)
        if (
            "not a bot" in low
            or "confirm you're not a bot" in low
            or "confirm you’re not a bot" in low
            or "captcha" in low
            or "bot detection" in low
        ):
            return (
                f"{platform} temporarily requested bot verification (\"Sign in to confirm you're not a bot\") "
                "for automated requests from this network. This does not necessarily mean the video is private. "
                "Please wait and try again later, or upload the MP4 file directly.",
                False,
            )

        # 2. Age-restricted / members-only / login-required
        if (
            "age-restricted" in low
            or "confirm your age" in low
            or "members-only" in low
            or "join this channel" in low
            or "login required" in low
            or "requires authentication" in low
            or "sign in to view" in low
        ):
            return (
                f"This {platform} video is age-restricted, members-only, or login-required and cannot be imported.",
                False,
            )

        # 3. Genuinely private video
        if "private video" in low or "this video is private" in low or "is private" in low:
            return (
                f"This {platform} video is private and cannot be imported.",
                False,
            )

        # 4. Copyright / DRM protection
        if "drm" in low or "copyright" in low or "protected by drm" in low:
            return (
                f"This {platform} video cannot be imported due to DRM or copyright protection.",
                False,
            )

        # 5. FFmpeg / stream merge / postprocessing failure
        if "merging of multiple formats" in low or "ffmpeg" in low or "ffprobe" in low or "postprocessing" in low:
            return (
                "FFmpeg failed to merge or verify the downloaded video and audio streams. "
                "Please try again or upload the MP4 file directly.",
                False,
            )

        # 6. Network timeout / transient connection errors (retryable once)
        if (
            "timed out" in low
            or "timeout" in low
            or "connection reset" in low
            or "connection aborted" in low
            or "remote end closed" in low
            or "temporarily unavailable" in low
            or "temporary failure" in low
            or "http error 502" in low
            or "http error 503" in low
            or "http error 504" in low
            or "http error 429" in low
            or "too many requests" in low
            or "urlopen error" in low
            or "name or service not known" in low
            or "getaddrinfo failed" in low
            or "ssl:" in low
            or "tls" in low
        ):
            return (
                f"Network timeout or connection error while trying to {action} from {platform}. Please try again.",
                True,
            )

        # 7. Unavailable / deleted / invalid video ID
        if (
            "video unavailable" in low
            or "has been removed" in low
            or "deleted" in low
            or "does not exist" in low
            or "incomplete youtube id" in low
            or "truncated id" in low
            or "not found" in low
            or "http error 404" in low
            or "unavailable" in low
        ):
            return (
                f"This {platform} video is unavailable, deleted, or the video URL is invalid.",
                False,
            )

        # 8. Extractor / format parsing failure
        if (
            "unable to extract" in low
            or "extractor" in low
            or "player response" in low
            or "nsig" in low
            or "no video formats found" in low
            or "requested format is not available" in low
        ):
            return (
                f"{platform} extractor failed to read metadata or playable streams for this URL. "
                "Please verify the link or upload the MP4 file directly.",
                False,
            )

        # 9. Generic download / inspection failure (do NOT mislabel as private)
        return (
            f"Unable to {action} this video from {platform} due to a download failure. "
            "Please check the link and try again, or upload the MP4 file directly.",
            False,
        )

    def _build_ydl_options(self, target_template: str, max_size_bytes: int, timeout_seconds: int) -> Dict[str, Any]:
        """Builds hardened, sandboxed yt-dlp options with verified bundled FFmpeg location."""
        opts: Dict[str, Any] = {
            "outtmpl": target_template,
            "format": "bestvideo[vcodec^=avc1][height<=720]+bestaudio[acodec^=mp4a]/bestvideo[height<=720]+bestaudio/best[ext=mp4][height<=720]/best[height<=720]/best",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "merge_output_format": "mp4",
            "socket_timeout": timeout_seconds,
            "max_filesize": max_size_bytes,
            "nocheckcertificate": False,
            "ignoreerrors": False,
            "no_color": True,
            "geo_bypass": True,
        }
        try:
            from utils.ffmpeg_utils import get_ffmpeg_executable
            ffmpeg_exe = get_ffmpeg_executable()
            if ffmpeg_exe:
                opts["ffmpeg_location"] = ffmpeg_exe
        except Exception as ff_err:
            logger.warning(f"Bundled FFmpeg unavailable for yt-dlp merge ({ff_err}); falling back to single-file formats.")
            opts["format"] = "best[ext=mp4][height<=720]/best[ext=mp4]/best[height<=720]/best"
            opts.pop("merge_output_format", None)
        return opts

    def _execute_ytdlp_download(
        self,
        url: str,
        target_dir: Path,
        provider_name: str,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        try:
            import yt_dlp
        except ImportError:
            raise VideoDownloadError("yt-dlp is required for social media video extraction but is not installed.")

        unique_id = uuid.uuid4().hex[:12]
        output_template = str(target_dir / f"{provider_name}_{unique_id}.%(ext)s")

        if progress_callback:
            progress_callback(f"Resolving public {provider_name.capitalize()} media stream...", 15)

        ydl_opts = self._build_ydl_options(output_template, max_size_bytes, timeout_seconds)

        # Attach custom progress hook
        def _ydl_progress_hook(d):
            if d.get("status") == "downloading" and progress_callback:
                total_bytes = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                downloaded = d.get("downloaded_bytes", 0)
                if total_bytes > 0:
                    pct = 20 + int((downloaded / total_bytes) * 65)
                    progress_callback(f"Downloading from {provider_name.capitalize()} ({downloaded / (1024*1024):.1f}MB)...", min(85, pct))

        ydl_opts["progress_hooks"] = [_ydl_progress_hook]

        max_attempts = 2
        for attempt in range(max_attempts):
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    if not info:
                        raise VideoDownloadError("Could not retrieve video information from the provided URL.")

                    raw_filename = ydl.prepare_filename(info)

                    # Resolve final output path (may have been remuxed to .mp4)
                    candidate_paths = [
                        Path(raw_filename),
                        Path(raw_filename.rsplit(".", 1)[0] + ".mp4"),
                        target_dir / f"{provider_name}_{unique_id}.mp4"
                    ]

                    final_path = None
                    for cand in candidate_paths:
                        if cand.exists() and cand.stat().st_size > 0:
                            final_path = cand
                            break

                    if not final_path:
                        matches = list(target_dir.glob(f"{provider_name}_{unique_id}*"))
                        if matches and matches[0].stat().st_size > 0:
                            final_path = matches[0]

                    if not final_path or not final_path.exists() or final_path.stat().st_size == 0:
                        raise VideoDownloadError("Video file was not created or is empty after download.")

                    # Check filesize limit
                    actual_size = final_path.stat().st_size
                    if actual_size > max_size_bytes:
                        final_path.unlink(missing_ok=True)
                        raise VideoSizeLimitExceededError(
                            f"Downloaded video size ({format_size_limit(actual_size)}) exceeds limit of {format_size_limit(max_size_bytes)}."
                        )

                    title = str(info.get("title", f"{provider_name.capitalize()}_Video_{unique_id}"))
                    duration = float(info.get("duration", 0.0) or 0.0)
                    thumb = str(info.get("thumbnail", ""))

                    logger.info(
                        f"Successfully ingested {provider_name} video: '{title}' -> {final_path.name} "
                        f"({actual_size} bytes, duration: {duration:.1f}s)"
                    )

                    return URLVideoMetadata(
                        url=url,
                        provider=provider_name,
                        title=title,
                        original_filename=final_path.name,
                        downloaded_path=str(final_path),
                        file_size_bytes=actual_size,
                        duration_seconds=duration,
                        thumbnail_url=thumb,
                        is_downloaded=True,
                        details={"extractor": info.get("extractor", provider_name)}
                    )

            except (VideoSizeLimitExceededError, VideoDurationExceededError, VideoDownloadError):
                for leftover in target_dir.glob(f"{provider_name}_{unique_id}*"):
                    leftover.unlink(missing_ok=True)
                raise
            except Exception as exc:
                for leftover in target_dir.glob(f"{provider_name}_{unique_id}*"):
                    leftover.unlink(missing_ok=True)
                friendly_msg, retryable = self._classify_ytdlp_error(exc, provider_name, action="download")
                logger.warning(
                    f"[YTDLP_DOWNLOAD_ERR] provider={provider_name} attempt={attempt+1}/{max_attempts} "
                    f"retryable={retryable} raw={type(exc).__name__}: {str(exc)[:260]}"
                )
                if retryable and attempt + 1 < max_attempts:
                    time.sleep(1.5)
                    continue
                raise VideoDownloadError(friendly_msg) from exc


class YouTubeAdapter(YtDlpBaseAdapter):
    """Adapter for YouTube Standard, Shorts, and youtu.be links."""

    YT_PATTERNS = [
        r"(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:watch\?v=|embed\/|v\/|shorts\/)|youtu\.be\/)([a-zA-Z0-9_-]{11})"
    ]

    def can_handle(self, url: str) -> bool:
        domain = urllib.parse.urlparse(url).netloc.lower()
        return "youtube.com" in domain or "youtu.be" in domain

    def get_provider_name(self) -> str:
        return "youtube"

    def inspect_url(self, url: str, timeout: int = 15) -> URLVideoMetadata:
        if not any(re.search(pat, url) for pat in self.YT_PATTERNS):
            raise UnsupportedURLError(
                "Invalid YouTube URL. Please provide a valid youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/... link."
            )
        try:
            import yt_dlp
        except ImportError as ie:
            raise VideoDownloadError("yt-dlp is required for YouTube video inspection but is not installed.") from ie

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": timeout,
            "noplaylist": True,
            "extract_flat": False,
        }
        max_attempts = 2
        for attempt in range(max_attempts):
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=False)
                    if not info:
                        raise VideoDownloadError("Unable to retrieve video information from YouTube.")
                    w = int(info.get("width") or 0)
                    h = int(info.get("height") or 0)
                    return URLVideoMetadata(
                        url=url,
                        provider="youtube",
                        title=str(info.get("title") or "YouTube Video"),
                        original_filename=f"youtube_{info.get('id', 'video')}.mp4",
                        duration_seconds=float(info.get("duration", 0.0) or 0.0),
                        resolution=(w, h),
                        thumbnail_url=str(info.get("thumbnail", "")),
                        is_downloaded=False,
                        details={"availability": info.get("availability", "public")},
                    )
            except URLVideoServiceError:
                raise
            except Exception as exc:
                friendly_msg, retryable = self._classify_ytdlp_error(exc, "youtube", action="inspect")
                logger.warning(
                    f"[YTDLP_INSPECT_ERR] provider=youtube attempt={attempt+1}/{max_attempts} "
                    f"retryable={retryable} raw={type(exc).__name__}: {str(exc)[:260]}"
                )
                if retryable and attempt + 1 < max_attempts:
                    time.sleep(1.5)
                    continue
                raise VideoDownloadError(friendly_msg) from exc

    def download_video(
        self,
        url: str,
        target_dir: Path,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        return self._execute_ytdlp_download(
            url=url,
            target_dir=target_dir,
            provider_name="youtube",
            max_size_bytes=max_size_bytes,
            timeout_seconds=timeout_seconds,
            progress_callback=progress_callback
        )


class InstagramAdapter(YtDlpBaseAdapter):
    """Adapter for Instagram Reels, Videos, and Posts."""

    def can_handle(self, url: str) -> bool:
        domain = urllib.parse.urlparse(url).netloc.lower()
        return "instagram.com" in domain or "instagr.am" in domain

    def get_provider_name(self) -> str:
        return "instagram"

    def inspect_url(self, url: str, timeout: int = 15) -> URLVideoMetadata:
        try:
            import yt_dlp
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "socket_timeout": timeout,
                "noplaylist": True,
                "extract_flat": False,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise VideoDownloadError("Unable to retrieve video information from Instagram.")
                return URLVideoMetadata(
                    url=url,
                    provider="instagram",
                    title=str(info.get("title") or "Instagram Video"),
                    original_filename=f"instagram_{info.get('id', 'video')}.mp4",
                    duration_seconds=float(info.get("duration", 0.0) or 0.0),
                    thumbnail_url=str(info.get("thumbnail", "")),
                    is_downloaded=False
                )
        except yt_dlp.utils.DownloadError as de:
            err_msg = str(de).lower()
            if "private" in err_msg or "restricted" in err_msg or "sign in" in err_msg or "login" in err_msg:
                raise VideoDownloadError(
                    "Unable to import this video from Instagram. The video may be private, restricted, protected, or unsupported."
                ) from de
            elif "unavailable" in err_msg or "not found" in err_msg or "404" in err_msg:
                raise VideoDownloadError("This Instagram video is unavailable, removed, or not found.") from de
            else:
                raise VideoDownloadError(f"Unable to inspect this video from Instagram: {str(de)}") from de
        except Exception as e:
            if isinstance(e, URLVideoServiceError):
                raise
            err_msg = str(e).lower()
            if "private" in err_msg or "restricted" in err_msg or "sign in" in err_msg or "login" in err_msg:
                raise VideoDownloadError(
                    "Unable to import this video from Instagram. The video may be private, restricted, protected, or unsupported."
                ) from e
            raise VideoDownloadError(f"Unable to inspect Instagram video: {str(e)}") from e

    def download_video(
        self,
        url: str,
        target_dir: Path,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        return self._execute_ytdlp_download(
            url=url,
            target_dir=target_dir,
            provider_name="instagram",
            max_size_bytes=max_size_bytes,
            timeout_seconds=timeout_seconds,
            progress_callback=progress_callback
        )


class FacebookAdapter(YtDlpBaseAdapter):
    """Adapter for Facebook Watch, Reels, and Shared Videos."""

    def can_handle(self, url: str) -> bool:
        domain = urllib.parse.urlparse(url).netloc.lower()
        return "facebook.com" in domain or "fb.watch" in domain or "fb.com" in domain

    def get_provider_name(self) -> str:
        return "facebook"

    def inspect_url(self, url: str, timeout: int = 15) -> URLVideoMetadata:
        try:
            import yt_dlp
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "socket_timeout": timeout,
                "noplaylist": True,
                "extract_flat": False,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if not info:
                    raise VideoDownloadError("Unable to retrieve video information from Facebook.")
                return URLVideoMetadata(
                    url=url,
                    provider="facebook",
                    title=str(info.get("title") or "Facebook Video"),
                    original_filename=f"facebook_{info.get('id', 'video')}.mp4",
                    duration_seconds=float(info.get("duration", 0.0) or 0.0),
                    thumbnail_url=str(info.get("thumbnail", "")),
                    is_downloaded=False
                )
        except yt_dlp.utils.DownloadError as de:
            err_msg = str(de).lower()
            if "private" in err_msg or "restricted" in err_msg or "sign in" in err_msg or "login" in err_msg:
                raise VideoDownloadError(
                    "Unable to import this video from Facebook. The video may be private, restricted, protected, or unsupported."
                ) from de
            elif "unavailable" in err_msg or "not found" in err_msg or "404" in err_msg:
                raise VideoDownloadError("This Facebook video is unavailable, removed, or not found.") from de
            else:
                raise VideoDownloadError(f"Unable to inspect this video from Facebook: {str(de)}") from de
        except Exception as e:
            if isinstance(e, URLVideoServiceError):
                raise
            err_msg = str(e).lower()
            if "private" in err_msg or "restricted" in err_msg or "sign in" in err_msg or "login" in err_msg:
                raise VideoDownloadError(
                    "Unable to import this video from Facebook. The video may be private, restricted, protected, or unsupported."
                ) from e
            raise VideoDownloadError(f"Unable to inspect Facebook video: {str(e)}") from e

    def download_video(
        self,
        url: str,
        target_dir: Path,
        max_size_bytes: int,
        timeout_seconds: int,
        progress_callback: Optional[Callable[[str, int], None]] = None
    ) -> URLVideoMetadata:
        return self._execute_ytdlp_download(
            url=url,
            target_dir=target_dir,
            provider_name="facebook",
            max_size_bytes=max_size_bytes,
            timeout_seconds=timeout_seconds,
            progress_callback=progress_callback
        )


# ==============================================================================
# Central URL Video Ingestion Service
# ==============================================================================

class URLVideoService:
    """
    Production-grade facade orchestrating online video ingestion.
    Enforces SSRF filtering, provider adapter delegation, media stream validation,
    duration constraints, and secure storage lifecycle management.
    """

    def __init__(self, target_folder: Optional[Path] = None):
        self.target_folder = Path(target_folder or getattr(BaseConfig, "UPLOAD_FOLDER", "uploads")).resolve()
        self.target_folder.mkdir(parents=True, exist_ok=True)

        self.max_size_bytes = int(getattr(BaseConfig, "MAX_URL_VIDEO_SIZE_MB", 8192)) * 1024 * 1024
        self.max_duration_sec = float(getattr(BaseConfig, "MAX_URL_VIDEO_DURATION_SECONDS", 1500.0))
        self.timeout_sec = int(getattr(BaseConfig, "URL_DOWNLOAD_TIMEOUT_SECONDS", 120))
        self.min_free_disk_bytes = int(getattr(BaseConfig, "MIN_FREE_DISK_BUFFER_BYTES", 256 * 1024 * 1024))

        # Register provider adapters in precedence order
        self.adapters: List[BaseURLAdapter] = [
            YouTubeAdapter(),
            InstagramAdapter(),
            FacebookAdapter(),
            DirectVideoAdapter(),
        ]

    def _resolve_adapter(self, url: str) -> BaseURLAdapter:
        """Finds the appropriate adapter for the given URL, defaulting to DirectVideoAdapter."""
        for adapter in self.adapters:
            if adapter.can_handle(url):
                return adapter
        # Fallback to direct adapter for arbitrary streaming URLs
        return self.adapters[-1]

    def is_valid_url(self, url: str) -> bool:
        """Fast pre-validation of URL syntax and scheme."""
        if not url or not isinstance(url, str):
            return False
        try:
            SSRFValidator.validate_url(url)
            return True
        except Exception:
            return False

    def inspect_url(self, url: str) -> URLVideoMetadata:
        """
        Validates URL security and inspects metadata (title, provider, duration).
        """
        safe_url = SSRFValidator.validate_url(url)
        adapter = self._resolve_adapter(safe_url)
        return adapter.inspect_url(safe_url, timeout=15)

    def download_video(
        self,
        url: str,
        progress_callback: Optional[Callable[[str, int], None]] = None,
        *,
        require_audio: bool = False,
    ) -> URLVideoMetadata:
        """
        End-to-end secure ingestion workflow:
        1. SSRF and scheme validation.
        2. Adapter resolution.
        3. Media download with size and timeout boundaries.
        4. Physical video integrity inspection via OpenCV/FFprobe.
        5. Duration boundary verification.
        6. Metadata compilation.

        Returns:
            URLVideoMetadata: Verified downloaded video object.
        """
        t0 = time.time()
        logger.info(f"[URL_INGESTION_STARTED] Validating and downloading online video: {url}")

        if progress_callback:
            progress_callback("Validating video URL and security parameters...", 5)

        # 1. SSRF Validation
        safe_url = SSRFValidator.validate_url(url)

        # 2. Resolve Adapter
        adapter = self._resolve_adapter(safe_url)
        logger.info(f"Using adapter '{adapter.get_provider_name()}' for URL: {safe_url}")

        # 3. Download Media (disk space safety guard)
        try:
            free_bytes = shutil.disk_usage(self.target_folder).free
            if free_bytes <= self.min_free_disk_bytes:
                raise VideoDownloadError("Insufficient disk space on the server to download this video.")
        except VideoDownloadError:
            raise
        except Exception:
            pass

        metadata = adapter.download_video(
            url=safe_url,
            target_dir=self.target_folder,
            max_size_bytes=self.max_size_bytes,
            timeout_seconds=self.timeout_sec,
            progress_callback=progress_callback
        )

        downloaded_file = Path(metadata.downloaded_path) if metadata.downloaded_path else None

        # 4. Physical Video Verification & Media Telemetry
        if progress_callback:
            progress_callback("Validating downloaded video streams and integrity...", 90)

        if not downloaded_file or not downloaded_file.exists() or downloaded_file.stat().st_size == 0:
            raise VideoDownloadError("Downloaded video file is missing or empty.")

        try:
            cap = cv2.VideoCapture(str(downloaded_file))
            if not cap.isOpened():
                cap.release()
                downloaded_file.unlink(missing_ok=True)
                raise CorruptedDownloadedVideoError("Downloaded file could not be parsed as a valid video.")

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()

            if frame_count <= 0 or width <= 0 or height <= 0:
                downloaded_file.unlink(missing_ok=True)
                raise CorruptedDownloadedVideoError(
                    f"Downloaded file has invalid video dimensions ({width}x{height}, {frame_count} frames)."
                )

            dec_ok, dec_err = verify_video_stream_decodable(downloaded_file)
            if not dec_ok:
                downloaded_file.unlink(missing_ok=True)
                raise CorruptedDownloadedVideoError(
                    dec_err or "Downloaded file is corrupted or does not contain a readable video stream."
                )

            # Verify audio + video streams via FFprobe/FFmpeg inspection
            has_video = True
            has_audio = False
            video_codec = ""
            audio_codec = ""
            probed_dur = 0.0
            try:
                from utils.ffmpeg_utils import probe_media_info
                probe = probe_media_info(downloaded_file)
                has_video = bool(probe.get("has_video", True))
                has_audio = bool(probe.get("has_audio", False))
                v_info = probe.get("video") or {}
                a_info = probe.get("audio") or {}
                video_codec = str(v_info.get("codec_name") or "")
                audio_codec = str(a_info.get("codec_name") or "")
                probed_dur = float(probe.get("duration") or v_info.get("duration") or 0.0)
                if v_info.get("width") and v_info.get("height"):
                    width = int(v_info["width"])
                    height = int(v_info["height"])
                if v_info.get("fps"):
                    fps = float(v_info["fps"])
            except Exception as probe_err:
                logger.warning(f"Media probe warning on imported URL file '{downloaded_file.name}': {probe_err}")
                has_audio = False

            if not has_video:
                downloaded_file.unlink(missing_ok=True)
                raise CorruptedDownloadedVideoError("Downloaded file does not contain a readable video stream.")

            calc_duration = frame_count / fps if fps > 0 else 0.0
            actual_duration = probed_dur if probed_dur > 0 else (metadata.duration_seconds if metadata.duration_seconds > 0 else calc_duration)

            # 5. Duration Limit Check (run before optional audio requirement so oversized clips report duration clearly)
            if actual_duration > self.max_duration_sec:
                downloaded_file.unlink(missing_ok=True)
                raise VideoDurationExceededError(
                    f"Video duration ({actual_duration:.1f}s) exceeds maximum allowed limit ({self.max_duration_sec:.1f}s)."
                )

            if require_audio and not has_audio:
                downloaded_file.unlink(missing_ok=True)
                raise CorruptedDownloadedVideoError(
                    "Downloaded video contains no audio stream. Dubbing requires a video with spoken English audio."
                )

            metadata.duration_seconds = actual_duration
            metadata.resolution = (width, height)
            metadata.fps = fps
            metadata.video_codec = video_codec
            metadata.audio_codec = audio_codec
            metadata.file_size_bytes = downloaded_file.stat().st_size
            metadata.is_downloaded = True
            metadata.details["has_video"] = has_video
            metadata.details["has_audio"] = has_audio

            elapsed = time.time() - t0
            logger.info(
                f"[URL_INGESTION_COMPLETED] Video imported successfully in {elapsed:.2f}s: "
                f"'{metadata.original_filename}' ({width}x{height} @ {fps:.1f}fps, {actual_duration:.2f}s, {metadata.file_size_bytes} bytes)"
            )

            if progress_callback:
                progress_callback("Video imported and verified successfully.", 100)

            return metadata

        except Exception as e:
            if downloaded_file and downloaded_file.exists():
                try:
                    downloaded_file.unlink(missing_ok=True)
                except Exception:
                    pass
            if isinstance(e, (URLVideoServiceError,)):
                raise
            raise CorruptedDownloadedVideoError(f"Downloaded media validation failed: {str(e)}") from e
