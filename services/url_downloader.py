import os
import re
import uuid
from pathlib import Path
from typing import Tuple
from utils.logger import logger


class URLDownloaderService:
    """
    Downloads source video files from online URLs (YouTube, Vimeo, direct MP4 links, etc.)
    using yt-dlp or direct stream download.
    """

    def __init__(self, target_folder: Path = Path("uploads")):
        self.target_folder = Path(target_folder)
        self.target_folder.mkdir(parents=True, exist_ok=True)

    def is_valid_url(self, url: str) -> bool:
        """Validate whether the given string is a valid web URL."""
        if not url:
            return False
        pattern = r"^https?:\/\/(www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b([-a-zA-Z0-9()@:%_\+.~#?&//=]*)$"
        return bool(re.match(pattern, url.strip()))

    def download_video(self, url: str) -> Tuple[str, str, int]:
        """
        Downloads the video from the URL to target_folder.

        Returns:
            Tuple[str, str, int]: (saved_file_path, original_title, file_size_bytes)
        """
        logger.info(f"Initiating video download from URL: {url}")
        unique_id = uuid.uuid4().hex[:12]
        output_template = str(self.target_folder / f"url_{unique_id}.%(ext)s")

        try:
            import yt_dlp

            ydl_opts = {
                "outtmpl": output_template,
                "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "merge_output_format": "mp4",
                "socket_timeout": 30
            }
            try:
                from utils.ffmpeg_utils import get_ffmpeg_executable
                ff_exe = get_ffmpeg_executable()
                if ff_exe:
                    ydl_opts["ffmpeg_location"] = ff_exe
            except Exception:
                ydl_opts["format"] = "best[ext=mp4]/best"
                ydl_opts.pop("merge_output_format", None)

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = ydl.prepare_filename(info)
                # Ensure .mp4 extension after merge
                if not filename.endswith(".mp4") and os.path.exists(filename.rsplit(".", 1)[0] + ".mp4"):
                    filename = filename.rsplit(".", 1)[0] + ".mp4"
                
                title = info.get("title", f"Video_{unique_id}") + ".mp4"
                size = os.path.getsize(filename) if os.path.exists(filename) else 0

                logger.info(f"Downloaded online video to '{filename}' ({size} bytes, title='{title}')")
                return filename, title, size

        except Exception as e:
            logger.warning(f"yt-dlp download failed: {e}. Falling back to direct stream download...")
            import requests

            res = requests.get(url, stream=True, timeout=30)
            res.raise_for_status()

            dest_path = str(self.target_folder / f"url_{unique_id}.mp4")
            with open(dest_path, "wb") as f:
                for chunk in res.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

            size = os.path.getsize(dest_path)
            return dest_path, f"Online_Video_{unique_id}.mp4", size
