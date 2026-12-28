import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any
from utils.logger import logger


class VideoSplitterService:
    """
    Handles length checks and video splitting for long videos (> 10 mins / 600s)
    as specified in the project pipeline flowchart ("Is Video > 10 min? -> Split & Deliver in Segments").
    """

    MAX_SEGMENT_DURATION_SECONDS = 600.0  # 10 minutes

    def __init__(self, segment_duration: float = 600.0):
        self.segment_duration = segment_duration

    def should_split(self, duration_seconds: float) -> bool:
        """Check if video exceeds the 10-minute threshold."""
        return duration_seconds > self.segment_duration

    def split_video(self, video_path: str, output_dir: Path, total_duration: float) -> List[Dict[str, Any]]:
        """
        Splits a video file into segments of <= 10 minutes using fast FFmpeg stream copy.

        Returns:
            List[Dict[str, Any]]: List of segment descriptors.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        segments = []

        num_segments = int(total_duration // self.segment_duration) + (1 if total_duration % self.segment_duration > 0 else 0)
        logger.info(f"Splitting video '{video_path}' (Total duration: {total_duration:.2f}s) into {num_segments} segment(s)")

        for i in range(num_segments):
            start_time = i * self.segment_duration
            remaining = total_duration - start_time
            curr_duration = min(self.segment_duration, remaining)
            
            segment_filename = f"segment_{i+1:02d}.mp4"
            segment_path = str(output_dir / segment_filename)

            from utils.ffmpeg_utils import get_ffmpeg_executable
            ffmpeg_exe = get_ffmpeg_executable()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-ss", str(start_time),
                "-i", video_path,
                "-t", str(curr_duration),
                "-c", "copy",
                segment_path
            ]

            logger.info(f"Creating segment {i+1}/{num_segments}: {start_time:.1f}s to {start_time+curr_duration:.1f}s -> {segment_path}")
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

            if res.returncode != 0:
                # If copy fails due to keyframe alignment, re-encode segment
                cmd_reencode = [
                    ffmpeg_exe, "-y",
                    "-ss", str(start_time),
                    "-i", video_path,
                    "-t", str(curr_duration),
                    "-c:v", "libx264", "-c:a", "aac",
                    segment_path
                ]
                subprocess.run(cmd_reencode, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            segments.append({
                "segment_index": i + 1,
                "start_time": start_time,
                "end_time": start_time + curr_duration,
                "duration": curr_duration,
                "video_path": segment_path,
                "output_dubbed_path": None,
                "status": "pending"
            })

        return segments
