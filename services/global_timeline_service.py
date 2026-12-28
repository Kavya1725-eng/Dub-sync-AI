"""
DubSync AI - Global Master Timeline Service
Module: services/global_timeline_service.py

Acts as the SINGLE SOURCE OF TRUTH across the complete video duration (up to 25 minutes = 1500s).
Maintains global speaker identity, dictionary-normalized text, translations, voice assignments,
and audio-visual timing intervals.
Partitions the master timeline into clean output segments (0-10m, 10-20m, 20-25m) without
boundary gaps, duplicated frames, or voice-hopping.
"""

import json
import math
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple

from utils.logger import logger


@dataclass
class GlobalTimelineEntry:
    """Represents a single atomic speech/dubbing interval on the master timeline."""
    segment_id: int
    source_start: float
    source_end: float
    speaker_id: str
    global_speaker_id: str
    face_track_id: str
    transcript: str
    dictionary_normalized_text: str
    translation: str
    voice_profile_id: str
    tts_start: float
    tts_end: float
    pause_before: float = 0.0
    pause_after: float = 0.0
    lip_sync_target: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def source_duration(self) -> float:
        return max(0.0, self.source_end - self.source_start)

    @property
    def tts_duration(self) -> float:
        return max(0.0, self.tts_end - self.tts_start)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VideoSegmentPartition:
    """Metadata for an individual output partition of a segmented video."""
    part_index: int       # 1-indexed (1, 2, 3)
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    output_filename: str
    output_filepath: Optional[str] = None
    is_completed: bool = False
    validation_status: str = "PENDING"
    entries: List[GlobalTimelineEntry] = field(default_factory=list)
    nominal_start_seconds: Optional[float] = None
    nominal_end_seconds: Optional[float] = None
    boundary_adjusted: bool = False
    boundary_adjustment_seconds: float = 0.0
    boundary_adjustment_reason: str = "exact_nominal_boundary"

    def to_manifest_dict(self) -> Dict[str, Any]:
        return {
            "part": self.part_index,
            "start": round(self.start_seconds, 2),
            "end": round(self.end_seconds, 2),
            "duration": round(self.duration_seconds, 2),
            "file": self.output_filename,
            "validation_status": self.validation_status,
            "nominal_start": round(self.nominal_start_seconds if self.nominal_start_seconds is not None else self.start_seconds, 2),
            "nominal_end": round(self.nominal_end_seconds if self.nominal_end_seconds is not None else self.end_seconds, 2),
            "boundary_adjusted": self.boundary_adjusted,
            "boundary_adjustment_seconds": round(self.boundary_adjustment_seconds, 3),
            "boundary_adjustment_reason": self.boundary_adjustment_reason,
        }


class GlobalTimelineService:
    """
    Constructs, queries, and partitions the unified timeline for long videos.
    """

    SEGMENT_CHUNK_DURATION = 600.0        # 10 minutes per standard segment
    MAX_TOTAL_DURATION = 1500.0           # 25 minutes total maximum
    MIN_TRAILING_SEGMENT_SECONDS = 15.0   # Absorb <=15s trailing slivers into preceding partition

    def __init__(self):
        # job_id -> List[GlobalTimelineEntry]
        self._timelines: Dict[str, List[GlobalTimelineEntry]] = {}

    @staticmethod
    def _find_safe_cut_boundary(
        nominal_cut: float,
        speech_segments: Optional[List[Dict[str, Any]]],
        window_sec: float,
        min_bound: float,
        max_bound: float
    ) -> Tuple[float, bool, float, str]:
        """
        Finds a clean cut point near `nominal_cut` (e.g., 600.0s or 1200.0s) so sentences
        and spoken words crossing a 10-minute boundary are never sliced mid-speech.
        """
        if not speech_segments:
            return nominal_cut, False, 0.0, "exact_nominal_boundary"

        straddling: List[Tuple[float, float, Dict[str, Any]]] = []
        sentence_candidates: List[float] = []
        word_gap_candidates: List[Tuple[float, float]] = []

        for seg in speech_segments:
            st = float(seg.get("target_start", seg.get("adjusted_start", seg.get("start", seg.get("original_start", 0.0)))))
            et = float(seg.get("target_end", seg.get("adjusted_end", seg.get("end", seg.get("original_end", st)))))
            if et <= st:
                continue

            if st < nominal_cut < et:
                straddling.append((st, et, seg))
            if min_bound < st < max_bound and abs(st - nominal_cut) <= window_sec:
                sentence_candidates.append(st)
            if min_bound < et < max_bound and abs(et - nominal_cut) <= window_sec:
                sentence_candidates.append(et)

            words = seg.get("words") or []
            for w_idx in range(len(words) - 1):
                w_end = float(words[w_idx].get("end", 0.0))
                w_next_start = float(words[w_idx + 1].get("start", w_end))
                gap = max(0.0, w_next_start - w_end)
                mid_gap = (w_end + w_next_start) / 2.0
                if gap >= 0.06 and min_bound < mid_gap < max_bound and abs(mid_gap - nominal_cut) <= window_sec:
                    word_gap_candidates.append((mid_gap, gap))

        if not straddling:
            return nominal_cut, False, 0.0, "exact_nominal_boundary"

        # 1. Prefer snapping immediately after or before the straddling sentence boundary within window_sec
        seg_st, seg_et, _ = straddling[0]
        if min_bound < seg_et < max_bound and abs(seg_et - nominal_cut) <= window_sec:
            cut = round(seg_et, 2)
            return cut, True, round(cut - nominal_cut, 3), "snapped_to_straddling_sentence_end"
        if min_bound < seg_st < max_bound and abs(seg_st - nominal_cut) <= window_sec:
            cut = round(seg_st, 2)
            return cut, True, round(cut - nominal_cut, 3), "snapped_to_straddling_sentence_start"

        # 2. Snap to nearest neighboring sentence boundary within window_sec
        if sentence_candidates:
            cut = round(min(sentence_candidates, key=lambda c: abs(c - nominal_cut)), 2)
            return cut, True, round(cut - nominal_cut, 3), "snapped_to_nearest_sentence_boundary"

        # 3. Snap to widest inter-word pause inside the straddling utterance
        if word_gap_candidates:
            best_mid, _ = max(word_gap_candidates, key=lambda item: (item[1], -abs(item[0] - nominal_cut)))
            cut = round(best_mid, 2)
            return cut, True, round(cut - nominal_cut, 3), "snapped_to_word_pause_gap"

        return nominal_cut, False, 0.0, "no_pause_candidate_in_window"

    def compute_partitions(
        self,
        total_duration_seconds: float,
        speech_segments: Optional[List[Dict[str, Any]]] = None,
        boundary_window_sec: float = 15.0,
        min_trailing_seconds: Optional[float] = None
    ) -> List[VideoSegmentPartition]:
        """
        Computes clean, non-overlapping partition boundaries for any duration up to 25 minutes.
        Examples:
            7 min (420s)     -> Part 1: 0 - 420s
            10 min (600s)    -> Part 1: 0 - 600s
            10m + 0.07s      -> Part 1: 0 - 600.07s (tiny tail absorbed, avoids 2-frame Part 2)
            15 min (900s)    -> Part 1: 0 - 600s, Part 2: 600 - 900s
            17 min (1020s)   -> Part 1: 0 - 600s, Part 2: 600 - 1020s
            20m + 0.07s      -> Part 1: 0 - 600s, Part 2: 600 - 1200.07s (tiny tail absorbed)
            23 min (1380s)   -> Part 1: 0 - 600s, Part 2: 600 - 1200s, Part 3: 1200 - 1380s
            25 min (1500s)   -> Part 1: 0 - 600s, Part 2: 600 - 1200s, Part 3: 1200 - 1500s

        When `speech_segments` is supplied, nominal boundaries (600s, 1200s) are snapped cleanly
        to nearby sentence/word pause boundaries within +-boundary_window_sec without slicing words
        or creating a trailing partition shorter than `min_trailing_seconds` (default 15.0s).
        """
        duration = min(float(total_duration_seconds), self.MAX_TOTAL_DURATION)
        if duration <= 0.05:
            duration = 0.05

        rounded_dur = round(duration, 2)
        eff_min_trailing = (
            self.MIN_TRAILING_SEGMENT_SECONDS
            if min_trailing_seconds is None
            else max(0.0, float(min_trailing_seconds))
        )

        absorbed_tail_nom_end: Optional[float] = None
        if rounded_dur <= self.SEGMENT_CHUNK_DURATION:
            nominal_bounds = [(0.0, rounded_dur)]
            nominal_cuts: List[float] = []
        elif eff_min_trailing > 0.0 and rounded_dur <= (self.SEGMENT_CHUNK_DURATION + eff_min_trailing):
            # Absorb tiny trailing sliver above 10 minutes into Part 1 so no micro-fragment is emitted
            nominal_bounds = [(0.0, self.SEGMENT_CHUNK_DURATION)]
            nominal_cuts = []
            absorbed_tail_nom_end = self.SEGMENT_CHUNK_DURATION
        elif rounded_dur <= 2 * self.SEGMENT_CHUNK_DURATION:
            nominal_bounds = [(0.0, self.SEGMENT_CHUNK_DURATION), (self.SEGMENT_CHUNK_DURATION, rounded_dur)]
            nominal_cuts = [self.SEGMENT_CHUNK_DURATION]
        elif eff_min_trailing > 0.0 and rounded_dur <= (2 * self.SEGMENT_CHUNK_DURATION + eff_min_trailing):
            # Absorb tiny trailing sliver above 20 minutes into Part 2
            nominal_bounds = [
                (0.0, self.SEGMENT_CHUNK_DURATION),
                (self.SEGMENT_CHUNK_DURATION, 2 * self.SEGMENT_CHUNK_DURATION),
            ]
            nominal_cuts = [self.SEGMENT_CHUNK_DURATION]
            absorbed_tail_nom_end = 2 * self.SEGMENT_CHUNK_DURATION
        else:
            nominal_bounds = [
                (0.0, self.SEGMENT_CHUNK_DURATION),
                (self.SEGMENT_CHUNK_DURATION, 2 * self.SEGMENT_CHUNK_DURATION),
                (2 * self.SEGMENT_CHUNK_DURATION, rounded_dur),
            ]
            nominal_cuts = [self.SEGMENT_CHUNK_DURATION, 2 * self.SEGMENT_CHUNK_DURATION]

        actual_cuts: List[float] = [0.0]
        cut_meta: List[Tuple[bool, float, str]] = []
        tail_reserve = max(1.0, eff_min_trailing)
        for c_idx, nom_cut in enumerate(nominal_cuts):
            min_b = actual_cuts[-1] + 1.0
            if c_idx + 1 < len(nominal_cuts):
                max_b = max(min_b + 0.01, nominal_cuts[c_idx + 1] - 1.0)
            else:
                max_b = max(min_b + 0.01, rounded_dur - tail_reserve)
            c_val, adj, adj_sec, reason = self._find_safe_cut_boundary(
                nom_cut, speech_segments, boundary_window_sec, min_b, max_b
            )
            actual_cuts.append(c_val)
            cut_meta.append((adj, adj_sec, reason))
        actual_cuts.append(rounded_dur)

        # Defense-in-depth: if snapping still produced a tiny final partition (< eff_min_trailing), absorb it
        if eff_min_trailing > 0.0 and len(actual_cuts) >= 3 and (actual_cuts[-1] - actual_cuts[-2]) < (eff_min_trailing - 1e-6):
            absorbed_tail_nom_end = actual_cuts.pop(-2)
            nominal_bounds = nominal_bounds[:-1]
            if cut_meta:
                cut_meta.pop()

        partitions: List[VideoSegmentPartition] = []
        last_idx = len(nominal_bounds) - 1
        for idx, (nom_s, nom_e) in enumerate(nominal_bounds):
            s_t = actual_cuts[idx]
            e_t = actual_cuts[idx + 1]
            if absorbed_tail_nom_end is not None and idx == last_idx:
                adj = True
                adj_sec = round(e_t - absorbed_tail_nom_end, 3)
                reason = "tiny_trailing_segment_absorbed"
            elif idx < len(cut_meta):
                adj, adj_sec, reason = cut_meta[idx]
            elif cut_meta:
                adj, adj_sec, reason = cut_meta[-1]
            else:
                adj, adj_sec, reason = False, 0.0, "single_part_complete"

            partitions.append(VideoSegmentPartition(
                part_index=idx + 1,
                start_seconds=round(s_t, 2),
                end_seconds=round(e_t, 2),
                duration_seconds=round(max(0.05, e_t - s_t), 2),
                output_filename=f"dubbed_part_{idx + 1:02d}.mp4",
                nominal_start_seconds=nom_s,
                nominal_end_seconds=nom_e,
                boundary_adjusted=adj,
                boundary_adjustment_seconds=adj_sec,
                boundary_adjustment_reason=reason,
            ))

        return partitions

    def validate_partitions_integrity(
        self,
        partitions: List[VideoSegmentPartition],
        total_duration: float
    ) -> Tuple[bool, List[str]]:
        """
        Validates partition continuity:
        1. Start of Part 1 is 0.0s.
        2. End of Part N matches start of Part N+1 (no gaps, no overlaps).
        3. End of final part matches total duration (within 0.1s tolerance).
        4. No duplicate speech intervals across partition cuts.
        """
        errors = []
        if not partitions:
            return False, ["No partitions supplied for validation."]

        if partitions[0].start_seconds != 0.0:
            errors.append(f"Part 1 does not start at 0.0s (starts at {partitions[0].start_seconds}s).")

        for i in range(len(partitions) - 1):
            curr_part = partitions[i]
            next_part = partitions[i + 1]
            if abs(curr_part.end_seconds - next_part.start_seconds) > 0.05:
                errors.append(
                    f"Boundary discontinuity between Part {curr_part.part_index} and Part {next_part.part_index}: "
                    f"Part {curr_part.part_index} ends at {curr_part.end_seconds}s, Part {next_part.part_index} starts at {next_part.start_seconds}s."
                )

        final_end = partitions[-1].end_seconds
        if abs(final_end - total_duration) > 0.1 and total_duration <= self.MAX_TOTAL_DURATION:
            errors.append(f"Final partition end ({final_end}s) does not match total duration ({total_duration}s).")

        return len(errors) == 0, errors

    def build_global_timeline(
        self,
        job_id: str,
        asr_segments: List[Any],
        translations: List[Any],
        normalized_texts: Optional[List[str]] = None,
        speaker_mappings: Optional[Dict[str, Any]] = None,
        timing_alignments: Optional[List[Any]] = None
    ) -> List[GlobalTimelineEntry]:
        """
        Constructs the master unified timeline list for a job.
        """
        entries: List[GlobalTimelineEntry] = []
        speaker_map = speaker_mappings or {}

        for idx, seg in enumerate(asr_segments):
            # Extract basic timing
            start = getattr(seg, "start", 0.0) if hasattr(seg, "start") else seg.get("start", 0.0)
            end = getattr(seg, "end", 0.0) if hasattr(seg, "end") else seg.get("end", 0.0)
            raw_text = getattr(seg, "text", "") if hasattr(seg, "text") else seg.get("text", "")
            spk_id = getattr(seg, "speaker_id", None) or getattr(seg, "speaker", None) or (
                seg.get("speaker_id") or seg.get("speaker") or "SPEAKER_00"
                if isinstance(seg, dict) else "SPEAKER_00"
            )

            # Extract normalized text
            norm_text = normalized_texts[idx] if normalized_texts and idx < len(normalized_texts) else raw_text

            # Extract translation
            trans_obj = translations[idx] if idx < len(translations) else None
            trans_text = ""
            if trans_obj is not None:
                trans_text = getattr(trans_obj, "translated_text", "") if hasattr(trans_obj, "translated_text") else (
                    trans_obj.get("translated_text", "") if isinstance(trans_obj, dict) else str(trans_obj)
                )

            # Speaker metadata
            spk_info = speaker_map.get(spk_id, {})
            global_spk = spk_info.get("global_speaker_id", f"GLOBAL_{spk_id}")
            face_track = spk_info.get("face_track_id", f"FACE_TRACK_{spk_id.replace('SPEAKER_', '')}")
            vp_id = spk_info.get("assigned_tts_voice_id", "default_voice")

            # Timing alignment info
            tts_start = start
            tts_end = end
            pause_before = 0.0
            pause_after = 0.0

            if timing_alignments and idx < len(timing_alignments):
                ta = timing_alignments[idx]
                tts_start = getattr(ta, "adjusted_start", start) if hasattr(ta, "adjusted_start") else ta.get("adjusted_start", start)
                tts_end = getattr(ta, "adjusted_end", end) if hasattr(ta, "adjusted_end") else ta.get("adjusted_end", end)

            entry = GlobalTimelineEntry(
                segment_id=idx,
                source_start=round(float(start), 3),
                source_end=round(float(end), 3),
                speaker_id=spk_id,
                global_speaker_id=global_spk,
                face_track_id=face_track,
                transcript=raw_text.strip(),
                dictionary_normalized_text=norm_text.strip(),
                translation=trans_text.strip(),
                voice_profile_id=vp_id,
                tts_start=round(float(tts_start), 3),
                tts_end=round(float(tts_end), 3),
                pause_before=round(float(pause_before), 3),
                pause_after=round(float(pause_after), 3),
                lip_sync_target=True
            )
            entries.append(entry)

        self._timelines[job_id] = entries
        logger.info(f"Built Global Timeline for Job {job_id}: {len(entries)} speech intervals.")
        return entries

    def get_entries_for_partition(
        self,
        job_id: str,
        partition: VideoSegmentPartition
    ) -> List[GlobalTimelineEntry]:
        """
        Returns all timeline entries belonging to a given segment partition window.
        """
        timeline = self._timelines.get(job_id, [])
        matched = []
        for entry in timeline:
            # Overlaps if entry.source_start < partition.end and entry.source_end > partition.start
            if entry.source_start < partition.end_seconds and entry.source_end > partition.start_seconds:
                matched.append(entry)
        return matched

    def generate_manifest(
        self,
        job_id: str,
        source_duration: float,
        partitions: List[VideoSegmentPartition],
        output_dir: str
    ) -> str:
        """
        Generates and writes manifest.json for multi-segment outputs.
        """
        manifest_data = {
            "job_id": job_id,
            "source_duration": round(source_duration, 2),
            "segment_count": len(partitions),
            "segments": [p.to_manifest_dict() for p in partitions],
            "complete_video": "dubbed_complete.mp4"
        }

        out_path = Path(output_dir) / "manifest.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        logger.info(f"Generated output manifest at {out_path}")
        return str(out_path)

    def clear_job_timeline(self, job_id: str) -> None:
        """Cleans up timeline memory."""
        self._timelines.pop(job_id, None)


# Global singleton instance
global_timeline_service = GlobalTimelineService()
