"""
DubSync AI Text-to-Speech (TTS) Service (Module 5).
Coordinates speech synthesis for Hindi ('hi') and Kannada ('kn') behind a pluggable
TTS interface with private temporary storage, duration telemetry, and path obfuscation.
"""

import concurrent.futures
import os
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Union, Tuple, Callable

from config import BaseConfig
from models.speech import TTSSegmentInput, TTSSegmentResult, TTSBatchResult
from models.translation import TranslatedSegment
from models.transcript import TranscriptSegment
from services.tts.base import BaseTTSProvider
from services.tts.storage import TTSStorageManager
from services.tts.factory import TTSProviderFactory
from services.tts.exceptions import (
    TTSError,
    TTSLanguageError,
    TTSSynthesisError,
    TTSProviderError,
    TTSStorageError,
    TTSValidationError
)
from utils.logger import logger


class TTSService:
    """
    Module 5: Text-to-Speech (TTS) Service.

    Synthesizes natural target speech for Hindi ('hi') and Kannada ('kn').

    Key Architecture & Features:
    1. Provider-Agnostic Interface:
       Backing provider (gTTS, Azure, ElevenLabs, Google Cloud, Mock) is decoupled
       via BaseTTSProvider and TTSProviderFactory, allowing instant swap-out for
       commercial licensing compliance.
    2. Explicit Target Language Allow-List:
       Validates and normalizes Hindi ('hi') and Kannada ('kn'), rejecting arbitrary languages.
    3. Per-Segment Generation & Boundary Preservation:
       Processes segments individually, preserving segment_id, original text, start, and end.
    4. Accurate Audio Duration Measurement:
       Measures exact generated audio duration and logs drift relative to original timing.
    5. Private Processing Storage & Path Obfuscation:
       Audio files are stored in isolated private storage (temp/tts_storage/<session_id>/).
       Public representations (to_dict) expose opaque storage keys and audio IDs rather
       than raw local host filesystem paths.
    6. Robust Error Handling & Silence Fallback:
       Handles empty texts, network anomalies, and provider errors gracefully.
    7. Automated Session Cleanup:
       Provides session and batch cleanup routines.
    """

    SUPPORTED_TARGET_LANGUAGES = BaseTTSProvider.SUPPORTED_TARGET_LANGUAGES
    LANGUAGE_ALIASES = BaseTTSProvider.LANGUAGE_ALIASES

    def __init__(
        self,
        provider: Optional[BaseTTSProvider] = None,
        provider_type: Optional[str] = None,
        target_sample_rate: int = 16000,
        storage_manager: Optional[TTSStorageManager] = None,
        **kwargs
    ):
        """
        Initializes the TTS Service.

        Args:
            provider: Pre-instantiated BaseTTSProvider instance (optional).
            provider_type: Provider string ('gtts', 'azure', 'elevenlabs', 'google', 'mock').
            target_sample_rate: Target audio sample rate in Hz (default 16000).
            storage_manager: Optional custom TTSStorageManager instance.
            **kwargs: Extra arguments passed to the provider factory.
        """
        self.sample_rate = int(os.getenv("TTS_SAMPLE_RATE", target_sample_rate))
        self.storage = storage_manager or TTSStorageManager()

        if provider is not None:
            if not isinstance(provider, BaseTTSProvider):
                raise TypeError("Provided TTS provider must inherit from BaseTTSProvider.")
            self.provider = provider
        else:
            self.provider = TTSProviderFactory.create_provider(
                provider_type=provider_type,
                target_sample_rate=self.sample_rate,
                **kwargs
            )

        logger.info(
            f"TTSService initialized with provider='{self.provider.provider_name}' "
            f"(sample_rate={self.sample_rate}Hz, storage='{self.storage.base_dir}')"
        )

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @classmethod
    def validate_target_language(cls, target_lang: str) -> str:
        """
        Validates target language against explicit allow-list ('hi' or 'kn').
        """
        return BaseTTSProvider.validate_target_language(target_lang)

    def set_provider(self, provider_type_or_instance: Union[str, BaseTTSProvider], **kwargs) -> None:
        """
        Swaps the backing TTS provider at runtime.
        """
        if isinstance(provider_type_or_instance, BaseTTSProvider):
            self.provider = provider_type_or_instance
        else:
            self.provider = TTSProviderFactory.create_provider(
                provider_type=str(provider_type_or_instance),
                target_sample_rate=self.sample_rate,
                **kwargs
            )
        logger.info(f"Swapped TTS provider to: '{self.provider.provider_name}'")

    def synthesize_segment(
        self,
        segment: Union[Dict[str, Any], TTSSegmentInput, TranslatedSegment, TranscriptSegment],
        target_lang: str = "hi",
        session_id: Optional[str] = None,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> TTSSegmentResult:
        """
        Synthesizes speech for a single segment and stores it in private processing storage.

        Args:
            segment: Input segment data.
            target_lang: Target language code ('hi' or 'kn').
            session_id: Optional session identifier for storage isolation.
            slow: Flag for slower cadence.
            voice_config: Optional provider voice settings.

        Returns:
            TTSSegmentResult: Synthesized segment with duration, audio ID, opaque storage key,
                              and preserved boundaries.
        """
        canonical_lang = self.validate_target_language(target_lang)
        active_session = self.storage.create_session(session_id)

        # Standardize input segment representation
        if isinstance(segment, TTSSegmentInput):
            seg_id = segment.segment_id
            text = segment.text
            start = segment.start
            end = segment.end
            orig_text = segment.original_text
            seg_voice_cfg = segment.voice_config or voice_config
        elif isinstance(segment, TranslatedSegment):
            seg_id = segment.segment_id
            text = segment.translation
            start = segment.start
            end = segment.end
            orig_text = segment.english
            seg_voice_cfg = voice_config
        elif isinstance(segment, TranscriptSegment):
            seg_id = segment.segment_id
            text = segment.translated_text or segment.text
            start = segment.start
            end = segment.end
            orig_text = segment.text
            seg_voice_cfg = voice_config
        elif isinstance(segment, dict):
            if "segment_id" not in segment or segment.get("segment_id") is None:
                raise TTSValidationError("Missing required 'segment_id' in segment dictionary.")
            try:
                seg_id = int(segment["segment_id"])
            except (ValueError, TypeError) as e:
                raise TTSValidationError(f"Invalid 'segment_id' value in segment: {segment.get('segment_id')}") from e

            text = str(segment.get("translation") or segment.get("translated_text") or segment.get("text") or "").strip()
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", 0.0))
            orig_text = segment.get("english") or segment.get("original_text") or segment.get("text")
            seg_voice_cfg = segment.get("voice_config") or voice_config
            calc_target_duration = max(0.05, end - start) if (end > start) else float(segment.get("target_duration", 1.0))
            if seg_voice_cfg is None:
                seg_voice_cfg = {
                    "voice_id": segment.get("voice_id"),
                    "speaker_id": segment.get("speaker_id", "SPEAKER_00"),
                    "target_duration": calc_target_duration,
                    "emotion": segment.get("emotion")
                }
            elif isinstance(seg_voice_cfg, dict):
                if "target_duration" not in seg_voice_cfg or seg_voice_cfg["target_duration"] is None:
                    seg_voice_cfg["target_duration"] = calc_target_duration
                if "speaker_id" not in seg_voice_cfg and "speaker_id" in segment:
                    seg_voice_cfg["speaker_id"] = segment.get("speaker_id")
                if "emotion" not in seg_voice_cfg and "emotion" in segment:
                    seg_voice_cfg["emotion"] = segment.get("emotion")
                if "voice_id" not in seg_voice_cfg and "voice_id" in segment:
                    seg_voice_cfg["voice_id"] = segment.get("voice_id")
        else:
            raise TTSValidationError(
                f"Unsupported segment type: {type(segment).__name__}. "
                f"Expected dict, TTSSegmentInput, or TranslatedSegment with segment_id."
            )

        # Allocate private storage with opaque identifiers
        audio_id, storage_key, internal_path = self.storage.allocate_audio_path(
            session_id=active_session,
            segment_id=seg_id,
            target_lang=canonical_lang,
            ext=".wav"
        )

        try:
            # Perform speech synthesis through the configured provider
            meta = self.provider.synthesize(
                text=text,
                target_lang=canonical_lang,
                output_path=str(internal_path),
                slow=slow,
                voice_config=seg_voice_cfg
            )

            dur_val = float(meta.get("duration", 0.0) or 0.0)
            provider_status = str(meta.get("status", "completed")).lower()
            provider_ok = meta.get("success", True)
            has_text = bool(text and text.strip())

            if (
                not provider_ok
                or provider_status == "failed"
                or (
                    has_text
                    and (
                        not internal_path.exists()
                        or internal_path.stat().st_size <= 44
                        or dur_val <= 0.0
                    )
                )
            ):
                if has_text and internal_path.exists():
                    try:
                        internal_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                err_detail = meta.get("error") or f"TTS provider '{self.provider.provider_name}' returned empty or failed audio."
                logger.error(f"TTS failure for segment {seg_id}: {err_detail}")
                return TTSSegmentResult(
                    segment_id=seg_id,
                    text=text,
                    target_language=canonical_lang,
                    duration=0.0,
                    audio_id=audio_id,
                    storage_key=storage_key,
                    audio_format="wav",
                    sample_rate=self.sample_rate,
                    channels=1,
                    status="failed",
                    start=start,
                    end=end,
                    original_text=orig_text,
                    error_message=str(err_detail),
                    internal_path=None,
                    synthesized_chunk_path=None
                )

            result = TTSSegmentResult(
                segment_id=seg_id,
                text=text,
                target_language=canonical_lang,
                duration=dur_val,
                audio_id=audio_id,
                storage_key=storage_key,
                audio_format=meta.get("audio_format", "wav"),
                sample_rate=int(meta.get("sample_rate", self.sample_rate)),
                channels=int(meta.get("channels", 1)),
                status=meta.get("status", "completed"),
                start=start,
                end=end,
                original_text=orig_text,
                internal_path=str(internal_path),
                synthesized_chunk_path=str(internal_path),  # Internal helper for orchestrator
                metadata=dict(meta) if isinstance(meta, dict) else {},
            )

            return result

        except Exception as e:
            logger.exception(f"Failed to synthesize segment {seg_id} for text '{text[:30]}...': {e}")
            if internal_path.exists():
                try:
                    internal_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if not text or not text.strip():
                meta = self.provider.generate_silence(str(internal_path), duration=max(1.0, end - start))
                return TTSSegmentResult(
                    segment_id=seg_id,
                    text=text,
                    target_language=canonical_lang,
                    duration=float(meta.get("duration", 1.0)),
                    audio_id=audio_id,
                    storage_key=storage_key,
                    audio_format="wav",
                    sample_rate=self.sample_rate,
                    channels=1,
                    status="fallback_silence",
                    start=start,
                    end=end,
                    original_text=orig_text,
                    error_message=str(e),
                    internal_path=str(internal_path),
                    synthesized_chunk_path=str(internal_path)
                )
            return TTSSegmentResult(
                segment_id=seg_id,
                text=text,
                target_language=canonical_lang,
                duration=0.0,
                audio_id=audio_id,
                storage_key=storage_key,
                audio_format="wav",
                sample_rate=self.sample_rate,
                channels=1,
                status="failed",
                start=start,
                end=end,
                original_text=orig_text,
                error_message=str(e),
                internal_path=None,
                synthesized_chunk_path=None
            )

    def synthesize_segments(
        self,
        segments: List[Union[Dict[str, Any], TTSSegmentInput, TranslatedSegment, TranscriptSegment]],
        target_lang: str = "hi",
        session_id: Optional[str] = None,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None,
        output_json_path: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, TTSSegmentResult], None]] = None
    ) -> TTSBatchResult:
        """
        Synthesizes a list of translated speech segments into individual audio chunks.

        Preserves segment IDs, records generated duration per segment, and stores audio
        in private processing storage without exposing host filesystem paths.

        Args:
            segments: List of input segments (dicts, TranslatedSegments, etc.).
            target_lang: Target language code ('hi' or 'kn').
            session_id: Optional session identifier for storage grouping.
            slow: Flag for slower speech rate.
            voice_config: Optional provider voice parameters.
            output_json_path: Optional path to save batch metadata JSON.

        Returns:
            TTSBatchResult: Structured batch summary containing segment audio records.
        """
        canonical_lang = self.validate_target_language(target_lang)
        lang_info = self.SUPPORTED_TARGET_LANGUAGES[canonical_lang]
        lang_name = lang_info["name"]

        active_session = self.storage.create_session(session_id)
        t_start = time.time()

        logger.info(
            f"Synthesizing {len(segments)} speech segments to [{lang_name} ('{canonical_lang}')] "
            f"using provider '{self.provider.provider_name}' (session='{active_session}')..."
        )

        synthesized_segments: List[TTSSegmentResult] = []
        total_audio_duration = 0.0

        tts_concurrency = max(1, min(6, int(os.getenv("TTS_CONCURRENCY", str(getattr(BaseConfig, "TTS_CONCURRENCY", 4))))))
        supports_parallel = (
            len(segments) > 1
            and tts_concurrency > 1
            and self.provider.provider_name in ("indic_tts", "edge_tts", "gtts")
        )

        total_segments = len(segments)
        log_interval = 10 if total_segments >= 20 else max(1, total_segments // 4)

        def _notify_progress(done_count: int, seg_res: TTSSegmentResult) -> None:
            if done_count == 1 or done_count == total_segments or (done_count % log_interval == 0):
                elapsed_s = time.time() - t_start
                pct = (done_count / float(max(1, total_segments))) * 100.0
                logger.info(
                    f"[TTS_PROGRESS] session='{active_session}' provider='{self.provider.provider_name}' "
                    f"{done_count}/{total_segments} ({pct:.1f}%) elapsed={elapsed_s:.1f}s"
                )
            if progress_callback is not None:
                try:
                    progress_callback(done_count, total_segments, seg_res)
                except Exception as cb_err:
                    logger.debug(f"[TTS_PROGRESS] Non-fatal progress callback error: {cb_err}")

        if supports_parallel:
            max_workers = min(tts_concurrency, len(segments))
            logger.info(
                f"[TTS_PARALLEL] Dispatching {len(segments)} cloud TTS segments across "
                f"{max_workers} bounded workers (cloud I/O + CPU DSP)."
            )
            results_by_idx: Dict[int, TTSSegmentResult] = {}
            completed_count = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {
                    pool.submit(
                        self.synthesize_segment,
                        seg,
                        canonical_lang,
                        active_session,
                        slow,
                        voice_config,
                    ): idx
                    for idx, seg in enumerate(segments)
                }
                for fut in concurrent.futures.as_completed(future_map):
                    idx = future_map[fut]
                    seg_res = fut.result()
                    results_by_idx[idx] = seg_res
                    completed_count += 1
                    _notify_progress(completed_count, seg_res)
            synthesized_segments = [results_by_idx[i] for i in range(len(segments))]
            total_audio_duration = sum(r.duration for r in synthesized_segments)
        else:
            for idx, seg in enumerate(segments):
                res = self.synthesize_segment(
                    segment=seg,
                    target_lang=canonical_lang,
                    session_id=active_session,
                    slow=slow,
                    voice_config=voice_config
                )
                synthesized_segments.append(res)
                total_audio_duration += res.duration
                _notify_progress(idx + 1, res)

        wall_time = time.time() - t_start
        logger.info(
            f"Successfully synthesized {len(synthesized_segments)} segments for [{lang_name}] "
            f"in {wall_time:.2f}s (Total audio: {total_audio_duration:.2f}s)."
        )

        batch_result = TTSBatchResult(
            session_id=active_session,
            target_language=canonical_lang,
            target_language_name=lang_name,
            provider_name=self.provider.provider_name,
            total_duration=round(total_audio_duration, 3),
            processing_time=round(wall_time, 3),
            segment_count=len(synthesized_segments),
            segments=synthesized_segments,
            storage_scope="private"
        )

        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            batch_result.save_json(output_json_path, include_internal=False)
            logger.info(f"Saved TTS batch metadata JSON -> '{output_json_path}'")

        return batch_result

    def synthesize_text(
        self,
        text: str,
        target_lang: str = "hi",
        session_id: Optional[str] = None,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> TTSSegmentResult:
        """
        Synthesizes a single string of translated text into speech.
        """
        return self.synthesize_segment(
            segment={"segment_id": 1, "text": text},
            target_lang=target_lang,
            session_id=session_id,
            slow=slow,
            voice_config=voice_config
        )

    def synthesize(
        self,
        text: str,
        target_lang: str,
        output_wav_path: Optional[str] = None,
        slow: bool = False,
        voice_config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Synthesizes speech in target language directly to the specified WAV destination.
        Maintains full backward compatibility with existing pipeline components.

        Args:
            text: Translated text string.
            target_lang: 'hi' or 'kn'.
            output_wav_path: Optional destination path for WAV. If omitted, allocates in storage.
            slow: Speed flag.
            voice_config: Optional voice configuration.

        Returns:
            str: Resolved internal path to the generated 16kHz mono WAV audio file.
        """
        canonical_lang = self.validate_target_language(target_lang)

        if not output_wav_path:
            session_id = self.storage.create_session()
            _, _, internal_path = self.storage.allocate_audio_path(
                session_id=session_id,
                segment_id=1,
                target_lang=canonical_lang,
                ext=".wav"
            )
            dest_path = str(internal_path)
        else:
            dest_path = str(output_wav_path)
            Path(dest_path).parent.mkdir(parents=True, exist_ok=True)

        if not text or not text.strip():
            logger.warning(f"Empty text for TTS synthesis [{canonical_lang}]. Generating silence.")
            self.provider.generate_silence(dest_path, duration=1.0)
            return dest_path

        meta = self.provider.synthesize(
            text=text.strip(),
            target_lang=canonical_lang,
            output_path=dest_path,
            slow=slow,
            voice_config=voice_config
        )
        dest_p = Path(dest_path)
        if (
            meta.get("success") is False
            or str(meta.get("status", "")).lower() == "failed"
            or not dest_p.exists()
            or dest_p.stat().st_size <= 44
        ):
            if dest_p.exists():
                try:
                    dest_p.unlink(missing_ok=True)
                except Exception:
                    pass
            raise TTSSynthesisError(meta.get("error") or "TTS synthesis produced an empty or failed WAV output.")

        return dest_path

    def cleanup(self, session_id: Optional[str] = None) -> None:
        """
        Cleans up temporary private processing storage files.
        """
        if session_id:
            self.storage.cleanup_session(session_id)
        else:
            self.storage.cleanup_all()

    def resolve_audio_path(self, storage_key: str) -> Path:
        """
        Internal resolver for pipeline downstream components (e.g. TimingAligner).
        """
        return self.storage.resolve_internal_path(storage_key)
