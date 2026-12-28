import os
import json
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from models.transcript import TranscriptSegment, WordTimestamp, TranscriptionResult
from services.device_manager import device_manager
from utils.logger import logger

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
    try:
        from faster_whisper import BatchedInferencePipeline
        BATCHED_PIPELINE_AVAILABLE = True
    except ImportError:
        BatchedInferencePipeline = None
        BATCHED_PIPELINE_AVAILABLE = False
except ImportError:
    WhisperModel = None
    BatchedInferencePipeline = None
    FASTER_WHISPER_AVAILABLE = False
    BATCHED_PIPELINE_AVAILABLE = False


class ASRError(Exception):
    """Base exception for Automatic Speech Recognition errors."""
    pass


class AudioFileNotFoundError(ASRError):
    """Raised when the target audio file does not exist."""
    pass


class NonEnglishAudioError(ASRError):
    """Raised when input audio is detected as non-English language."""
    def __init__(self, detected_language: str, probability: float):
        self.detected_language = detected_language
        self.probability = probability
        super().__init__(
            f"Non-English speech detected ('{detected_language}' with {probability*100:.1f}% confidence). "
            f"DubSync AI currently requires English source audio (supporting all global English accents)."
        )


class ASRService:
    """
    Module 2: Speech Recognition (ASR) Engine using Faster-Whisper.
    
    Accepts 16kHz mono WAV audio tracks, detects the source language, verifies English
    content (supporting American, British, and Indian English varieties without penalty),
    extracts high-precision segment-level and word-level timestamps, and outputs
    structured JSON transcripts.
    """

    ACCENT_PROMPTS = {
        "indian": "Clear Indian English pronunciation, Indian names, technical terminology, and colloquial vocabulary with accurate punctuation.",
        "british": "Received Pronunciation and British English vocabulary, idioms, and contractions with clear enunciation and accurate punctuation.",
        "american": "General American English pronunciation, colloquialisms, idioms, and contractions with accurate punctuation.",
        "universal": "Clear multi-accent English speech recognition covering American, British, and Indian English accents, including technical terms, names, idioms, contractions, and conversational dialogue with precise punctuation.",
        "auto": "Clear multi-accent English speech recognition covering American, British, and Indian English accents, including technical terms, names, idioms, contractions, and conversational dialogue with precise punctuation."
    }

    SUPPORTED_ENGLISH_VARIETIES = {"en", "english"}

    _MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}
    _CACHE_LOCK = threading.Lock()

    def __init__(
        self,
        model_size: str = "base",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        beam_size: Optional[int] = None,
        batch_size: Optional[int] = None,
        use_batched: Optional[bool] = None,
    ):
        from services.device_manager import device_manager
        device_manager.ensure_cuda_dll_paths()
        self.model_size = os.getenv("WHISPER_MODEL_SIZE", model_size)

        # GPU-first execution preference
        if device:
            self.device = str(device)
        else:
            dev_obj = device_manager.get_device()
            self.device = dev_obj.type if hasattr(dev_obj, "type") else str(dev_obj)

        if compute_type:
            self.compute_type = compute_type
        else:
            self.compute_type = "float16" if self.device == "cuda" else "int8"

        self.beam_size = max(1, int(beam_size if beam_size is not None else os.getenv("WHISPER_BEAM_SIZE", "5")))
        self.batch_size = max(1, int(batch_size if batch_size is not None else os.getenv("WHISPER_BATCH_SIZE", "16")))
        if use_batched is not None:
            self.use_batched = bool(use_batched)
        else:
            self.use_batched = (os.getenv("WHISPER_USE_BATCHED", "true").lower() == "true")

        self._model: Optional[Any] = None

    def _get_model(self) -> Any:
        """Lazy-loads and reuses Faster-Whisper model from thread-safe cache."""
        if self._model is not None:
            return self._model

        if not FASTER_WHISPER_AVAILABLE:
            raise ASRError("faster-whisper library is not installed in the environment.")

        cache_key = (self.model_size, self.device, self.compute_type)
        with self._CACHE_LOCK:
            cached = self._MODEL_CACHE.get(cache_key)
            if cached is not None:
                self._model = cached
                logger.info(
                    f"Reusing cached Faster-Whisper model '{self.model_size}' "
                    f"(device={self.device}, compute_type={self.compute_type})."
                )
                return self._model

            logger.info(
                f"Loading Faster-Whisper model '{self.model_size}' "
                f"(device={self.device}, compute_type={self.compute_type})..."
            )
            cpu_threads = min(8, max(4, os.cpu_count() or 4))
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=cpu_threads
                )
                self._MODEL_CACHE[cache_key] = self._model
                logger.info("Faster-Whisper model initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Faster-Whisper model: {e}")
                # Fallback to float32 (or CPU int8 if CUDA CTranslate2 fails)
                if self.compute_type != "float32":
                    logger.warning("Attempting fallback to float32 compute type...")
                    self.compute_type = "float32"
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type="float32",
                        cpu_threads=cpu_threads
                    )
                    self._MODEL_CACHE[(self.model_size, self.device, "float32")] = self._model
                elif self.device == "cuda":
                    logger.warning("CUDA Whisper initialization failed; falling back to CPU int8...")
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=cpu_threads
                    )
                    self._MODEL_CACHE[(self.model_size, "cpu", "int8")] = self._model
                else:
                    raise ASRError(f"Could not load Whisper model: {e}")

        return self._model

    def unload_model(self, force: bool = False) -> None:
        """
        Releases instance reference to Faster-Whisper model.
        Keeps base model warm in _MODEL_CACHE when WHISPER_KEEP_WARM=true and free VRAM >= 1500 MB;
        otherwise evicts from GPU VRAM and runs CUDA cache cleanup.
        """
        keep_warm = (os.getenv("WHISPER_KEEP_WARM", "true").lower() == "true")
        free_vram_mb = device_manager.get_free_vram_mb() if self.device == "cuda" else 9999.0
        cache_key = (self.model_size, self.device, self.compute_type)

        if self._model is not None or cache_key in self._MODEL_CACHE:
            self._model = None
            if not force and keep_warm and (self.device != "cuda" or free_vram_mb >= 1500.0):
                logger.info(
                    f"[ASR_CACHE] Keeping Faster-Whisper '{self.model_size}' warm for reuse "
                    f"(free_vram={free_vram_mb:.1f}MB)."
                )
                return
            with self._CACHE_LOCK:
                self._MODEL_CACHE.pop(cache_key, None)
            device_manager.clear_memory("ASRService.unload_model")
            logger.info("Faster-Whisper ASR model unloaded from active memory.")

    @staticmethod
    def _split_long_segment_by_words(
        raw_seg: Any,
        max_segment_sec: float = 8.0,
        min_pause_sec: float = 0.35,
        min_chunk_sec: float = 1.2,
    ) -> List[Tuple[float, float, str, List[WordTimestamp]]]:
        """
        Splits long batched VAD segments (> max_segment_sec) at sentence endings or
        inter-word pauses using exact Faster-Whisper word timestamps so translation,
        parallel TTS, and timing alignment receive natural phrase boundaries.
        """
        text_clean = (getattr(raw_seg, "text", "") or "").strip()
        if not text_clean:
            return []

        raw_start = max(0.0, round(float(raw_seg.start), 2))
        raw_end = max(raw_start + 0.1, round(float(raw_seg.end), 2))
        raw_words = list(getattr(raw_seg, "words", None) or [])

        words_data: List[WordTimestamp] = [
            WordTimestamp(
                word=w.word.strip(),
                start=round(float(w.start), 2),
                end=round(float(w.end), 2),
                probability=round(float(getattr(w, "probability", 1.0)), 3)
            )
            for w in raw_words
            if (getattr(w, "word", "") or "").strip()
        ]

        if (raw_end - raw_start) <= max_segment_sec or len(words_data) < 6:
            return [(raw_start, raw_end, text_clean, words_data)]

        chunks: List[Tuple[float, float, str, List[WordTimestamp]]] = []
        cur_words: List[WordTimestamp] = []

        for idx, wt in enumerate(words_data):
            cur_words.append(wt)
            cur_dur = wt.end - cur_words[0].start
            next_gap = (words_data[idx + 1].start - wt.end) if (idx + 1) < len(words_data) else 0.0
            is_sentence_end = wt.word.endswith((".", "?", "!"))
            is_clause_pause = (next_gap >= min_pause_sec) or (cur_dur >= max_segment_sec and wt.word.endswith((",", ";")))

            should_split = (
                (is_sentence_end and cur_dur >= min_chunk_sec)
                or (is_clause_pause and cur_dur >= min_chunk_sec)
                or (cur_dur >= max_segment_sec + 2.0)
            )
            remaining_words = len(words_data) - (idx + 1)
            if should_split and remaining_words >= 3:
                c_start = max(0.0, round(cur_words[0].start, 2))
                if chunks and c_start < chunks[-1][1]:
                    c_start = chunks[-1][1]
                c_end = max(c_start + 0.1, round(cur_words[-1].end, 2))
                c_text = " ".join(w.word for w in cur_words).strip()
                chunks.append((c_start, c_end, c_text, cur_words))
                cur_words = []

        if cur_words:
            c_start = max(0.0, round(cur_words[0].start, 2))
            if chunks and c_start < chunks[-1][1]:
                c_start = chunks[-1][1]
            c_end = max(c_start + 0.1, round(cur_words[-1].end, 2))
            c_text = " ".join(w.word for w in cur_words).strip()
            if chunks and (c_end - c_start) < 0.15:
                prev_s, prev_e, prev_txt, prev_ws = chunks[-1]
                merged_words = list(prev_ws) + list(cur_words)
                chunks[-1] = (prev_s, max(prev_e, c_end), f"{prev_txt} {c_text}".strip(), merged_words)
            else:
                chunks.append((c_start, c_end, c_text, cur_words))

        return chunks or [(raw_start, raw_end, text_clean, words_data)]

    def detect_language(self, audio_path: str) -> Tuple[str, float]:
        """
        Probes the audio file to detect the primary spoken language and confidence.
        
        Returns:
            Tuple[str, float]: (language_code, confidence_probability)
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file not found: {audio_path}")

        model = self._get_model()
        try:
            # Probe first 30 seconds for language detection
            _, info = model.transcribe(
                audio_path,
                beam_size=1,
                vad_filter=True,
                without_timestamps=True
            )
            logger.info(f"Language detection for '{audio_path}': {info.language} ({info.language_probability*100:.1f}%)")
            return info.language, float(info.language_probability)
        except Exception as e:
            logger.warning(f"Language probe warning for '{audio_path}': {e}")
            return "en", 1.0

    def estimate_accent_metadata(self, audio_path: str) -> Dict[str, Any]:
        """
        Extracts non-blocking acoustic and linguistic metadata describing the spoken English variety.
        Never blocks or rejects valid English audio.
        """
        try:
            lang, prob = self.detect_language(audio_path)
            return {
                "detected_language": lang,
                "language_confidence": round(float(prob), 3),
                "supported_accents": ["american", "british", "indian", "universal"],
                "inferred_accent": "universal",
                "accent_handling": "automatic_multi_accent",
                "status": "success"
            }
        except Exception as e:
            logger.warning(f"Accent metadata estimation fallback: {e}")
            return {
                "detected_language": "en",
                "language_confidence": 1.0,
                "supported_accents": ["american", "british", "indian", "universal"],
                "inferred_accent": "universal",
                "accent_handling": "automatic_multi_accent",
                "status": "fallback"
            }

    def transcribe(
        self,
        audio_path: str,
        accent: str = "universal",
        output_json_path: Optional[str] = None,
        enforce_english: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Transcribes the 16kHz mono WAV audio to timestamped speech segments.

        Args:
            audio_path: Path to the 16kHz mono WAV file.
            accent: Spoken English variety ('indian', 'british', 'american', 'universal').
            output_json_path: Optional path to save structured transcript JSON.
            enforce_english: If True, raises NonEnglishAudioError on non-English speech.

        Returns:
            List[Dict[str, Any]]: Standard segment dictionaries containing:
                [
                    {
                        "segment_id": 1,
                        "start": 0.00,
                        "end": 2.80,
                        "text": "Welcome everyone."
                    }
                ]
        """
        result = self.transcribe_full(
            audio_path=audio_path,
            accent=accent,
            output_json_path=output_json_path,
            enforce_english=enforce_english
        )
        return result.to_segments_list()

    @staticmethod
    def _load_audio_waveform(audio_path: str, target_sr: int = 16000):
        """
        Decodes audio to a contiguous 1D float32 mono numpy array at target_sr.
        Bypasses faster_whisper.audio.decode_audio's incompatible PyAV >=19
        `av.open(..., metadata_errors="ignore")` call and avoids redundant demuxing.
        """
        import numpy as np

        audio = None
        sr = 0
        try:
            import soundfile as sf
            data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
            if data.size == 0:
                raise ASRError(f"Audio file contains no decodable samples: {audio_path}")
            audio = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
        except ASRError:
            raise
        except Exception as sf_err:
            logger.debug(f"soundfile decode fallback for '{audio_path}': {sf_err}")
            try:
                import wave
                with wave.open(audio_path, "rb") as wf:
                    sr = wf.getframerate()
                    channels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                if not raw:
                    raise ASRError(f"Audio file contains no decodable samples: {audio_path}")
                if sampwidth == 2:
                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                elif sampwidth == 4:
                    samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
                elif sampwidth == 1:
                    samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
                else:
                    raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
                if channels > 1:
                    samples = samples.reshape(-1, channels).mean(axis=1)
                audio = samples
            except ASRError:
                raise
            except Exception as wav_err:
                logger.debug(f"wave decode fallback for '{audio_path}': {wav_err}")
                import librosa
                audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)

        if audio is None or audio.size == 0:
            raise ASRError(f"Audio file contains no decodable samples: {audio_path}")

        if sr and sr != target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

        return np.ascontiguousarray(audio, dtype=np.float32)

    def transcribe_full(
        self,
        audio_path: str,
        accent: str = "universal",
        output_json_path: Optional[str] = None,
        enforce_english: bool = True
    ) -> TranscriptionResult:
        """
        Full transcription executing Faster-Whisper, returning rich TranscriptionResult object.
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file does not exist: {audio_path}")

        if os.path.getsize(audio_path) == 0:
            raise ASRError(f"Audio file is empty (0 bytes): {audio_path}")

        accent_key = accent.lower().strip()
        initial_prompt = self.ACCENT_PROMPTS.get(accent_key, self.ACCENT_PROMPTS["universal"])
        logger.info(f"Transcribing '{audio_path}' with accent guidance: '{accent_key}'")

        model = self._get_model()

        # Probe WAV duration in <1ms to use fast sequential Whisper on short clips (<60s)
        # and BatchedInferencePipeline on long videos (>=60s) without VAD overhead on short clips.
        probe_duration_sec = 0.0
        try:
            import wave
            with wave.open(audio_path, "rb") as wf:
                fr = wf.getframerate()
                if fr > 0:
                    probe_duration_sec = wf.getnframes() / float(fr)
        except Exception:
            try:
                import soundfile as sf
                probe_duration_sec = float(sf.info(audio_path).duration)
            except Exception:
                probe_duration_sec = 0.0

        use_batched_now = (
            self.use_batched
            and self.device == "cuda"
            and BATCHED_PIPELINE_AVAILABLE
            and BatchedInferencePipeline is not None
            and (probe_duration_sec <= 0.0 or probe_duration_sec >= 60.0)
        )

        audio_input = self._load_audio_waveform(audio_path, target_sr=16000)

        try:
            if use_batched_now:
                try:
                    batched_pipeline = BatchedInferencePipeline(model=model)
                    segments_generator, info = batched_pipeline.transcribe(
                        audio_input,
                        language="en",
                        beam_size=self.beam_size,
                        batch_size=self.batch_size,
                        word_timestamps=True,
                        initial_prompt=initial_prompt,
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
                    )
                except Exception as batch_err:
                    logger.warning(f"Batched Faster-Whisper fallback to sequential decode: {batch_err}")
                    segments_generator, info = model.transcribe(
                        audio_input,
                        language="en",
                        beam_size=self.beam_size,
                        word_timestamps=True,
                        initial_prompt=initial_prompt,
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
                    )
            else:
                segments_generator, info = model.transcribe(
                    audio_input,
                    language="en",
                    beam_size=self.beam_size,
                    word_timestamps=True,
                    initial_prompt=initial_prompt,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
                )

            # Language validation
            detected_lang = (info.language or "en").lower()
            detected_prob = float(info.language_probability or 1.0)
            logger.info(f"Detected audio language: '{detected_lang}' (confidence: {detected_prob*100:.1f}%)")

            if enforce_english and detected_lang not in self.SUPPORTED_ENGLISH_VARIETIES and detected_prob > 0.70:
                logger.error(f"Rejected non-English audio track: {detected_lang} ({detected_prob})")
                raise NonEnglishAudioError(detected_lang, detected_prob)

            parsed_segments: List[TranscriptSegment] = []
            segment_counter = 1

            for raw_seg in segments_generator:
                for start_sec, end_sec, text_clean, words_data in self._split_long_segment_by_words(raw_seg):
                    parsed_segments.append(TranscriptSegment(
                        segment_id=segment_counter,
                        start=start_sec,
                        end=end_sec,
                        text=text_clean,
                        words=words_data
                    ))
                    segment_counter += 1

            # Fallback if no speech was detected in audio
            if not parsed_segments:
                logger.warning(f"No speech detected in '{audio_path}'. Providing baseline segment.")
                parsed_segments.append(TranscriptSegment(
                    segment_id=1,
                    start=0.0,
                    end=round(float(info.duration or 3.0), 2),
                    text="No audible speech detected in video audio track.",
                    words=[]
                ))

            result = TranscriptionResult(
                language=detected_lang,
                language_probability=detected_prob,
                duration=float(info.duration or 0.0),
                segments=parsed_segments,
                accent=accent_key
            )

            # Optionally save structured JSON transcript to disk
            if output_json_path:
                Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
                result.save_json(output_json_path)
                logger.info(f"Saved structured transcript JSON -> '{output_json_path}'")

            logger.info(f"Transcribed {len(parsed_segments)} segments successfully.")
            return result

        except NonEnglishAudioError:
            raise
        except Exception as e:
            logger.exception(f"Faster-Whisper transcription failed on '{audio_path}': {e}")
            raise ASRError(f"Speech recognition failed: {str(e)}")

    def transcribe_stream(
        self,
        audio_path: str,
        accent: str = "universal",
        enforce_english: bool = True
    ):
        """
        Yields TranscriptSegment objects one-by-one as soon as Faster-Whisper decodes them.
        Does NOT block or wait for the entire audio transcript before yielding the first segment.

        Yields:
            TranscriptSegment: Timestamped transcribed speech segment.
        """
        if not os.path.isfile(audio_path):
            raise AudioFileNotFoundError(f"Audio file does not exist: {audio_path}")

        if os.path.getsize(audio_path) == 0:
            raise ASRError(f"Audio file is empty (0 bytes): {audio_path}")

        accent_key = accent.lower().strip()
        initial_prompt = self.ACCENT_PROMPTS.get(accent_key, self.ACCENT_PROMPTS["universal"])
        logger.info(f"Streaming transcription for '{audio_path}' (accent: '{accent_key}')")

        model = self._get_model()
        audio_input = self._load_audio_waveform(audio_path, target_sr=16000)

        try:
            segments_generator, info = model.transcribe(
                audio_input,
                language="en",
                beam_size=5,
                word_timestamps=True,
                initial_prompt=initial_prompt,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=250, speech_pad_ms=100)
            )

            # Language validation
            detected_lang = (info.language or "en").lower()
            detected_prob = float(info.language_probability or 1.0)
            if enforce_english and detected_lang not in self.SUPPORTED_ENGLISH_VARIETIES and detected_prob > 0.70:
                logger.error(f"Rejected non-English audio track: {detected_lang} ({detected_prob})")
                raise NonEnglishAudioError(detected_lang, detected_prob)

            segment_counter = 1
            has_yielded = False

            for raw_seg in segments_generator:
                text_clean = raw_seg.text.strip()
                if not text_clean:
                    continue

                words_data: List[WordTimestamp] = []
                if raw_seg.words:
                    for w in raw_seg.words:
                        words_data.append(WordTimestamp(
                            word=w.word.strip(),
                            start=round(float(w.start), 2),
                            end=round(float(w.end), 2),
                            probability=round(float(getattr(w, "probability", 1.0)), 3)
                        ))

                start_sec = max(0.0, round(float(raw_seg.start), 2))
                end_sec = max(start_sec + 0.1, round(float(raw_seg.end), 2))

                seg_obj = TranscriptSegment(
                    segment_id=segment_counter,
                    start=start_sec,
                    end=end_sec,
                    text=text_clean,
                    words=words_data
                )
                segment_counter += 1
                has_yielded = True
                yield seg_obj

            if not has_yielded:
                logger.warning(f"No speech detected in stream for '{audio_path}'. Providing baseline segment.")
                yield TranscriptSegment(
                    segment_id=1,
                    start=0.0,
                    end=round(float(info.duration or 3.0), 2),
                    text="No audible speech detected in video audio track.",
                    words=[]
                )

        except NonEnglishAudioError:
            raise
        except Exception as e:
            logger.exception(f"Faster-Whisper stream transcription failed on '{audio_path}': {e}")
            raise ASRError(f"Speech recognition stream failed: {str(e)}")

