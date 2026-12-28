import os
import re
import sys
import time
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from config import BaseConfig
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment
from services.device_manager import device_manager
from utils.logger import logger


class TranslationError(Exception):
    """Base exception for Translation Service errors."""
    pass


class InvalidTargetLanguageError(TranslationError, ValueError):
    """Raised when an unsupported or arbitrary target language is requested."""
    pass


class TranslationModelLoadError(TranslationError):
    """Raised when the NLLB model or tokenizer fails to load."""
    pass


class TranslationExecutionError(TranslationError):
    """Raised when text translation inference fails."""
    pass


class TranslatorService:
    """
    Module 4: Text Translation (NMT) Service using Meta's NLLB-200.

    Translates English transcripts into natural Hindi ('hi') and Kannada ('kn') while
    preserving exact segment boundaries, segment IDs, and the original English text.

    Key Features:
    - Explicit target language allow-list (Hindi: 'hi' -> 'hin_Deva', Kannada: 'kn' -> 'kan_Knda').
    - Strict rejection of arbitrary / unsupported languages.
    - Reusable, cached model loading across requests and batches.
    - Configurable model, device, and beam search generation parameters.
    - Graceful fallback for CPU-only environments.
    - Segment timestamp and ID preservation with bilingual text storage.
    - Robust error logging and telemetry.
    """

    SUPPORTED_TARGET_LANGUAGES: Dict[str, Dict[str, str]] = {
        "hi": {
            "nllb_code": "hin_Deva",
            "name": "Hindi",
            "script": "Devanagari"
        },
        "kn": {
            "nllb_code": "kan_Knda",
            "name": "Kannada",
            "script": "Kannada"
        }
    }

    # Language aliases mapping common identifiers to canonical codes
    LANGUAGE_ALIASES: Dict[str, str] = {
        "hi": "hi",
        "hin": "hi",
        "hindi": "hi",
        "hin_deva": "hi",
        "kn": "kn",
        "kan": "kn",
        "kannada": "kn",
        "kan_knda": "kn"
    }

    SOURCE_LANGUAGE = "en"
    SOURCE_NLLB_CODE = "eng_Latn"

    # Global model & tokenizer cache for reusability across instances
    _MODEL_CACHE: Dict[str, Tuple[Any, Any]] = {}
    _CACHE_LOCK = threading.Lock()

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        src_lang: str = "eng_Latn",
        max_length: int = 256,
        num_beams: int = 2,
        batch_size: int = 8
    ):
        """
        Initializes the Translation Service with configurable parameters.

        Args:
            model_name: HuggingFace model identifier (defaults to config or NLLB-200 distilled 600M).
            device: Computing device ('cpu', 'cuda', etc.). Defaults to config/environment.
            src_lang: Source NLLB language code (defaults to 'eng_Latn').
            max_length: Maximum token length for generated translations.
            num_beams: Beam size for Seq2Seq generation (default 2 for high quality and speed).
            batch_size: Number of segments to process in parallel during batch generation.
        """
        self.model_name = model_name or getattr(BaseConfig, "NLLB_MODEL_NAME", os.getenv("NLLB_MODEL_NAME", "facebook/nllb-200-distilled-600M"))
        
        # Configure device with GPU-first preference and graceful CPU fallback
        from services.device_manager import device_manager
        dev_obj = device_manager.get_device()
        dev_str = dev_obj.type if hasattr(dev_obj, "type") else str(dev_obj)
        configured_device = str(device or getattr(BaseConfig, "DEVICE", None) or dev_str)
        if configured_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                f"CUDA device '{configured_device}' requested for NLLB-200, but CUDA is unavailable. "
                f"Falling back gracefully to CPU."
            )
            self.device = "cpu"
        else:
            self.device = configured_device

        self.src_lang = src_lang
        self.max_length = int(os.getenv("NLLB_MAX_LENGTH", max_length))
        self.num_beams = int(os.getenv("NLLB_NUM_BEAMS", num_beams))
        self.batch_size = int(os.getenv("NLLB_BATCH_SIZE", batch_size))

    @classmethod
    def validate_target_language(cls, target_lang: str) -> str:
        """
        Validates target language against explicit allow-list.

        Returns:
            str: Normalized canonical language code ('hi' or 'kn').

        Raises:
            InvalidTargetLanguageError: If the target language is not allowed.
        """
        if not target_lang or not isinstance(target_lang, str):
            logger.error(f"Target language is missing or invalid: {target_lang}")
            raise InvalidTargetLanguageError(
                f"Invalid target language '{target_lang}'. Must be one of: {list(cls.SUPPORTED_TARGET_LANGUAGES.keys())}."
            )

        cleaned_lang = target_lang.strip().lower()
        canonical_code = cls.LANGUAGE_ALIASES.get(cleaned_lang)

        if not canonical_code or canonical_code not in cls.SUPPORTED_TARGET_LANGUAGES:
            allowed_list = [f"'{k}' ({v['name']})" for k, v in cls.SUPPORTED_TARGET_LANGUAGES.items()]
            logger.error(f"Rejected unsupported target language: '{target_lang}'. Allowed: {allowed_list}")
            raise InvalidTargetLanguageError(
                f"Target language '{target_lang}' is not supported. "
                f"DubSync AI translation currently supports: {', '.join(allowed_list)}."
            )

        return canonical_code

    @classmethod
    def get_nllb_target_code(cls, target_lang: str) -> str:
        """Resolves the NLLB-200 language code (e.g. 'hin_Deva', 'kan_Knda')."""
        canonical = cls.validate_target_language(target_lang)
        return cls.SUPPORTED_TARGET_LANGUAGES[canonical]["nllb_code"]

    def _get_model_and_tokenizer(self) -> Tuple[Any, Any]:
        """
        Retrieves reusable tokenizer and model from global cache or loads them lazily.
        Ensures thread-safe, single-load behavior across segment translation runs.
        """
        cache_key = f"{self.model_name}:{self.device}"

        if cache_key in self._MODEL_CACHE:
            tokenizer, model = self._MODEL_CACHE[cache_key]
            try:
                if self.device != "cpu" and next(model.parameters()).device.type == "cpu":
                    model.to(self.device, non_blocking=True)
            except Exception:
                pass
            return tokenizer, model

        with self._CACHE_LOCK:
            # Double check after acquiring lock
            if cache_key in self._MODEL_CACHE:
                tokenizer, model = self._MODEL_CACHE[cache_key]
                try:
                    if self.device != "cpu" and next(model.parameters()).device.type == "cpu":
                        model.to(self.device, non_blocking=True)
                except Exception:
                    pass
                return tokenizer, model

            logger.info(
                f"Loading NLLB-200 model and tokenizer '{self.model_name}' "
                f"(device={self.device}, src_lang={self.src_lang})..."
            )
            t_start = time.time()

            try:
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_name,
                        src_lang=self.src_lang,
                        use_fast=True
                    )
                except TypeError:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_name,
                        src_lang=self.src_lang
                    )
                logger.info(f"NLLB tokenizer loaded in {time.time() - t_start:.2f}s.")

                t_model_start = time.time()
                dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, dtype=dtype)
                except TypeError:
                    try:
                        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, torch_dtype=dtype)
                    except TypeError:
                        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                model.eval()

                if self.device != "cpu":
                    model.to(self.device, non_blocking=True)

                logger.info(f"NLLB model loaded ({dtype}) and moved to {self.device} in {time.time() - t_model_start:.2f}s.")
                
                self._MODEL_CACHE[cache_key] = (tokenizer, model)
                return tokenizer, model

            except Exception as e:
                logger.exception(f"Failed to load NLLB-200 model '{self.model_name}': {e}")
                raise TranslationModelLoadError(f"Could not load NLLB-200 translation model: {str(e)}") from e

    def preload_model(self) -> None:
        """Eagerly loads the NLLB model into memory cache."""
        self._get_model_and_tokenizer()

    def offload_to_cpu(self) -> None:
        """Offloads cached NLLB-200 model weights from GPU VRAM to system RAM between stages."""
        with self._CACHE_LOCK:
            for _, (_, model) in self._MODEL_CACHE.items():
                try:
                    if hasattr(model, "to"):
                        model.to("cpu")
                except Exception as exc:
                    logger.debug(f"NLLB CPU offload note: {exc}")
            device_manager.clear_memory("TranslatorService.offload_to_cpu")

    def unload_model(self) -> None:
        """Offloads NLLB-200 model from GPU VRAM so downstream stages have full VRAM headroom."""
        self.offload_to_cpu()

    @classmethod
    def clear_cache(cls) -> None:
        """Clears cached models and tokenizers from memory."""
        with cls._CACHE_LOCK:
            cls._MODEL_CACHE.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("NLLB translation model cache cleared.")

    def translate(
        self,
        text: str,
        target_language: str = "hi",
        target_lang: Optional[str] = None,
        source_language: str = "en"
    ) -> str:
        """Convenience alias for translate_text supporting target_language parameter."""
        effective_target = target_lang or target_language
        return self.translate_text(text, target_lang=effective_target)

    @classmethod
    def _preprocess_conversational_text(cls, text: str) -> str:
        """
        Preprocesses pure conversational English transcripts before neural translation.
        Normalizes spoken idioms and discourse markers that confuse sentence-level NMT,
        while preserving named entities, numbers, units, and technical acronyms untouched.
        """
        if not text or not isinstance(text, str):
            return ""

        cleaned = text.strip()

        # 1. Initial/clause-leading discourse marker: 'say, I have...' / 'let's say...' -> 'Suppose ...'
        cleaned = re.sub(
            r'^\s*(?:let(?:\'s|\s+us)\s+)?say\b(?:,\s*|\s+(?=(?:I|you|we|they|he|she|it|there|a|an|the|people|one|someone|if|when)\b))',
            'Suppose ',
            cleaned,
            flags=re.IGNORECASE
        )
        cleaned = re.sub(
            r'(?<=[,\.\?!]\s)(?:let(?:\'s|\s+us)\s+)?say\b(?:,\s*|\s+(?=(?:I|you|we|they|he|she|it|there|a|an|the|people|one|someone|if|when)\b))',
            'Suppose ',
            cleaned,
            flags=re.IGNORECASE
        )

        # 2. Spoken contraction normalization for clearer conversational NMT
        _spoken_contractions = (
            (r'\bgonna\b', 'going to'),
            (r'\bwanna\b', 'want to'),
            (r'\bgotta\b', 'have to'),
            (r'\bkinda\b', 'kind of'),
            (r'\bsorta\b', 'sort of'),
            (r'\blemme\b', 'let me'),
        )
        for pat, rep in _spoken_contractions:
            cleaned = re.sub(pat, rep, cleaned, flags=re.IGNORECASE)

        # 3. Collapse accidental ASR word stutters (e.g. 'I I think' -> 'I think')
        cleaned = re.sub(
            r'\b(I|we|you|they|he|she|it|that|the|a|is|to)\s+\1\b',
            r'\1',
            cleaned,
            flags=re.IGNORECASE
        )

        # 2. General phrasal verb normalization: 'end up <V-ing>' -> idiomatic present/base form
        _irregular_gerund_map = {
            "making": "make",
            "doing": "do",
            "going": "go",
            "getting": "get",
            "taking": "take",
            "having": "have",
            "being": "be",
            "saying": "say",
            "seeing": "see",
            "coming": "come",
            "giving": "give",
            "finding": "find",
            "using": "use",
            "writing": "write",
            "losing": "lose",
            "leaving": "leave",
            "dying": "die",
            "lying": "lie",
            "tying": "tie",
            "vying": "vie",
            "untying": "untie",
        }

        def _replace_end_up(m: re.Match) -> str:
            gerund = m.group(1).lower()
            if gerund in _irregular_gerund_map:
                base = _irregular_gerund_map[gerund]
            elif gerund.endswith("ing") and len(gerund) > 4:
                stem = gerund[:-3]
                if len(stem) >= 2 and stem[-1] == stem[-2]:
                    base = stem[:-1]
                else:
                    base = stem
            else:
                base = gerund
            return f"eventually {base}"

        cleaned = re.sub(r'\bend up\s+([a-zA-Z]+ing)\b', _replace_end_up, cleaned, flags=re.IGNORECASE)

        return cleaned

    _INTERJECTION_MAP: Dict[str, Dict[str, str]] = {
        "correct": {"hi": "सही।", "kn": "ಸರಿ."},
        "right": {"hi": "सही।", "kn": "ಸರಿ."},
        "exactly": {"hi": "बिल्कुल।", "kn": "ಖಂಡಿತ."},
        "true": {"hi": "सच।", "kn": "ನಿಜ."},
        "yeah": {"hi": "हाँ।", "kn": "ಹೌದು."},
        "yes": {"hi": "हाँ।", "kn": "ಹೌದು."},
        "no": {"hi": "नहीं।", "kn": "ಇಲ್ಲ."},
        "okay": {"hi": "ठीक है।", "kn": "ಸರಿ."},
        "ok": {"hi": "ठीक है।", "kn": "ಸರಿ."},
        "sure": {"hi": "ज़रूर।", "kn": "ಖಂಡಿತ."},
    }

    @classmethod
    def merge_fragmented_segments_for_translation(
        cls,
        segments: List[Dict[str, Any]],
        *,
        max_gap_s: float = 0.28,
        max_group_duration_s: float = 6.5,
        max_group_size: int = 4,
    ) -> List[Dict[str, Any]]:
        """Merge mid-sentence ASR fragments into complete sentence units before NMT.

        Preserves start/end bounds, word lists, dominant speaker attribution, and source IDs.
        Prevents NLLB from translating broken halves like 'this is not how you' / 'talk.'.
        """
        if len(segments) <= 1:
            return segments

        merged: List[Dict[str, Any]] = []
        buf: List[Dict[str, Any]] = [dict(segments[0])]

        def _flush() -> None:
            if len(buf) == 1:
                merged.append(buf[0])
                return
            combined_text = " ".join(str(s.get("text") or s.get("english") or "").strip() for s in buf if str(s.get("text") or s.get("english") or "").strip()).strip()
            combined_words: List[Any] = []
            spk_durations: Dict[str, float] = {}
            for s in buf:
                combined_words.extend(s.get("words") or [])
                spk = str(s.get("speaker_id") or "SPEAKER_00")
                spk_durations[spk] = spk_durations.get(spk, 0.0) + max(0.05, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
            dom_spk = max(spk_durations.items(), key=lambda kv: kv[1])[0]
            first = buf[0]
            last = buf[-1]
            merged.append({
                **first,
                "segment_id": int(first.get("segment_id", len(merged) + 1)),
                "start": float(first.get("start", 0.0)),
                "end": float(last.get("end", first.get("end", 0.0))),
                "speaker_id": dom_spk,
                "text": combined_text,
                "original_text": combined_text,
                "words": combined_words,
                "merged_from_segment_ids": [int(s.get("segment_id", i + 1)) for i, s in enumerate(buf)],
                "merged_fragment_count": len(buf),
            })

        for seg in segments[1:]:
            prev = buf[-1]
            prev_txt = str(prev.get("text") or prev.get("english") or "").strip()
            prev_end = float(prev.get("end", 0.0))
            curr_start = float(seg.get("start", prev_end))
            curr_end = float(seg.get("end", curr_start + 0.1))
            gap = curr_start - prev_end
            group_dur = curr_end - float(buf[0].get("start", 0.0))
            ends_sentence = bool(re.search(r'[.!?।]["\')\]]?\s*$', prev_txt))
            prev_spk = prev.get("speaker_id")
            curr_spk = seg.get("speaker_id")
            same_speaker = (prev_spk is None and curr_spk is None) or (
                str(prev_spk or "SPEAKER_00") == str(curr_spk or "SPEAKER_00")
            )
            if (
                same_speaker
                and (not ends_sentence)
                and gap <= max_gap_s
                and group_dur <= max_group_duration_s
                and len(buf) < max_group_size
            ):
                buf.append(dict(seg))
            else:
                _flush()
                buf = [dict(seg)]
        _flush()
        # Re-index segment_ids cleanly 1..N while keeping merged_from_segment_ids intact
        for idx, m in enumerate(merged, start=1):
            m["segment_id"] = idx
        return merged

    @classmethod
    def ensure_trailing_interjection_preserved(
        cls,
        source_english: str,
        translated_text: str,
        target_lang: str,
    ) -> Tuple[str, Optional[str]]:
        """Detect & restore short trailing interjections (e.g. 'Correct.', 'Right?') dropped by NMT."""
        if not source_english or not translated_text:
            return translated_text, None
        m = re.search(r'(?:^|[.!?]\s+)([A-Za-z]+)([.?!])\s*$', source_english.strip())
        if not m:
            return translated_text, None
        word = m.group(1).lower()
        punct = m.group(2)
        if word not in cls._INTERJECTION_MAP:
            return translated_text, None
        expected_map = cls._INTERJECTION_MAP[word]
        expected = expected_map.get(target_lang)
        if not expected:
            return translated_text, None
        core = expected.rstrip(".।?!")
        if core in translated_text:
            return translated_text, None
        if punct == "?":
            restored = f"{core}?"
        elif target_lang == "hi":
            restored = f"{core}।"
        else:
            restored = f"{core}."
        sep = " " if translated_text.rstrip().endswith((".", "!", "?", "।")) else (". " if target_lang == "kn" else "। ")
        return f"{translated_text.rstrip()}{sep}{restored}", word

    @classmethod
    def _refine_conversational_translation(
        cls,
        translated_text: str,
        target_lang: str,
        source_english: str = ""
    ) -> str:
        """
        Applies general Indic morphosyntactic post-editing to fix NMT literalisms:
        - Hindi/Kannada dative experiencer/possessor agreement (I have X -> मुझे/मेरा / ನನಗೆ)
        - Hindi/Kannada modal obligation concord (I have to V -> मुझे V करना है / ನಾನು V ಬೇಕಿದೆ)
        - Relative clause opener normalization & natural genitive compounds
        """
        if not translated_text or not isinstance(translated_text, str):
            return translated_text

        text = translated_text.strip()
        lang = cls.validate_target_language(target_lang)

        if lang == "hi":
            # Python `re` `\b` treats Devanagari combining matras (Mn/Mc) as non-word characters,
            # so use explicit whitespace/punctuation boundaries for all Hindi rules.
            _hi_start = r'(?:(?<=^)|(?<=[\s(\"\'«“]))'
            _hi_end = r'(?=$|[\s.,!?।)\"\'»”])'

            # 1. General dative possessor/experiencer concord ('मैं [एक] <noun> है' -> 'मेरा [एक] <noun> है' / 'मुझे <adj/state> है')
            text = re.sub(
                _hi_start + r'मैं\s+((?:एक\s+)?[^\s]+(?:\s+[^\s]+){0,2}\s+(?:सवाल|प्रश्न|प्रॉब्लम|डाउट|समस्या|विचार|संदेह))\s+है' + _hi_end,
                r'मेरा \1 है',
                text
            )
            text = re.sub(
                _hi_start + r'मैं\s+((?:एक\s+)?[^\s]+\s+(?:करने\s+की\s+जरूरत|करने\s+को|कहना))\s+है' + _hi_end,
                r'मुझे \1 है',
                text
            )

            # 2. General modal obligation concord ('कि मैं <V> करने के लिए है' -> 'कि मुझे <V> करना है')
            text = re.sub(
                _hi_start + r'मैं\s+([^\s]+)\s+करने\s+के\s+लिए\s+है' + _hi_end,
                r'मुझे \1 करना है',
                text
            )
            text = re.sub(
                _hi_start + r'मैं\s+([^\s]+)\s+करने\s+की\s+जरूरत\s+है' + _hi_end,
                r'मुझे \1 करने की जरूरत है',
                text
            )

            # 3. Literal calque cleanup for 'अंत में <V>ने के लिए है' -> 'अक्सर <V>ते हैं'
            text = re.sub(
                r'अंत\s+में\s+([^\s]+?)(?:ने|ना)\s+के\s+लिए\s+है' + _hi_end,
                r'अक्सर \1ते हैं',
                text
            )

            # 4. General subordinate relative pronoun correction for 'that <clause>' at start
            if source_english and re.match(r'^\s*that\b', source_english, flags=re.IGNORECASE):
                if text.startswith('कि '):
                    text = 'जो ' + text[3:]

            # 5. Clean duplicate Devanagari/ASCII punctuation artifacts
            text = re.sub(r'[।]{2,}', '।', text)
            text = re.sub(r'(?:\.।|।\.)', '।', text)
            text = re.sub(r'(?<!\.)\.{2}(?!\.)', '.', text)

            # 6. Phase 9 zero-meaning-loss spoken conciseness (removes literal NLLB calque bloat;
            #    never deletes nouns, verbs, names, numbers, or interjections)
            _hi_compact_rules = (
                (r'तो\s+इसका\s+मतलब\s+यह\s+है\s+कि\s+', 'तो मतलब '),
                (r'तो\s+इसका\s+मतलब\s+है\s+कि\s+', 'तो मतलब '),
                (r'इसका\s+मतलब\s+यह\s+है\s+कि\s+', 'मतलब '),
                (r'इसका\s+मतलब\s+है\s+कि\s+', 'मतलब '),
                (r'इस\s+तरह\s+से\s+', 'ऐसे '),
                (r'उस\s+तरह\s+से\s+', 'वैसे '),
                (r'किस\s+तरह\s+से\s+', 'कैसे '),
                (r'और\s+सिर्फ\s+इतना\s+ही\s+नहीं', 'और इतना ही नहीं'),
                (r'बहुत\s+ही\s+', 'बहुत '),
                (r'यह\s+संभव\s+है\s+कि\s+', 'शायद '),
                (_hi_start + r'यदि\s+आपके\s+पास\s+', 'अगर आपके पास '),
                (_hi_start + r'यदि\s+आप\s+', 'अगर आप '),
            )
            for pat, rep in _hi_compact_rules:
                text = re.sub(pat, rep, text)

        elif lang == "kn":
            # Python `re` `\b` treats Kannada combining vowel matras (Mn/Mc) as non-word characters.
            _kn_start = r'(?:(?<=^)|(?<=[\s(\"\'«“]))'
            _kn_end = r'(?=$|[\s.,!?।)\"\'»”])'

            # 1. General Kannada 1st-person dative experiencer concord ('ನಾನು <NP> ಹೊಂದಿವೆ/ಹೊಂದಿದ್ದೇನೆ' -> 'ನನಗೆ <NP> ಇದೆ')
            text = re.sub(
                _kn_start + r'ನಾನು\s+((?:ಒಂದು\s+)?[^\s]+(?:\s+[^\s]+){0,2})\s+(?:ಹೊಂದಿವೆ|ಹೊಂದಿದ್ದೇನೆ)' + _kn_end,
                r'ನನಗೆ \1 ಇದೆ',
                text
            )

            # 2. General Kannada modal obligation ('ನಾನು/ನಾವು <V>ಲು ಇದೆ' -> 'ನಾನು/ನಾವು <V>ಬೇಕಿದೆ')
            text = re.sub(
                _kn_start + r'ನಾನು\s+([^\s]+?)ಲು\s+ಇದೆ' + _kn_end,
                r'ನಾನು \1ಬೇಕಿದೆ',
                text
            )
            text = re.sub(
                _kn_start + r'ನಾವು\s+([^\s]+?)ಲು\s+ಇದೆ' + _kn_end,
                r'ನಾವು \1ಬೇಕಿದೆ',
                text
            )

            # 3. Clean duplicate punctuation
            text = re.sub(r'\s+([,\.\?!])', r'\1', text)
            text = re.sub(r'(?<!\.)\.{2}(?!\.)', '.', text)

            # 4. Phase 9/10 zero-meaning-loss spoken conciseness (only tightens verbose NLLB calques;
            #    preserves full meaning, names, numbers, and interjections).
            _kn_compact_rules = (
                (r'ಇದರ\s+ಅರ್ಥವೆಂದರೆ\s+', 'ಅಂದರೆ '),
                (r'ಅದು\s+ಏನೆಂದರೆ\s+', ''),
                (r'ತುಂಬಾನೇ\s+', 'ತುಂಬಾ '),
                (_kn_start + r'ನೀವು\s+ಒಂದು\s+', 'ನೀವು '),
                (_kn_start + r'ಅದು\s+ಒಂದು\s+', 'ಅದು '),
                (r'ಮಾಡಲು\s+ಸಾಧ್ಯವಾಗುತ್ತದೆ', 'ಮಾಡಬಹುದು'),
                (r'ಮಾಡಲು\s+ಸಾಧ್ಯವಿಲ್ಲ', 'ಮಾಡಲಾಗಲ್ಲ'),
                (r'ಪಡೆಯಲು\s+ಸಾಧ್ಯವಾಗುತ್ತದೆ', 'ಪಡೆಯಬಹುದು'),
                (r'ನೀವು\s+ಮಾಡಬೇಕಾಗಿರುವುದು', 'ನೀವು ಮಾಡಬೇಕಾದ್ದು'),
                (r'ಯಾವುದಾದರೂ\s+ಒಂದು\s+', 'ಯಾವುದಾದರೂ '),
                (r'ಕಾರಣದಿಂದಾಗಿ\s+', 'ಕಾರಣಕ್ಕೆ '),
                (r'ಹೊಂದಲು\s+ಸಾಧ್ಯವಾಗದಿದ್ದರೆ', 'ಪಡೆಯಲಾಗದಿದ್ದರೆ'),
                (r'ಎಂಬುದನ್ನು\s+', 'ಎಂದು '),
                (r'ನಾನು\s+ಹೇಳಲು\s+ಬಯಸುತ್ತೇನೆ', 'ನಾನು ಹೇಳುತ್ತೇನೆ'),
            )
            for pat, rep in _kn_compact_rules:
                text = re.sub(pat, rep, text)

        return text

    def translate_text(
        self,
        text: str,
        target_lang: str = "hi",
        apply_glossary: bool = False,
        user_id: Optional[int] = None
    ) -> str:
        """
        Translates a single English string into target language (Hindi or Kannada).

        Args:
            text: Original English text string.
            target_lang: Validated target language ('hi' or 'kn').
            apply_glossary: Whether to enforce custom dictionary terms post-translation.
            user_id: Optional user ID for custom dictionary filtering.
        """
        if not text or not text.strip():
            return ""

        canonical_lang = self.validate_target_language(target_lang)
        nllb_target_code = self.get_nllb_target_code(canonical_lang)

        preprocessed_text = self._preprocess_conversational_text(text)
        logger.info(f"Translating text ({len(preprocessed_text)} chars) from English to [{canonical_lang} / {nllb_target_code}]...")
        tokenizer, model = self._get_model_and_tokenizer()

        try:
            target_token_id = tokenizer.convert_tokens_to_ids(nllb_target_code)
            inputs = tokenizer(
                preprocessed_text.strip(),
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length
            )

            if self.device != "cpu":
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}

            dyn_max_new = min(self.max_length, max(48, int(inputs["input_ids"].shape[1] * 2.5) + 24))
            with torch.inference_mode():
                generated_tokens = model.generate(
                    **inputs,
                    forced_bos_token_id=target_token_id,
                    max_new_tokens=dyn_max_new,
                    num_beams=self.num_beams,
                    use_cache=True
                )

            translation = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            refined_translation = self._refine_conversational_translation(
                translation,
                target_lang=canonical_lang,
                source_english=text
            )
            if apply_glossary:
                try:
                    from services.custom_dictionary_service import custom_dictionary_service
                    refined_translation, _ = custom_dictionary_service.enforce_glossary_on_translation(
                        source_text=text,
                        translated_text=refined_translation,
                        target_language=canonical_lang,
                        user_id=user_id,
                    )
                except Exception:
                    pass
            logger.info(f"Translation completed: '{text[:40]}...' -> '{refined_translation[:40]}...'")
            return refined_translation.strip()

        except Exception as e:
            logger.exception(f"Translation failed for text '{text[:60]}...': {e}")
            raise TranslationExecutionError(f"Translation inference failed: {str(e)}") from e

    def translate_segments(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        apply_glossary: bool = False,
        user_id: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Translates a list of timestamped speech segments from English into target language.
        """
        result = self.translate_full(
            segments=segments,
            target_lang=target_lang,
            apply_glossary=apply_glossary,
            user_id=user_id,
        )
        return result.to_segments_list()

    def translate_full(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        output_json_path: Optional[str] = None,
        apply_glossary: bool = False,
        user_id: Optional[int] = None
    ) -> TranslationResult:
        """
        Translates all segments and returns a comprehensive TranslationResult container.

        Args:
            segments: Input segments.
            target_lang: Target language ('hi' or 'kn').
            output_json_path: Optional path to persist JSON result.

        Returns:
            TranslationResult: Complete translation session metadata and segments.
        """
        canonical_lang = self.validate_target_language(target_lang)
        lang_info = self.SUPPORTED_TARGET_LANGUAGES[canonical_lang]
        nllb_target_code = lang_info["nllb_code"]
        lang_name = lang_info["name"]

        if not segments:
            logger.warning("Empty segments list provided to translator. Returning empty result.")
            return TranslationResult(
                source_language=self.SOURCE_LANGUAGE,
                target_language=canonical_lang,
                target_language_name=lang_name,
                nllb_code=nllb_target_code,
                model_name=self.model_name,
                duration=0.0,
                segments=[]
            )

        logger.info(
            f"Translating {len(segments)} speech segments to [{lang_name} ({canonical_lang} -> {nllb_target_code})] "
            f"using {self.model_name}..."
        )
        t_start = time.time()

        tokenizer, model = self._get_model_and_tokenizer()
        target_token_id = tokenizer.convert_tokens_to_ids(nllb_target_code)

        # Standardize segment representations and extract text
        prepared_segments = []
        texts_to_translate: List[str] = []
        valid_indices: List[int] = []

        for idx, item in enumerate(segments):
            spk_id = None
            if isinstance(item, (TranscriptSegment, TranslatedSegment)):
                seg_id = item.segment_id
                start = float(item.start)
                end = float(item.end)
                eng_text = getattr(item, "english", None) or getattr(item, "text", "")
                words = getattr(item, "words", [])
                spk_id = getattr(item, "speaker_id", None)
            elif isinstance(item, dict):
                seg_id = int(item.get("segment_id", idx + 1))
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start + 0.1))
                eng_text = item.get("english") or item.get("text", "")
                words = item.get("words", [])
                spk_id = item.get("speaker_id")
            else:
                seg_id = idx + 1
                start = 0.0
                end = 0.0
                eng_text = str(item)
                words = []
                spk_id = None

            eng_text_clean = str(eng_text).strip()
            prep_eng = self._preprocess_conversational_text(eng_text_clean)
            prepared_segments.append({
                "segment_id": seg_id,
                "start": round(start, 2),
                "end": round(end, 2),
                "english": eng_text_clean,
                "preprocessed_english": prep_eng,
                "words": words,
                "speaker_id": spk_id
            })

            if prep_eng:
                texts_to_translate.append(prep_eng)
                valid_indices.append(idx)

        translations_map: Dict[int, str] = {}

        if texts_to_translate:
            try:
                # Deduplicate identical source strings and group similar lengths to minimize pad tokens
                unique_texts = sorted(dict.fromkeys(texts_to_translate), key=len, reverse=True)
                raw_by_text: Dict[str, str] = {}

                for batch_start in range(0, len(unique_texts), self.batch_size):
                    batch_texts = unique_texts[batch_start:batch_start + self.batch_size]

                    inputs = tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=self.max_length
                    )

                    if self.device != "cpu":
                        inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}

                    dyn_max_new = min(self.max_length, max(48, int(inputs["input_ids"].shape[1] * 2.5) + 24))
                    with torch.inference_mode():
                        generated_tokens = model.generate(
                            **inputs,
                            forced_bos_token_id=target_token_id,
                            max_new_tokens=dyn_max_new,
                            num_beams=self.num_beams,
                            use_cache=True
                        )

                    batch_results = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                    for src_prep, trans in zip(batch_texts, batch_results):
                        raw_by_text[src_prep] = trans.strip()

                for orig_idx, prep_eng in zip(valid_indices, texts_to_translate):
                    orig_eng = prepared_segments[orig_idx]["english"]
                    raw_trans = raw_by_text.get(prep_eng, "")
                    refined_trans = self._refine_conversational_translation(
                        raw_trans,
                        target_lang=canonical_lang,
                        source_english=orig_eng
                    )
                    refined_trans, restored_word = self.ensure_trailing_interjection_preserved(
                        orig_eng, refined_trans, canonical_lang
                    )
                    if restored_word:
                        logger.info(
                            f"[TRANSLATION_COMPLETENESS] Restored dropped trailing interjection '{restored_word}' ({canonical_lang})."
                        )
                    if apply_glossary:
                        try:
                            from services.custom_dictionary_service import custom_dictionary_service
                            refined_trans, _ = custom_dictionary_service.enforce_glossary_on_translation(
                                source_text=orig_eng,
                                translated_text=refined_trans,
                                target_language=canonical_lang,
                                user_id=user_id,
                            )
                        except Exception:
                            pass
                    translations_map[orig_idx] = refined_trans.strip()

            except Exception as e:
                logger.exception(f"Batch neural translation failed: {e}")
                raise TranslationExecutionError(f"Batch neural translation failed: {str(e)}") from e

        # Construct final TranslatedSegment objects
        translated_segments: List[TranslatedSegment] = []
        for idx, prep in enumerate(prepared_segments):
            translated_text = translations_map.get(idx, "")
            translated_segments.append(TranslatedSegment(
                segment_id=prep["segment_id"],
                start=prep["start"],
                end=prep["end"],
                english=prep["english"],
                translation=translated_text,
                target_language=canonical_lang,
                words=prep["words"],
                speaker_id=prep.get("speaker_id")
            ))

        total_dur = time.time() - t_start
        logger.info(
            f"Successfully translated {len(translated_segments)} segments to {lang_name} in {total_dur:.2f}s."
        )

        result = TranslationResult(
            source_language=self.SOURCE_LANGUAGE,
            target_language=canonical_lang,
            target_language_name=lang_name,
            nllb_code=nllb_target_code,
            model_name=self.model_name,
            duration=round(total_dur, 2),
            segments=translated_segments
        )

        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            result.save_json(output_json_path)
            logger.info(f"Saved translation result JSON -> '{output_json_path}'")

        return result
