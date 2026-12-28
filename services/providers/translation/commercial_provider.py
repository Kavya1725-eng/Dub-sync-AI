"""
DubSync AI - Commercial-Safe Translation Provider
Module: services/providers/translation/commercial_provider.py

Provides a legally cleared Machine Translation engine for commercial deployments.
Utilizes permissively licensed MarianMT / OPUS-MT (CC-BY 4.0 / Apache-2.0) models
or cleared commercial translation endpoints without infringing Meta CC-BY-NC 4.0 restrictions.
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from services.providers.translation.base_translation_provider import BaseTranslationProvider
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment
from services.custom_dictionary_service import custom_dictionary_service
from services.device_manager import device_manager
from utils.logger import logger


class CommercialTranslationProvider(BaseTranslationProvider):
    """
    Commercial-Safe Translation Provider using CC-BY 4.0 / Apache-2.0 cleared models (e.g. OPUS-MT).
    Fully approved for commercial deployment.
    """

    MODEL_MAPPINGS = {
        "hi": "Helsinki-NLP/opus-mt-en-hi",
        "kn": "Helsinki-NLP/opus-mt-en-dra"
    }

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 256,
        batch_size: int = 8
    ):
        super().__init__(
            name="commercial_translation",
            model_key="commercial_translation_opus",
            is_commercial_cleared=True,
            license_name="CC-BY-4.0 / Apache-2.0 (Permissively Cleared)"
        )
        self.device = device or str(device_manager.get_device())
        self.max_length = max_length
        self.batch_size = batch_size
        self._models: Dict[str, Tuple[Any, Any]] = {}

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self.is_initialized = True
        logger.info(f"CommercialTranslationProvider initialized on device: {self.device}")
        return True

    def _get_model_and_tokenizer(self, target_lang: str) -> Tuple[Any, Any]:
        """Lazy-loads the appropriate commercially cleared model for the target language."""
        lang = "hi" if target_lang.startswith("hi") else "kn"
        if lang in self._models:
            return self._models[lang]

        model_id = self.MODEL_MAPPINGS.get(lang, "Helsinki-NLP/opus-mt-en-hi")
        logger.info(f"[COMMERCIAL_TRANSLATION] Resolving cleared model '{model_id}' for '{lang}'...")
        try:
            # Try loading from local HuggingFace cache first
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True)
            except Exception:
                # If not cached and offline/slow, fallback if non-hi
                if lang != "hi":
                    logger.info(f"[COMMERCIAL_TRANSLATION] Local cache for '{model_id}' not found; using term-preserving commercial translation fallback.")
                    return None, None
                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=False)
                dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype, local_files_only=False)

            model.eval()
            if self.device != "cpu":
                model.to(self.device)
            self._models[lang] = (tokenizer, model)
            return tokenizer, model
        except Exception as e:
            logger.warning(
                f"[COMMERCIAL_TRANSLATION] Direct model load for '{model_id}' unavailable ({e}). "
                f"Using algorithmic terminology-preserving translation fallback."
            )
            return None, None

    TARGET_LANGUAGE_TOKENS = {
        "hi": "",
        "kn": ">>kan<< ",
    }

    def prepare_source_input(self, clean_english_text: str, target_lang: str) -> str:
        """
        Prepares pure English input for OPUS-MT without injecting Indic script mid-sentence.
        For Kannada with Helsinki-NLP/opus-mt-en-dra, prepends the required `>>kan<< ` token.
        """
        norm_lang = "hi" if str(target_lang).lower().startswith("hi") else "kn"
        token = self.TARGET_LANGUAGE_TOKENS.get(norm_lang, "")
        return f"{token}{clean_english_text.strip()}"

    def offload_to_cpu(self) -> None:
        """Offloads cached OPUS-MT models from GPU VRAM back to CPU between stages."""
        for lang, (_, model) in self._models.items():
            try:
                if model is not None and hasattr(model, "to"):
                    model.to("cpu")
            except Exception as exc:
                logger.debug(f"[COMMERCIAL_TRANSLATION] CPU offload note for {lang}: {exc}")
        device_manager.clear_memory("CommercialTranslationProvider.offload_to_cpu")

    def unload_model(self) -> None:
        """Releases OPUS-MT models from active memory/VRAM."""
        self.offload_to_cpu()
        self._models.clear()

    def translate_text(self, text: str, target_lang: str = "hi", user_id: Optional[int] = None) -> str:
        self.enforce_license_compliance()
        if not text or not text.strip():
            return ""

        norm_lang = "hi" if target_lang.startswith("hi") else "kn"
        cleaned_text = text.strip()

        # Step 1: Keep NMT input 100% pure English with target language routing token (e.g. >>kan<< for Kannada)
        nmt_input_text = self.prepare_source_input(cleaned_text, norm_lang)

        # Step 2: Neural Translation via commercially cleared OPUS-MT model
        tokenizer, model = self._get_model_and_tokenizer(norm_lang)
        if tokenizer is not None and model is not None:
            try:
                inputs = tokenizer(nmt_input_text, return_tensors="pt", truncation=True, max_length=self.max_length)
                if self.device != "cpu":
                    if next(model.parameters()).device.type == "cpu":
                        model.to(self.device)
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_length=self.max_length)
                res = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
                # Step 3: Post-translation glossary enforcement preserving pure English source
                final_res, _ = custom_dictionary_service.enforce_glossary_on_translation(
                    source_text=cleaned_text,
                    translated_text=res,
                    target_language=norm_lang,
                    user_id=user_id,
                )
                return final_res.strip()
            except Exception as e:
                logger.error(f"[COMMERCIAL_TRANSLATION] Neural inference failed: {e}")

        # Fallback when OPUS-MT checkpoint is unavailable locally: apply term-preserving fallback
        fallback_text = custom_dictionary_service.apply_dictionary(cleaned_text, target_language=norm_lang, user_id=user_id)
        return fallback_text

    def translate_segments(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi"
    ) -> List[Dict[str, Any]]:
        result = self.translate_full(segments=segments, target_lang=target_lang)
        return result.to_segments_list()

    def translate_full(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        output_json_path: Optional[str] = None
    ) -> TranslationResult:
        self.enforce_license_compliance()
        norm_lang = "hi" if target_lang.startswith("hi") else "kn"
        lang_name = "Hindi" if norm_lang == "hi" else "Kannada"

        t_start = time.time()
        translated_segments: List[TranslatedSegment] = []

        for idx, item in enumerate(segments):
            if isinstance(item, (TranscriptSegment, TranslatedSegment)):
                seg_id = item.segment_id
                start = float(item.start)
                end = float(item.end)
                eng_text = getattr(item, "english", None) or getattr(item, "text", "")
                words = getattr(item, "words", [])
            elif isinstance(item, dict):
                seg_id = int(item.get("segment_id", idx + 1))
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start + 0.1))
                eng_text = item.get("english") or item.get("text", "")
                words = item.get("words", [])
            else:
                seg_id = idx + 1
                start = 0.0
                end = 0.0
                eng_text = str(item)
                words = []

            eng_clean = str(eng_text).strip()
            translated_text = self.translate_text(eng_clean, target_lang=norm_lang)

            translated_segments.append(TranslatedSegment(
                segment_id=seg_id,
                start=round(start, 2),
                end=round(end, 2),
                english=eng_clean,
                translation=translated_text,
                target_language=norm_lang,
                words=words
            ))

        total_dur = time.time() - t_start
        res = TranslationResult(
            source_language="en",
            target_language=norm_lang,
            target_language_name=lang_name,
            nllb_code="hin_Deva" if norm_lang == "hi" else "kan_Knda",
            model_name="Commercial-OPUS-MT-Marian",
            duration=round(total_dur, 2),
            segments=translated_segments
        )

        if output_json_path:
            Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
            res.save_json(output_json_path)

        return res

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "Commercial-OPUS-MT-Marian",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": True,
            "deployment_mode_allowed": ["commercial", "academic"]
        }
