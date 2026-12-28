"""
DubSync AI - NLLB-200 Translation Provider (Academic / Research Mode)
Module: services/providers/translation/nllb_provider.py
"""

from typing import Dict, Any, List, Optional, Union
from services.providers.translation.base_translation_provider import BaseTranslationProvider
from services.translator_service import TranslatorService
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment
from utils.logger import logger


class NLLBTranslationProvider(BaseTranslationProvider):
    """
    NLLB-200 Neural Machine Translation Provider.
    Licensed under Meta CC-BY-NC 4.0 (Non-Commercial Academic Research).
    Active in 'academic' deployment mode.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 256,
        num_beams: int = 2,
        batch_size: int = 8
    ):
        super().__init__(
            name="nllb",
            model_key="nllb_200_distilled",
            is_commercial_cleared=False,
            license_name="CC-BY-NC-4.0 (Meta AI Research Only)"
        )
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.num_beams = num_beams
        self.batch_size = batch_size
        self._service: Optional[TranslatorService] = None

    def initialize(self) -> bool:
        self.enforce_license_compliance()
        self._service = TranslatorService(
            model_name=self.model_name,
            device=self.device,
            max_length=self.max_length,
            num_beams=self.num_beams,
            batch_size=self.batch_size
        )
        self.is_initialized = True
        return True

    def translate_text(self, text: str, target_lang: str = "hi") -> str:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.translate_text(text, target_lang=target_lang)

    def translate_segments(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi"
    ) -> List[Dict[str, Any]]:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.translate_segments(segments, target_lang=target_lang)

    def translate_full(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        output_json_path: Optional[str] = None
    ) -> TranslationResult:
        self.enforce_license_compliance()
        if self._service is None:
            self.initialize()
        return self._service.translate_full(
            segments=segments,
            target_lang=target_lang,
            output_json_path=output_json_path
        )

    def get_provider_info(self) -> Dict[str, Any]:
        return {
            "name": "NLLB-200-Distilled-600M",
            "provider_key": self.name,
            "component": self.component,
            "license": self.license_name,
            "commercial_use_allowed": self.is_commercial_cleared,
            "deployment_mode_allowed": ["academic", "research"]
        }
