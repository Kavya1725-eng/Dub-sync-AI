"""
DubSync AI - Translation Provider Interface
Module: services/providers/translation/base_translation_provider.py
"""

from abc import abstractmethod
from typing import Dict, Any, List, Optional, Union
from services.providers.base_provider import BaseAIProvider
from models.translation import TranslatedSegment, TranslationResult
from models.transcript import TranscriptSegment


class BaseTranslationProvider(BaseAIProvider):
    """Abstract interface for Machine Translation (NMT) providers."""

    SUPPORTED_LANGUAGES = {"hi": "Hindi", "kn": "Kannada"}

    def __init__(
        self,
        name: str,
        model_key: str,
        is_commercial_cleared: bool = False,
        license_name: str = "Research/Non-Commercial"
    ):
        super().__init__(
            name=name,
            component="translation",
            model_key=model_key,
            is_commercial_cleared=is_commercial_cleared,
            license_name=license_name
        )

    @abstractmethod
    def translate_text(self, text: str, target_lang: str = "hi") -> str:
        """Translates a single text string."""
        pass

    @abstractmethod
    def translate_segments(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi"
    ) -> List[Dict[str, Any]]:
        """Translates a batch of timestamped segments."""
        pass

    @abstractmethod
    def translate_full(
        self,
        segments: List[Union[Dict[str, Any], TranscriptSegment, TranslatedSegment]],
        target_lang: str = "hi",
        output_json_path: Optional[str] = None
    ) -> TranslationResult:
        """Translates segments and returns a structured TranslationResult."""
        pass
