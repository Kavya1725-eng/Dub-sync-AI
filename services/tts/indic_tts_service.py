"""
DubSync AI - Indic-TTS Engine for Indian Languages (Hindi & Kannada)
Module: services/tts/indic_tts_service.py

Provides neural Text-to-Speech synthesis for Hindi ('hi') and Kannada ('kn').
Supports distinct male and female voices, GPU acceleration, loudness normalization,
and bounded duration control.
"""

from services.indic_tts_service import IndicTTSService

__all__ = ["IndicTTSService"]
