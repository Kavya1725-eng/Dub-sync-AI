"""
DubSync AI - Model & Pretrained Weights Licensing Registry
Module: services/model_license_registry.py

Tracks provenance, licenses, permitted uses, commercial-use clearance,
and attribution requirements for all AI models integrated into DubSync AI.
Enforces strict gating between 'academic' and 'commercial' deployment modes (ISO/IEC 5230 OpenChain).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

from utils.logger import logger


@dataclass
class ModelLicenseEntry:
    """Represents a neural model or pretrained checkpoint metadata."""
    model_name: str
    component: str                  # 'asr', 'translation', 'diarization', 'tts', 'lipsync', 'voice_cloning'
    source_repository: str
    training_dataset: str
    license_type: str
    permitted_use: str              # 'commercial_and_research', 'research_only', 'evaluation_only'
    commercial_status: str          # 'PERMITTED', 'COMMERCIAL', 'REVIEW_REQUIRED', 'GATED', 'NON_COMMERCIAL', 'RESEARCH_ONLY', 'UNKNOWN'
    attribution_requirement: str
    local_checkpoint_path: Optional[str] = None
    notes: str = ""
    version_or_checkpoint: str = "1.0"
    restrictions: str = ""
    verification_date: str = "2026-10-05"
    deployment_mode: str = "academic_and_commercial"
    code_license: str = ""
    weights_license: str = ""
    hindi_support: bool = True
    kannada_support: bool = False
    vram_estimate_mb: float = 0.0
    commercial_classification: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "component": self.component,
            "source_repository": self.source_repository,
            "training_dataset": self.training_dataset,
            "license_type": self.license_type,
            "code_license": self.code_license or self.license_type,
            "weights_license": self.weights_license or self.license_type,
            "permitted_use": self.permitted_use,
            "commercial_status": self.commercial_status,
            "commercial_classification": self.commercial_classification or ModelLicenseRegistry.classify_status(self.commercial_status),
            "attribution_requirement": self.attribution_requirement,
            "local_checkpoint_path": self.local_checkpoint_path,
            "notes": self.notes,
            "version_or_checkpoint": self.version_or_checkpoint,
            "restrictions": self.restrictions,
            "verification_date": self.verification_date,
            "deployment_mode": self.deployment_mode,
            "hindi_support": self.hindi_support,
            "kannada_support": self.kannada_support,
            "vram_estimate_mb": self.vram_estimate_mb,
        }


class ModelLicenseRegistry:
    """
    Registry for inspecting model licenses and flagging research-only checkpoints.
    Enforces compliance with ISO/IEC 5230 OpenChain open-source standards.
    """

    MODELS: Dict[str, ModelLicenseEntry] = {
        "faster_whisper_base": ModelLicenseEntry(
            model_name="Faster-Whisper (Base / Medium / Large-v3)",
            component="asr",
            source_repository="https://github.com/SYSTRAN/faster-whisper",
            training_dataset="OpenAI Whisper Corpus (680,000 hrs multilingual audio)",
            license_type="MIT License / Apache 2.0 (CTranslate2)",
            code_license="MIT License",
            weights_license="MIT License (OpenAI Whisper Weights)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to Systran and OpenAI Whisper team required",
            local_checkpoint_path="models/checkpoints/faster-whisper",
            notes="Highly optimized CTranslate2 INT8/FP16 speech recognition engine. Approved for commercial deployment.",
            version_or_checkpoint="small / base",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial",
            hindi_support=False,
            kannada_support=False,
            vram_estimate_mb=480.0,
            commercial_classification="Commercially permitted",
        ),
        "nllb_200_distilled": ModelLicenseEntry(
            model_name="NLLB-200-Distilled-600M",
            component="translation",
            source_repository="https://huggingface.co/facebook/nllb-200-distilled-600M",
            training_dataset="NLLB Parallel Corpus / CCMatrix (Meta AI)",
            license_type="CC-BY-NC-4.0 / Meta Non-Commercial Research License",
            code_license="MIT License (Transformers / fairseq wrapper)",
            weights_license="CC-BY-NC-4.0 (Non-Commercial Weights)",
            permitted_use="research_and_educational",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Meta AI (Goyal et al., 2022) required",
            local_checkpoint_path="models/checkpoints/nllb-200-distilled-600M",
            notes="Restricted to research/academic mode under CC-BY-NC 4.0. In commercial mode, CommercialTranslationProvider or IndicTrans2 (MIT) is used.",
            version_or_checkpoint="nllb-200-distilled-600M",
            restrictions="Non-Commercial use only (Meta CC-BY-NC 4.0)",
            verification_date="2026-10-05",
            deployment_mode="academic_only",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=1177.2,
            commercial_classification="Research-only",
        ),
        "commercial_translation_opus": ModelLicenseEntry(
            model_name="OPUS-MT / MarianMT Translation Provider",
            component="translation",
            source_repository="https://huggingface.co/Helsinki-NLP",
            training_dataset="OPUS Multilingual Parallel Corpus",
            license_type="CC-BY-4.0 / Apache-2.0",
            code_license="MIT / Apache-2.0",
            weights_license="CC-BY-4.0",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to Tiedemann et al. (OPUS project) required",
            local_checkpoint_path=None,
            notes="Permissively licensed open translation models; opus-mt-en-dra requires >>kan<< target language token for Kannada.",
            version_or_checkpoint="opus-mt-en-hi / opus-mt-en-dra",
            restrictions="None (Permissive Attribution)",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=320.0,
            commercial_classification="Commercially permitted",
        ),
        "acoustic_diarization": ModelLicenseEntry(
            model_name="Local Acoustic Clustering Diarizer",
            component="diarization",
            source_repository="Internal Engine / scikit-learn",
            training_dataset="Algorithmic DSP / MFCC & Spectral Features",
            license_type="BSD-3-Clause",
            code_license="BSD-3-Clause",
            weights_license="Algorithmic DSP (No pretrained neural weights)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Standard BSD notice",
            local_checkpoint_path=None,
            notes="Local volume-invariant vocal-tract clustering with silhouette optimization and uncertainty flags. 100% commercially permitted.",
            version_or_checkpoint="1.1.0",
            restrictions="None",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted",
        ),
        "pyannote_diarization": ModelLicenseEntry(
            model_name="pyannote/speaker-diarization-community-1 (and 3.1)",
            component="diarization",
            source_repository="https://github.com/pyannote/pyannote-audio",
            training_dataset="VoxCeleb, DIHARD, AMI, AISHELL, VoxConverse, MSDWild",
            license_type="MIT License (Code) / CC-BY-4.0 (community-1 Weights) / Gated HF Access",
            code_license="MIT License",
            weights_license="CC-BY-4.0 (community-1) / MIT + Gated HF acceptance",
            permitted_use="commercial_and_research",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Attribution to Herve Bredin / pyannote.audio team (CC-BY-4.0)",
            local_checkpoint_path=None,
            notes="Pretrained speaker diarization pipeline; pyannote/speaker-diarization-community-1 is CC-BY-4.0 and commercially usable with attribution once HF gated terms are accepted.",
            version_or_checkpoint="community-1 / 3.1",
            restrictions="Gated HuggingFace token & terms acceptance required",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=850.0,
            commercial_classification="Commercially permitted with conditions",
        ),
        "speechbrain_ecapa": ModelLicenseEntry(
            model_name="SpeechBrain ECAPA-TDNN Speaker Verification",
            component="diarization",
            source_repository="https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb",
            training_dataset="VoxCeleb1 & VoxCeleb2 (speaker embeddings)",
            license_type="Apache-2.0",
            code_license="Apache-2.0",
            weights_license="Apache-2.0 (Verify underlying VoxCeleb downstream redistribution policy)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to SpeechBrain team (Apache-2.0)",
            local_checkpoint_path=None,
            notes="Evaluated open speaker embedding model; requires speechbrain package installation.",
            version_or_checkpoint="spkrec-ecapa-voxceleb",
            restrictions="Requires speechbrain runtime dependency",
            verification_date="2026-11-19",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=320.0,
            commercial_classification="Commercially permitted",
        ),
        "indic_tts_fastpitch": ModelLicenseEntry(
            model_name="AI4Bharat Indic-TTS FastPitch / HiFi-GAN",
            component="tts",
            source_repository="https://github.com/AI4Bharat/Indic-TTS",
            training_dataset="IndicTTS Multilingual Database (IIT Madras / AI4Bharat)",
            license_type="MIT License / CC-BY-4.0",
            code_license="MIT License",
            weights_license="CC-BY-4.0 (Verify release terms & check IITM dataset terms for redistribution)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to AI4Bharat and IIT Madras Donlab",
            local_checkpoint_path="models/checkpoints/indic_tts",
            notes="Supports Hindi and Kannada FastPitch + HiFi-GAN single/two-speaker voices. Local checkpoints are NOT bundled in workspace yet.",
            version_or_checkpoint="v1.0",
            restrictions="Requires downloading local model checkpoints + Coqui TTS runtime",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=650.0,
            commercial_classification="Commercially permitted with conditions",
        ),
        "gtts_fallback": ModelLicenseEntry(
            model_name="gTTS (Google Translate TTS Wrapper)",
            component="tts",
            source_repository="https://github.com/pndurette/gTTS",
            training_dataset="Google TTS Service Endpoint",
            license_type="MIT License (Wrapper) / Google ToS",
            code_license="MIT License",
            weights_license="Cloud Endpoint (Requires Google Cloud Text-to-Speech API for Commercial SLA)",
            permitted_use="evaluation_and_development",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="None for wrapper",
            local_checkpoint_path=None,
            notes="Requires official Google Cloud Text-to-Speech API key for high-volume commercial production.",
            version_or_checkpoint="2.5.1",
            restrictions="Commercial use requires Google Cloud Speech API subscription",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted with conditions",
        ),
        "indic_f5": ModelLicenseEntry(
            model_name="AI4Bharat IndicF5 (Zero-Shot Multilingual Indic TTS)",
            component="tts",
            source_repository="https://github.com/AI4Bharat/IndicF5",
            training_dataset="Rasa / IndicVoices-R (1,417 hours studio & expressive Indic speech)",
            license_type="MIT License (Code) / CC-BY-NC-4.0 or Gated HF Model Weights (Verify Commercial Rights)",
            code_license="MIT License",
            weights_license="Gated HuggingFace Repository (Review Required for Commercial Deployment)",
            permitted_use="research_and_evaluation",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Cite AI4Bharat IndicF5 (Praveen S et al., 2025)",
            local_checkpoint_path=None,
            notes="Supports 11 Indian languages including both Hindi and Kannada with zero-shot reference-audio speaker conditioning. Requires gated HF_TOKEN & f5_tts runtime.",
            version_or_checkpoint="ai4bharat/IndicF5",
            restrictions="Gated HF access; verify weight terms for commercial redistribution",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=1800.0,
            commercial_classification="Restricted",
        ),
        "edge_tts_neural": ModelLicenseEntry(
            model_name="Microsoft Edge Neural TTS (via edge-tts client)",
            component="tts",
            source_repository="https://github.com/rany2/edge-tts",
            training_dataset="Microsoft Azure Neural Voice Service",
            license_type="LGPL-3.0 (Client) / Microsoft Online Service Terms (Non-Commercial / Evaluation Only without Azure Speech SLA)",
            code_license="LGPL-3.0",
            weights_license="Cloud SaaS Service (Requires Azure AI Speech API Subscription for Commercial SLA)",
            permitted_use="evaluation_and_development",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Microsoft Azure Cognitive Services Speech attribution where applicable",
            local_checkpoint_path=None,
            notes="Supports Hindi (MadhurNeural, SwaraNeural) and Kannada (GaganNeural, SapnaNeural) over cloud endpoint. Runs via CPU/network; commercial SaaS deployment requires paid Azure Speech Services subscription.",
            version_or_checkpoint="cloud-v1",
            restrictions="Requires Azure Speech Service commercial tier for production SLA",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted with conditions",
        ),
        "indic_trans_2": ModelLicenseEntry(
            model_name="AI4Bharat IndicTrans2 (en-indic-200M / 1B)",
            component="translation",
            source_repository="https://github.com/AI4Bharat/IndicTrans2",
            training_dataset="BPCC (Bharat Parallel Corpus Collection)",
            license_type="MIT License (Code & Weights per AI4Bharat release)",
            code_license="MIT License",
            weights_license="MIT License",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Cite Gala et al., TMLR 2023 (IndicTrans2)",
            local_checkpoint_path=None,
            notes="Best-in-class open commercially permissive En->Hi & En->Kn translation candidate (~211M-1B params); dist-200M fits comfortably in ~700 MB VRAM (FP16).",
            version_or_checkpoint="ai4bharat/indictrans2-en-indic-dist-200M",
            restrictions="Requires IndicTransTokenizer / Sarvam/AI4Bharat preprocessing package",
            verification_date="2026-11-17",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=700.0,
            commercial_classification="Commercially permitted",
        ),
        "xtts_v2_cloning": ModelLicenseEntry(
            model_name="Coqui XTTS-v2 Multi-Speaker Voice Cloning",
            component="voice_cloning",
            source_repository="https://huggingface.co/coqui/XTTS-v2",
            training_dataset="Multi-speaker audio corpus",
            license_type="Coqui Public Model License (CPML - Non-Commercial)",
            code_license="MPL-2.0",
            weights_license="CPML (Non-Commercial unless Coqui Enterprise license held)",
            permitted_use="research_and_educational",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Coqui AI required",
            local_checkpoint_path=None,
            notes="Supports Hindi ONLY (NO native Kannada support). Strictly restricted to non-commercial research use under CPML and requires explicit speaker consent.",
            version_or_checkpoint="v2.0.2",
            restrictions="CPML Non-Commercial Research Restriction; No Kannada Support",
            verification_date="2026-10-05",
            deployment_mode="academic_only",
            hindi_support=True,
            kannada_support=False,
            vram_estimate_mb=2200.0,
            commercial_classification="Research-only",
        ),
        "yunet_face_detector": ModelLicenseEntry(
            model_name="OpenCV Zoo YuNet Face Detector (2023mar)",
            component="face_detection",
            source_repository="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet",
            training_dataset="WIDER FACE",
            license_type="MIT License (Code) / Apache-2.0 (Model Weights)",
            code_license="MIT License",
            weights_license="Apache-2.0",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Attribution to OpenCV Zoo / Shiqi Yu (Apache-2.0)",
            local_checkpoint_path="models/checkpoints/face_detection_yunet_2023mar.onnx",
            notes="Permissively licensed lightweight multi-face detector running via OpenCV DNN.",
            version_or_checkpoint="face_detection_yunet_2023mar",
            restrictions="None (Apache-2.0)",
            verification_date="2026-11-19",
            deployment_mode="academic_and_commercial",
            hindi_support=True,
            kannada_support=True,
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted",
        ),
        "wav2lip_sd_gan": ModelLicenseEntry(
            model_name="Wav2Lip-SD-GAN (Lip-Sync Neural Synthesizer)",
            component="lipsync",
            source_repository="https://github.com/Rudrabha/Wav2Lip",
            training_dataset="LRS2 (Lip Reading Sentences 2 - BBC Dataset, Oxford/Imperial)",
            license_type="Non-Commercial Academic Research License",
            code_license="Non-Commercial Academic Research (No commercial redistribution)",
            weights_license="Non-Commercial Research Only (Oxford LRS2 Dataset Restriction)",
            permitted_use="research_and_evaluation_only",
            commercial_status="NON_COMMERCIAL",
            attribution_requirement="Attribution to Prajwal et al., ACM Multimedia 2020",
            local_checkpoint_path="models/checkpoints/Wav2Lip-SD-GAN.pt",
            notes="Trained on Oxford LRS2 BBC video corpus. Non-commercial research license applies to pre-trained weights.",
            version_or_checkpoint="SD-GAN Checkpoint",
            restrictions="Non-Commercial Research Only (Oxford LRS2 Dataset Restriction)",
            verification_date="2026-10-05",
            deployment_mode="academic_only",
            vram_estimate_mb=356.0,
            commercial_classification="Research-only",
        ),
        "musetalk": ModelLicenseEntry(
            model_name="MuseTalk Latent Diffusion Lip-Sync (Tencent Lyra Lab)",
            component="lipsync",
            source_repository="https://github.com/TMElyralab/MuseTalk",
            training_dataset="HDTF / VFHQ / Multilingual Video Corpora",
            license_type="MIT License (Code) / Non-Commercial (InsightFace Dependency)",
            code_license="MIT License",
            weights_license="Mixed: Non-Commercial InsightFace buffalo_l + CreativeML Open RAIL-M SD-VAE",
            permitted_use="research_and_evaluation_only",
            commercial_status="REVIEW_REQUIRED",
            attribution_requirement="Attribution to Tencent Music / Lyra Lab required",
            local_checkpoint_path="models/checkpoints/musetalk",
            notes="MuseTalk code is MIT; however, default facial landmark detector relies on InsightFace buffalo_l (Non-Commercial). High VRAM footprint (5.5GB-7GB).",
            version_or_checkpoint="v0.0.1",
            restrictions="InsightFace Non-Commercial Dependency",
            verification_date="2026-10-05",
            deployment_mode="academic_only",
            vram_estimate_mb=6200.0,
            commercial_classification="Restricted",
        ),
        "commercial_lipsync_safe": ModelLicenseEntry(
            model_name="Commercial Lip-Sync Provider (Audio-Sync Video Compositor)",
            component="lipsync",
            source_repository="DubSync AI Commercial Engine",
            training_dataset="Permissively Cleared Audio/Visual Alignment Canvas",
            license_type="Apache-2.0 / Permissive",
            code_license="Apache-2.0",
            weights_license="Algorithmic Compositor (No third-party neural weights)",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="DubSync AI Attribution",
            local_checkpoint_path=None,
            notes="Permitted commercial provider. Uses zero-drift audio-synchronized compositing without unlicensed neural checkpoints.",
            version_or_checkpoint="1.0.0",
            restrictions="None",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial",
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted",
        ),
        "commercial_neural_lipsync": ModelLicenseEntry(
            model_name="Commercial Neural Lip-Sync Provider (Licensed Checkpoint / API)",
            component="lipsync",
            source_repository="Enterprise Neural Viseme Engine / External SLA",
            training_dataset="Commercially Cleared Video Diffusion Corpus",
            license_type="Enterprise Commercial SLA / Proprietary",
            code_license="Proprietary Commercial Integration",
            weights_license="Enterprise Commercial SLA Required",
            permitted_use="commercial_and_research",
            commercial_status="PERMITTED",
            attribution_requirement="Commercial Attribution",
            local_checkpoint_path=None,
            notes="Commercially cleared neural lip-sync engine requiring enterprise SLA or self-trained permissive weights.",
            version_or_checkpoint="Enterprise v1",
            restrictions="Requires cleared enterprise weights or commercial API contract",
            verification_date="2026-10-05",
            deployment_mode="academic_and_commercial",
            vram_estimate_mb=0.0,
            commercial_classification="Commercially permitted with conditions",
        )
    }

    _ALIASES: Dict[str, str] = {
        "opus_mt_commercial": "commercial_translation_opus",
        "opus_mt": "commercial_translation_opus",
        "opus": "commercial_translation_opus",
        "commercial_translation": "commercial_translation_opus",
        "indic_tts_commercial": "indic_tts_fastpitch",
        "indic_tts": "indic_tts_fastpitch",
        "commercial_audio_sync_safe": "commercial_lipsync_safe",
        "commercial_lipsync": "commercial_lipsync_safe",
        "commercial_compositor": "commercial_lipsync_safe",
        "pyannote_diarization_31": "pyannote_diarization",
        "pyannote": "pyannote_diarization",
        "faster_whisper": "faster_whisper_base",
        "whisper": "faster_whisper_base",
        "nllb": "nllb_200_distilled",
        "wav2lip": "wav2lip_sd_gan",
        "licensed_local": "commercial_neural_lipsync",
        "yunet": "yunet_face_detector",
        "speechbrain": "speechbrain_ecapa",
        "ecapa": "speechbrain_ecapa",
    }

    @classmethod
    def classify_status(cls, commercial_status: str) -> str:
        """Maps legacy status strings onto the 5-tier Prompt 9 commercial classification taxonomy."""
        st = (commercial_status or "").upper().strip()
        if st in ("PERMITTED", "COMMERCIAL", "COMMERCIALLY_CLEARED"):
            return "Commercially permitted"
        if st in ("REVIEW_REQUIRED", "GATED"):
            return "Commercially permitted with conditions"
        if st in ("NON_COMMERCIAL", "RESEARCH_ONLY"):
            return "Research-only"
        if st == "RESTRICTED":
            return "Restricted"
        return "Unknown"

    @classmethod
    def classify_commercial_tier(cls, key: str) -> str:
        """Returns the official 5-tier Prompt 9 commercial licensing classification for a model key."""
        entry = cls.get_model_entry(key)
        if not entry:
            return "Unknown"
        return entry.commercial_classification or cls.classify_status(entry.commercial_status)

    @classmethod
    def get_model_entry(cls, key: str) -> Optional[ModelLicenseEntry]:
        norm_key = (key or "").lower().strip()
        canonical_key = cls._ALIASES.get(norm_key, norm_key)
        return cls.MODELS.get(canonical_key)

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        return [m.to_dict() for m in cls.MODELS.values()]

    @classmethod
    def verify_deployment_compliance(cls, deployment_mode: str, component: str, model_key: str) -> Tuple[bool, Optional[str]]:
        """
        Verifies whether a model can be executed in the requested deployment mode.
        Blocks Research-only, Restricted, and Unknown models in commercial mode.
        Returns (is_compliant, error_message).
        """
        entry = cls.get_model_entry(model_key)
        if not entry:
            return False, f"Model key '{model_key}' is not registered in ModelLicenseRegistry or has Unknown commercial status."

        mode = deployment_mode.lower().strip()
        if mode == "commercial":
            status = entry.commercial_status.upper()
            tier = entry.commercial_classification or cls.classify_status(status)
            if status in ("NON_COMMERCIAL", "RESEARCH_ONLY", "RESTRICTED") or tier in ("Research-only", "Restricted"):
                return False, (
                    f"Current {component} checkpoint '{entry.model_name}' (Tier: {tier}, License: {entry.license_type}) "
                    f"is restricted for commercial use ({entry.notes or entry.restrictions}). "
                    f"Please configure a commercially permitted {component} model or set DEPLOYMENT_MODE=academic."
                )
            elif status == "UNKNOWN" or tier == "Unknown":
                return False, (
                    f"Model '{entry.model_name}' has Unknown commercial license status and cannot be deployed in commercial mode."
                )
            elif status in ("REVIEW_REQUIRED", "GATED") or tier == "Commercially permitted with conditions":
                logger.warning(
                    f"Model '{entry.model_name}' requires commercial conditions compliance: {entry.notes}"
                )
                return True, None

        return True, None

    @classmethod
    def get_commercial_status_summary(cls) -> Dict[str, Any]:
        """Summarizes commercial readiness across all integrated models."""
        permitted = []
        review_required = []
        non_commercial = []

        for key, entry in cls.MODELS.items():
            status = entry.commercial_status.upper()
            if status in ("PERMITTED", "COMMERCIAL", "COMMERCIALLY_CLEARED"):
                permitted.append(entry.model_name)
            elif status in ("REVIEW_REQUIRED", "GATED"):
                review_required.append({
                    "model_name": entry.model_name,
                    "component": entry.component,
                    "status": entry.commercial_status,
                    "reason": entry.notes
                })
            else:
                non_commercial.append({
                    "model_name": entry.model_name,
                    "component": entry.component,
                    "status": entry.commercial_status,
                    "reason": entry.notes
                })

        return {
            "total_models": len(cls.MODELS),
            "permitted_count": len(permitted),
            "review_required_count": len(review_required),
            "non_commercial_count": len(non_commercial),
            "permitted_models": permitted,
            "review_required_models": review_required,
            "non_commercial_models": non_commercial
        }


# Global singleton instance
model_license_registry = ModelLicenseRegistry()

