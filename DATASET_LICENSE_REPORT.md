# DubSync AI: Dataset Licensing, Governance & Attribution Report

**Version**: 1.0.0  
**Updated**: October 2026  
**Compliance Standards**: Open-Access Data Governance, Fair Use in ML Evaluation, Commercial Viability & Privacy Guardrails

---

## 1. Governance & Data Acquisition Policy

DubSync AI enforces a strict **Zero-Copyright Violation** and **Official-Source-Only** dataset governance policy. 

### Mandatory Rules Enforced:
1. **No Unauthorized Web Scraping**: All evaluation corpora are sourced directly from verified repositories (Hugging Face, OpenSLR, AI4Bharat, IIT Madras, University of Edinburgh).
2. **No Proprietary Movies or Private Recordings**: Video and audio datasets used for evaluation contain only public-domain, CC-licensed, or synthetically created audiovisual media with consent.
3. **No Arbitrary Gigabyte Downloads**: Only calibrated, lightweight evaluation benchmarks ($< 100\text{MB}$ each) are ingested to prevent storage bloat and ensure fast regression testing.
4. **Separation of Concerns**: Training, reference corpora, and held-out evaluation test splits remain strictly segregated to prevent data leakage and benchmark overfitting.

---

## 2. Dataset Registry & License Matrix

| Dataset Identifier | Primary Modality & Task | Official Source | License Type | Commercial Use | Storage Footprint | Languages | Evaluation Split |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`flores200_en_hi_kn`** | Translation (NLLB-200 Evaluation) | [facebook/flores (HuggingFace)](https://huggingface.co/datasets/facebook/flores) | `CC-BY-SA-4.0` | Permitted (Attribution & ShareAlike) | 15.0 MB | `en`, `hi`, `kn` | Devtest (1012 sentences/lang) |
| **`samanantar_en_hi_kn_samples`** | Entity & Number Preservation | [AI4Bharat Samanantar](https://ai4bharat.iitm.ac.in/samanantar) | `CC-BY-4.0` | Permitted (Attribution) | 25.0 MB | `en`, `hi`, `kn` | 500 test pairs/lang |
| **`librispeech_mini_test`** | English ASR (WER/CER) | [OpenSLR LibriSpeech](https://www.openslr.org/12) | `CC-BY-4.0` | Permitted (Open Access) | 50.0 MB | `en` (US/Clean) | 100 test utterances |
| **`indic_speech_en_in_eval`** | Indian-Accented English ASR | [AI4Bharat IndicSpeech](https://ai4bharat.iitm.ac.in/) | `CC-BY-4.0` | Permitted (Attribution) | 35.0 MB | `en` (Indian Accent) | 50 test utterances |
| **`ami_mini_diarization`** | Speaker Diarization (DER) | [Edinburgh AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | `CC-BY-4.0` | Permitted (Attribution) | 40.0 MB | `en` | 10 multi-speaker sessions |
| **`indictts_hi_kn_samples`** | Voice Synthesis (TTS Naturalness) | [IIT Madras Donlab IndicTTS](https://www.iitm.ac.in/donlab/indictts/) | `CC-BY-4.0` | Permitted (Attribution) | 60.0 MB | `hi`, `kn` | 60 reference clips (M/F) |
| **`dubsync_heldout_multicondition`** | End-to-End A/V & Lip Sync | [DubSync AI QA Benchmark](https://github.com/dubsync-ai) | `MIT License` | Permitted | 45.0 MB | `en`, `hi`, `kn` | 8 multi-condition videos |

---

## 3. Detailed Attribution & Citations

### 3.1 FLORES-200 Evaluation Benchmark
- **Authors**: Goyal, N., Gao, P., Chaudhary, V., et al. (Meta AI Research)
- **Title**: *The FLORES-101 / FLORES-200 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation*
- **Terms**: Evaluated strictly for measuring BLEU, chrF++, and semantic similarity across English-to-Hindi and English-to-Kannada translations.

### 3.2 Samanantar Parallel Corpus
- **Authors**: Ramesh, G., Kumar, S., Dabre, R., et al. (AI4Bharat, IIT Madras)
- **Title**: *Samanantar: The Largest Publicly Available Parallel Corpora Collection for 11 Indic Languages* (TACL 2022)
- **Terms**: Used for evaluating preservation of numbers, acronyms, and geographical named entities during translation.

### 3.3 LibriSpeech ASR Corpus
- **Authors**: Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (Johns Hopkins University)
- **Title**: *LibriSpeech: An ASR corpus based on public domain audio books* (ICASSP 2015)
- **Terms**: Public domain text read aloud, utilized for standard baseline WER and CER benchmarking in Faster-Whisper.

### 3.4 AMI Meeting Corpus
- **Authors**: Carletta, J., Ashby, S., Bourban, S., et al. (University of Edinburgh, IDIAP)
- **Title**: *The AMI Meeting Corpus: A Pre-announcement* (MLMI 2005)
- **Terms**: Annotated multi-speaker meeting interactions used to calculate Diarization Error Rate (DER), speaker confusion, and overlap tolerance.

### 3.5 IndicTTS Speech Database
- **Authors**: Baby, A., Thomas, A. L., Nishanthi, N. L., et al. (IIT Madras)
- **Title**: *Resources for Indian Languages: IndicTTS* (Interspeech 2016)
- **Terms**: High-quality studio recordings of Hindi and Kannada speakers, used for measuring pitch contour, duration bounds, and naturalness.

---

## 4. Safety, Privacy & Ethical Guardrails

1. **Non-Intrusive Profiling**: Speaker classification relies exclusively on acoustic audio properties (fundamental frequency $F_0$, spectral harmonics, formants). Visual tracks are used solely for face localization and bounding-box synchronization.
2. **Data Minimization**: Evaluation datasets are held in structured lightweight format within `datasets/processed/` and `datasets/manifests/`.
3. **No Biometric Identification**: Speaker tags (`SPEAKER_00`, `SPEAKER_01`) and Visual track IDs (`FACE_01`, `FACE_02`) are session-scoped and never mapped to external personal identity databases.
