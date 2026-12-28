# DubSync AI: Lip-Sync Oriented Automatic Video Dubbing System with Pause Alignment

[![Project Scope: VTU BE Major Project](https://img.shields.io/badge/Project-VTU%20BE%207th%20Sem%20Major-blue)](https://vtu.ac.in)
[![Architecture: Monolithic Flask](https://img.shields.io/badge/Architecture-Monolithic%20Flask%203-green)](https://flask.palletsprojects.com)
[![Deployment: Azure Ready](https://img.shields.io/badge/Cloud-Microsoft%20Azure%20Ready-0078D4)](https://azure.microsoft.com)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB)](https://python.org)

## 📌 1. Project Purpose & Scope

**DubSync AI** is a state-of-the-art **monolithic Python AI web application** developed as a **BE 7th-Semester VTU Major Project**.

### Core Objective
To translate English educational, technical, and multimedia videos into **Hindi** and **Kannada** while solving the critical audio-visual dissonance in traditional dubbing:
1. **Accented English Transcription**: Recognizes American, British, and Indian English accents using Faster-Whisper with word/phoneme-level timestamps.
2. **Context-Aware Translation**: Translates text using Meta's NLLB-200 neural machine translation model.
3. **Voice Activity & Pause Alignment**: Detects speaker pauses using WebRTC VAD and Librosa, aligning translated speech duration to match the original pauses.
4. **Lip Synchronization**: Uses Wav2Lip to synchronize the speaker's facial lip movements to match the synthesized target language audio.

---

## 🏛️ 2. Monolithic Architecture

The application is structured as a clean, single-codebase **Flask Monolith** designed for seamless local development and eventual production deployment on **Microsoft Azure** (Azure App Service / Azure Virtual Machines / Azure Database for PostgreSQL).

```
DubSync AI/
├── app.py                     # Application Factory (create_app), error handlers & CLI
├── config.py                  # Environment-based configuration (Dev, Test, Azure Prod)
├── requirements.txt           # Monolith dependencies
├── .env.example               # Environment variables template
├── .env                       # Local environment variables
│
├── database/                  # Database management layer
│   ├── __init__.py
│   └── db.py                  # SQLAlchemy instance & DB initialization
│
├── models/                    # Data models (SQLAlchemy ORM)
│   ├── __init__.py
│   ├── user.py                # User account, authentication & password hashing
│   └── job.py                 # DubbingJob & JobStepLog execution tracking
│
├── routes/                    # Flask Blueprint controllers
│   ├── __init__.py
│   ├── main_routes.py         # Home (/), About (/about), Articles (/articles)
│   ├── auth_routes.py         # Login, Register, Logout, Dashboard
│   ├── dubbing_routes.py      # Upload Studio, Job Details, History, Downloads
│   └── api_routes.py          # REST endpoints for upload & live job status polling
│
├── services/                  # AI Pipeline Service Modules (Monolithic AI layer)
│   ├── __init__.py
│   ├── audio_extractor.py     # FFmpeg / MoviePy 16kHz mono WAV extraction
│   ├── asr_service.py         # Faster-Whisper English speech-to-text with timestamps
│   ├── vad_service.py         # WebRTC VAD & Librosa pause/silence detection
│   ├── translator_service.py  # NLLB-200 Neural Machine Translation (EN -> HI / KN)
│   ├── tts_service.py         # gTTS / Neural TTS target speech synthesis
│   ├── timing_aligner.py      # Audio duration & pause timing alignment
│   ├── lipsync_service.py     # Wav2Lip PyTorch lip synchronization
│   └── pipeline_orchestrator.py # End-to-end pipeline manager with live DB logging
│
├── utils/                     # Shared helpers & utilities
│   ├── __init__.py
│   ├── validators.py          # Video format, size, language & accent validators
│   ├── file_utils.py          # Filename sanitization, paths, temporary file cleanup
│   ├── logger.py              # Centralized logging setup
│   └── security.py            # Password hashing & token generation
│
├── templates/                 # Jinja2 HTML templates
│   ├── base.html              # Base layout with theme toggle & glassmorphic UI
│   ├── index.html             # Landing page with interactive hero & features
│   ├── upload.html            # SyncStudio upload & pipeline visualizer
│   ├── dashboard.html         # User workspace & job summary metrics
│   ├── job_detail.html        # Real-time job progress polling & video player
│   ├── history.html           # Historical compilations & research metrics
│   ├── about.html             # Project details & technology badges
│   ├── articles.html          # Knowledge Hub & research deep dives
│   ├── auth/                  # Login & registration views
│   └── errors/                # Custom 404 and 500 error pages
│
├── static/                    # Static assets
│   ├── css/style.css          # Vanilla CSS design system (Dark & Light modes)
│   ├── js/main.js             # Interactive client-side scripts & API polling
│   └── images/                # Logo and visual branding assets
│
├── uploads/                   # Secure storage for uploaded source videos
├── outputs/                   # Storage for final dubbed & lip-synced MP4 videos
├── temp/                      # Intermediate audio chunks, transcripts & alignments
├── logs/                      # Structured system execution logs
└── tests/                     # Unit & integration test suite
    ├── __init__.py
    ├── test_app.py            # App factory & config tests
    ├── test_models.py         # Model & authentication tests
    └── test_routes.py         # Route & API validation tests
```

---

## ⚡ 3. Planned AI Pipeline Workflow

```mermaid
flowchart TD
    A[Input English Video (.mp4 / .webm)] --> B[1. Audio Extractor (FFmpeg/MoviePy)]
    B --> C[16kHz Mono Audio WAV]
    C --> D[2. Faster-Whisper ASR]
    D -->|Transcripts & Timestamps| E[3. NLLB-200 Translator]
    C --> F[4. WebRTC VAD & Librosa]
    F -->|Pause & Silence Map| G[5. Timing & Pause Aligner]
    E -->|Hindi / Kannada Text| H[6. Speech Synthesis (TTS)]
    H -->|Raw Speech Chunks| G
    G -->|Duration Aligned Dubbed Audio| I[7. Wav2Lip GAN Lip-Sync]
    A --> I
    I --> J[8. Final Dubbed Video with Realistic Lip Sync]
```

1. **Source Video Upload**: Validates video duration (< 120s), size (< 50MB), English accent (`american`, `british`, `indian`), and target language (`hi`, `kn`).
2. **Audio Extraction**: Extracts 16kHz mono WAV audio stream using FFmpeg.
3. **Speech Recognition**: Faster-Whisper transcribes English speech with word and sentence level timestamps.
4. **Pause Detection**: WebRTC VAD and Librosa analyze audio energy to isolate natural silence/pause intervals.
5. **Neural Translation**: Meta NLLB-200 translates segment text to Hindi (`hin_Deva`) or Kannada (`kan_Knda`).
6. **Speech Synthesis**: gTTS / neural TTS synthesizes target language audio.
7. **Timing Alignment**: Audio chunks are stretched/aligned to fit source speech segments, preserving natural speaker pauses.
8. **Lip Synchronization**: Wav2Lip aligns video mouth movements with target audio.

---

## ⚙️ 4. Setup & Installation

### Prerequisites
- Python 3.10, 3.11, or 3.12
- FFmpeg installed and available on system PATH
- Git

### 1. Clone the repository
```bash
git clone <repository-url>
cd "DubSync AI"
```

### 2. Create and activate a Virtual Environment
```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and adjust configuration:
```bash
cp .env.example .env
```

---

## 🔑 5. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `FLASK_ENV` | `development` | Environment mode (`development`, `testing`, `production`) |
| `SECRET_KEY` | *(Random in Dev)* | Session encryption key (Must be set in production) |
| `DATABASE_URL` | `sqlite:///database/dubsync.db` | SQLAlchemy database URI (SQLite in Dev, PostgreSQL in Azure) |
| `UPLOAD_FOLDER` | `uploads` | Directory for uploaded videos |
| `OUTPUT_FOLDER` | `outputs` | Directory for compiled dubbed videos |
| `TEMP_FOLDER` | `temp` | Directory for intermediate audio/video artifacts |
| `MAX_CONTENT_LENGTH` | `52428800` (50MB) | Max video upload payload size |
| `MAX_VIDEO_DURATION_SECONDS` | `120` | Max duration of input video |
| `WHISPER_MODEL_SIZE` | `base` | Faster-Whisper model size (`tiny`, `base`, `small`, `medium`) |
| `NLLB_MODEL_NAME` | `facebook/nllb-200-distilled-600M` | NLLB translation model identifier |
| `USE_CUDA` | `false` | Enable GPU acceleration if CUDA is available |
| `DEVICE` | `cpu` | Inference device (`cpu` or `cuda`) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## 🚀 6. Development Commands

### Initialize Database
```bash
flask --app app.py init-db
```

### Run Development Server
```bash
python app.py
```
*Application runs at: `http://127.0.0.1:5000`*

### Run Test Suite
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## ☁️ 7. Microsoft Azure Production Deployment Architecture

When deploying to Azure:
1. **Web App Hosting**: Azure App Service (Linux Python runtime) with Gunicorn:
   ```bash
   gunicorn --bind=0.0.0.0:8000 --workers=4 "app:create_app()"
   ```
2. **Database**: Azure Database for PostgreSQL Flexible Server. Set `DATABASE_URL=postgresql://<user>:<pwd>@<host>:5432/<dbname>?sslmode=require`.
3. **Storage**: Azure Blob Storage mounting or persistent managed disks for `uploads/` and `outputs/`.
