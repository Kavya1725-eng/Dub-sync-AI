import os
import json
import subprocess
from pathlib import Path
from gtts import gTTS

from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService

def main():
    temp_dir = Path("temp") / "asr_demo"
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate English speech audio clip
    speech_text = "Welcome everyone to the DubSync AI demonstration. We are converting English video lectures into multilingual synchronized streams."
    tts = gTTS(text=speech_text, lang="en")
    tts_mp3 = temp_dir / "tts_sample.mp3"
    tts.save(str(tts_mp3))

    # 2. Create sample video combining synthetic test frames and speech audio via FFmpeg
    extractor = AudioExtractorService()
    ffmpeg_exe = extractor.get_ffmpeg_executable()
    sample_video = temp_dir / "lecture_sample.mp4"

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "lavfi", "-i", "testsrc=duration=7:size=640x360:rate=25",
        "-i", str(tts_mp3),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        str(sample_video)
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    print(f"[1] Sample video created: {sample_video} ({os.path.getsize(sample_video)} bytes)")

    # 3. Extract 16kHz mono WAV using Video Preprocessing Module
    extracted_wav = temp_dir / "extracted_lecture.wav"
    extractor.extract_audio(str(sample_video), str(extracted_wav))
    print(f"[2] 16kHz mono WAV extracted: {extracted_wav} ({os.path.getsize(extracted_wav)} bytes)")

    # 4. Transcribe with Faster-Whisper ASR
    asr = ASRService(model_size="base")
    json_output = temp_dir / "transcription.json"
    result = asr.transcribe_full(str(extracted_wav), accent="universal", output_json_path=str(json_output))

    print("\n" + "="*60)
    print("DUBSYNC AI - TIMESTAMPED TRANSCRIPT RESULT")
    print("="*60)
    print(f"Detected Language: {result.language.upper()} ({result.language_probability*100:.1f}% confidence)")
    print(f"Total Duration: {result.duration:.2f}s")
    print(f"Full Text: \"{result.full_text}\"\n")

    print("STRUCTURED SEGMENTS LIST:")
    print(json.dumps(result.to_segments_list(), indent=2))
    print("="*60)

if __name__ == "__main__":
    main()
