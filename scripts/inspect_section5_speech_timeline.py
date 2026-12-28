import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
import soundfile as sf

from services.audio_extractor import AudioExtractorService
from services.asr_service import ASRService
from services.diarization_service import SpeakerDiarizationService
from services.vad_service import VADService
from services.timing_aligner import TimingAlignerService

def main():
    video_path = Path("test_videos/section4b_dual_face_real4.mp4")
    if not video_path.exists():
        print(f"Error: {video_path} not found")
        sys.exit(1)

    out_dir = Path("temp/section5_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = str(out_dir / "real4_audio_16k.wav")

    extractor = AudioExtractorService()
    extractor.extract_audio(str(video_path), audio_path)

    info = sf.info(audio_path)
    print(f"Extracted audio: {info.samplerate}Hz, {info.channels}ch, {info.duration:.2f}s, {info.frames} frames")

    # ASR + Diarization
    asr = ASRService()
    diar = SpeakerDiarizationService()
    trans_res = asr.transcribe_full(audio_path, accent="universal")
    asr_segs = trans_res.to_segments_list()
    diar_segs = diar.diarize(audio_path, asr_segs)
    asr_segs = diar.assign_speakers_to_asr_segments(asr_segs, diar_segs)

    print(f"Total ASR segments: {len(asr_segs)}")
    for s in asr_segs:
        print(f"  [{s['start']:.2f} - {s['end']:.2f}] {s.get('speaker_id')}: \"{s.get('text')}\"")

    # VAD extraction
    vad = VADService(sample_rate=16000, mode=2)
    speech_regions, silence_regions, total_dur = vad.detect_speech_and_silence(audio_path)
    print(f"\nVAD detected {len(speech_regions)} speech regions and {len(silence_regions)} silence regions across {total_dur:.2f}s")
    for sil in silence_regions:
        print(f"  Silence [{sil.start:.2f}s - {sil.end:.2f}s] Duration: {sil.duration:.2f}s")

    # Timing aligner segment timings
    aligner = TimingAlignerService(target_sample_rate=16000, vad_service=vad)
    planned = aligner.calculate_segment_timings(asr_segs, total_duration=info.duration, original_audio_path=audio_path)
    print(f"\nCalculated {len(planned)} segment alignments:")
    for p in planned:
        print(f"  Seg {p.segment_id}: start={p.original_start:.2f}s, end={p.original_end:.2f}s, dur={p.original_duration:.2f}s, pause_before={p.pause_before:.2f}s, pause_after={p.pause_after:.2f}s")

if __name__ == "__main__":
    main()
