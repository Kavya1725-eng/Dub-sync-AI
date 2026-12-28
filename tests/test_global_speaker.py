"""
DubSync AI - Global Speaker Identity & Voice Profile Test Suite
Module: tests/test_global_speaker.py

Verifies:
1. Voice profile generation ONCE per speaker across the complete 25-minute video.
2. Prevention of voice hopping across output segment boundaries (Part 1, Part 2, Part 3).
3. Mapping of speaker IDs to persistent global IDs:
   - SPEAKER_00 -> GLOBAL_SPEAKER_00 -> VOICE_PROFILE_00 -> FACE_TRACK_01
   - SPEAKER_01 -> GLOBAL_SPEAKER_01 -> VOICE_PROFILE_01 -> FACE_TRACK_02
4. Multi-speaker conversation test across 3 segments:
   - Speaker A in Part 1 -> Voice Profile A
   - Speaker B in Part 1 -> Voice Profile B
   - Speaker A in Part 2 -> Same Voice Profile A
   - Speaker B in Part 2 -> Same Voice Profile B
   - Speaker A in Part 3 -> Same Voice Profile A
5. Acoustic feature extraction and consent status tracking.
"""

import os
import pytest
import numpy as np
import soundfile as sf

from services.voice_cloning.voice_profile_service import VoiceProfileService, voice_profile_service
from services.voice_cloning.voice_clone_registry import VoiceCloneRegistry, voice_clone_registry
from services.global_timeline_service import global_timeline_service, GlobalTimelineEntry


@pytest.fixture
def sample_wav(tmp_path):
    """Generates a dummy 2-second 16kHz sine wave audio file for acoustic tests."""
    sr = 16000
    t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False)
    # 220Hz tone
    audio = 0.5 * np.sin(2 * np.pi * 220.0 * t)
    wav_path = str(tmp_path / "test_ref_audio.wav")
    sf.write(wav_path, audio.astype(np.float32), sr)
    return wav_path


def test_voice_profile_creation_and_caching(sample_wav):
    """Verify that voice profile is generated once and cached for the job."""
    job_id = "job-speaker-test-01"
    speaker_id = "SPEAKER_00"

    prof1 = voice_profile_service.create_global_voice_profile(
        job_id=job_id,
        speaker_id=speaker_id,
        reference_audio_path=sample_wav,
        target_language="hi",
        consent_status="authorized"
    )

    assert prof1.speaker_id == speaker_id
    assert prof1.consent_status == "authorized"
    assert prof1.embedding is not None
    assert len(prof1.embedding) == 32

    # Second call for the same job and speaker should return identical cached profile
    prof2 = voice_profile_service.create_global_voice_profile(
        job_id=job_id,
        speaker_id=speaker_id,
        reference_audio_path=sample_wav,
        target_language="hi"
    )
    assert prof1.voice_id == prof2.voice_id


def test_cross_segment_voice_identity_persistence(sample_wav):
    """
    Simulates a 25-minute video with 2 speakers speaking across Part 1, Part 2, Part 3.
    Verifies that Speaker A and Speaker B maintain identical voice IDs and profiles.
    """
    job_id = "job-multi-speaker-25m"
    spk_a = "SPEAKER_00"
    spk_b = "SPEAKER_01"

    # Step 1: Initialize global profiles
    prof_a = voice_profile_service.create_global_voice_profile(job_id, spk_a, sample_wav, "hi")
    prof_b = voice_profile_service.create_global_voice_profile(job_id, spk_b, sample_wav, "hi")

    map_a = voice_clone_registry.register_speaker(job_id, spk_a, prof_a, "FACE_TRACK_01", "hi")
    map_b = voice_clone_registry.register_speaker(job_id, spk_b, prof_b, "FACE_TRACK_02", "hi")

    assert map_a["global_speaker_id"] == "GLOBAL_SPEAKER_00"
    assert map_b["global_speaker_id"] == "GLOBAL_SPEAKER_01"
    assert map_a["face_track_id"] == "FACE_TRACK_01"
    assert map_b["face_track_id"] == "FACE_TRACK_02"

    # Step 2: Build Multi-Segment Global Timeline
    # Part 1: Spk A at 10s, Spk B at 300s
    # Part 2: Spk A at 700s, Spk B at 900s
    # Part 3: Spk A at 1300s
    asr_segments = [
        {"start": 10.0, "end": 20.0, "text": "Speaker A part 1", "speaker": spk_a},
        {"start": 300.0, "end": 310.0, "text": "Speaker B part 1", "speaker": spk_b},
        {"start": 700.0, "end": 710.0, "text": "Speaker A part 2", "speaker": spk_a},
        {"start": 900.0, "end": 910.0, "text": "Speaker B part 2", "speaker": spk_b},
        {"start": 1300.0, "end": 1310.0, "text": "Speaker A part 3", "speaker": spk_a}
    ]
    translations = [
        {"translated_text": "वक्ता ए भाग 1"},
        {"translated_text": "वक्ता बी भाग 1"},
        {"translated_text": "वक्ता ए भाग 2"},
        {"translated_text": "वक्ता बी भाग 2"},
        {"translated_text": "वक्ता ए भाग 3"}
    ]

    all_speakers = voice_clone_registry.get_all_speakers_for_job(job_id)
    timeline = global_timeline_service.build_global_timeline(
        job_id=job_id,
        asr_segments=asr_segments,
        translations=translations,
        speaker_mappings=all_speakers
    )

    assert len(timeline) == 5

    # Check Spk A voice consistency
    spk_a_entries = [e for e in timeline if e.speaker_id == spk_a]
    assert len(spk_a_entries) == 3
    spk_a_voice_ids = set(e.voice_profile_id for e in spk_a_entries)
    assert len(spk_a_voice_ids) == 1, "Speaker A must maintain the exact same voice ID across all parts."

    # Check Spk B voice consistency
    spk_b_entries = [e for e in timeline if e.speaker_id == spk_b]
    assert len(spk_b_entries) == 2
    spk_b_voice_ids = set(e.voice_profile_id for e in spk_b_entries)
    assert len(spk_b_voice_ids) == 1, "Speaker B must maintain the exact same voice ID across all parts."

    # Verify partitions isolation
    partitions = global_timeline_service.compute_partitions(1500.0)
    assert len(partitions) == 3

    p1_entries = global_timeline_service.get_entries_for_partition(job_id, partitions[0])
    p2_entries = global_timeline_service.get_entries_for_partition(job_id, partitions[1])
    p3_entries = global_timeline_service.get_entries_for_partition(job_id, partitions[2])

    assert len(p1_entries) == 2  # (10s, 300s)
    assert len(p2_entries) == 2  # (700s, 900s)
    assert len(p3_entries) == 1  # (1300s)

    # Clean up
    voice_profile_service.clear_job_profiles(job_id)
    voice_clone_registry.clear_job(job_id)
    global_timeline_service.clear_job_timeline(job_id)
