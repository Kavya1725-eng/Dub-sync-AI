import sys
import json
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def trace_job(jid, name):
    base = Path('temp/jobs') / jid
    print('=' * 80)
    print(f'TRACE FOR {name} (Job: {jid})')
    print('=' * 80)
    
    if not base.exists():
        print(f"Directory {base} does not exist!")
        return

    spk_prof_file = base / 'speaker_profiles' / 'speaker_profiles.json'
    if spk_prof_file.exists():
        with open(spk_prof_file, 'r', encoding='utf-8') as f:
            spk_prof = json.load(f)
        print('Speaker Profiles:')
        for spk, prof in spk_prof.items():
            f0 = prof.get("metrics", {}).get("median_f0_hz")
            print(f'  {spk}: gender={prof.get("gender")} voice_profile={prof.get("voice_profile")} voice_type={prof.get("voice_type")} target_voice={prof.get("target_voice")} F0={f0}Hz')
    
    vft_file = base / 'diarization' / 'visual_face_tracks.json'
    if vft_file.exists():
        with open(vft_file, 'r', encoding='utf-8') as f:
            vft = json.load(f)
        print(f'Visual Face Tracks: count={vft.get("track_count")} mapping={vft.get("speaker_to_track_map")}')
    
    spk_segs_file = base / 'diarization' / 'speaker_segments.json'
    trans_segs_file = base / 'translation' / 'translated_segments.json'
    dub_segs_file = base / 'alignment' / 'dub_segments.json'

    spk_segs = json.loads(spk_segs_file.read_text(encoding='utf-8')) if spk_segs_file.exists() else []
    trans_segs = json.loads(trans_segs_file.read_text(encoding='utf-8')) if trans_segs_file.exists() else []
    dub_segs = json.loads(dub_segs_file.read_text(encoding='utf-8')) if dub_segs_file.exists() else []

    print(f'\nTotal segments: {len(spk_segs)}')
    print('Dialogue Turns Trace (all turns):')
    for i in range(len(spk_segs)):
        s = spk_segs[i]
        t = trans_segs[i] if i < len(trans_segs) else {}
        d = dub_segs[i] if i < len(dub_segs) else {}
        spk_id = s.get("speaker_id")
        orig_text = s.get("text")
        trans_text = t.get("translated_text") or t.get("translation")
        t_start = d.get("target_start", s.get("start"))
        t_end = d.get("target_end", s.get("end"))
        speed = d.get("speed_factor", 1.0)
        err = d.get("timing_error_ms", 0.0)
        print(f'  Turn #{i+1:02d} [{spk_id}] (orig: {s.get("start"):.2f}s -> {s.get("end"):.2f}s | dub: {t_start:.2f}s -> {t_end:.2f}s | speed: {speed}x | err: {err:.0f}ms):')
        print(f'    EN : "{orig_text}"')
        print(f'    DUB: "{trans_text}"')

if __name__ == "__main__":
    trace_job('8fe0e40b-6f04-4f59-84e5-2f455bc2a9e4', 'HINDI REAL3')
    print("\n\n")
    trace_job('3648245b-da43-40b2-aac5-7c164febc32e', 'KANNADA REAL4')
