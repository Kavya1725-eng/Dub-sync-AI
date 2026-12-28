"""Phase 0: build a deterministic Hindi/Kannada evaluation set from REAL past job output.

Reads (read-only) temp/jobs/*/translation/translated_segments.json, filters to genuine
Devanagari / Kannada sentences with realistic slot durations, and picks a stratified,
seeded sample so every engine is tested on identical text and identical target durations.
"""
import glob
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "voice_engine" / "phase0" / "eval_set.json"

SCRIPT = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
}
BAD_SUBSTR = ("test", "mock", "lorem", "sample text")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def main() -> int:
    seen = {"hi": {}, "kn": {}}
    files = glob.glob(str(ROOT / "temp" / "jobs" / "*" / "translation" / "translated_segments.json"))
    for f in files:
        try:
            data = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for seg in data:
            lang = (seg.get("target_language") or seg.get("target_lang") or "").lower()
            if lang not in seg_langs():
                continue
            text = clean(seg.get("translated_text") or seg.get("translation") or "")
            eng = clean(seg.get("english") or seg.get("text") or "")
            try:
                dur = float(seg.get("duration") or (float(seg["end"]) - float(seg["start"])))
            except Exception:
                continue
            if not (0.8 <= dur <= 10.0) or not (12 <= len(text) <= 220):
                continue
            if len(SCRIPT[lang].findall(text)) < 0.5 * len(re.sub(r"[\s\W\d_]", "", text) or "x"):
                continue
            if any(b in eng.lower() for b in BAD_SUBSTR) or text.endswith("-"):
                continue
            seen[lang].setdefault(text, {"text": text, "english": eng, "target_duration": round(dur, 2)})

    rng = random.Random(20260412)
    out = {"seed": 20260412, "source_files_scanned": len(files), "languages": {}}
    for lang in ("hi", "kn"):
        pool = list(seen[lang].values())
        buckets = {
            "short": [p for p in pool if p["target_duration"] < 2.0],
            "medium": [p for p in pool if 2.0 <= p["target_duration"] < 5.0],
            "long": [p for p in pool if p["target_duration"] >= 5.0],
        }
        picks = []
        for name, items in buckets.items():
            items.sort(key=lambda p: p["text"])
            rng.shuffle(items)
            for it in items[:8]:
                picks.append({**it, "bucket": name})
        out["languages"][lang] = {
            "pool_size": len(pool),
            "bucket_pool": {k: len(v) for k, v in buckets.items()},
            "selected": picks,
        }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for lang, d in out["languages"].items():
        print(lang, "pool", d["pool_size"], d["bucket_pool"], "selected", len(d["selected"]))
    return 0


def seg_langs():
    return ("hi", "kn")


if __name__ == "__main__":
    sys.exit(main())
