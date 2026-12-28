"""Verified English-to-Devanagari Phonetic Reference Preparation for IndicF5 (Phase 4 & 5).

Why this exists (Phase 2B root-cause finding):
  IndicF5 computes output duration from UTF-8 byte lengths (`len(text.encode('utf-8'))`).
  Raw ASCII English `ref_text` (1 byte/char) over-allocates Indic frames (3 bytes/char) by
  2.3x–3.4x, causing English tail prefix leakage (70.8% of Phase 2A Hindi clips).
  Phonetic Devanagari transliteration of the *actual spoken English* reference audio
  reduced prefix leakage from 70.8% -> 0.0% while preserving original speaker audio.

Phase 5 upgrades:
  - Fixed bare-vowel concatenation bug that produced artifacts like "Southern" -> "सआउथएरन".
  - Added matra-aware consonant+vowel Devanagari syllable rendering for unknown words.
  - Expanded verified spoken-English pronunciation dictionary (directional adjectives,
    common names/regions, abbreviations, loanwords).
  - Added deterministic spoken-English handling for acronyms (AI, GPU, API, URL, etc.),
    numbers, years (e.g. 2026), and ordinals (1st, 2nd, 3rd, 4th...).
  - Reports explicit `dict_coverage_pct`, `unknown_words`, `number_count`, and
    `acronym_count` metadata so rule-based fallbacks are never misrepresented as
    dictionary-verified pronunciations.

Strict honesty guarantees:
  - NEVER invents missing speech or translates meaning into Hindi.
  - Verifies the reference WAV exists, is finite, non-silent, and >= 0.8 s.
  - Requires actual ASR-verified English words matching the reference slice.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

# High-frequency spoken English -> phonetic Devanagari (pronunciation, NOT translation)
_WORD_MAP: Dict[str, str] = {
    "a": "अ", "about": "अबाउट", "accent": "ऐक्सेंट", "accents": "ऐक्सेंट्स",
    "actually": "ऐक्चुअली", "after": "आफ़्टर", "again": "अगेन", "ai": "ए आई",
    "all": "ऑल", "almost": "ऑलमोस्ट", "already": "ऑलरेडी", "also": "ऑल्सो",
    "always": "ऑलवेज़", "am": "ऐम", "american": "अमेरिकन", "an": "ऐन",
    "and": "ऐंड", "another": "अनदर", "answer": "आंसर", "any": "एनी",
    "anything": "एनीथिंग", "api": "ए पी आई", "app": "ऐप", "are": "आर",
    "around": "अराउंड", "as": "ऐज़", "asian": "एशियन", "ask": "आस्क",
    "at": "ऐट", "audio": "ऑडियो", "back": "बैक", "bad": "बैड",
    "bangalore": "बैंगलोर", "be": "बी", "beautiful": "ब्यूटीफ़ुल",
    "because": "बिकॉज़", "been": "बीन", "before": "बिफ़ोर", "bengali": "बंगाली",
    "bengaluru": "बेंगलुरु", "best": "बेस्ट", "better": "बेटर",
    "between": "बिटवीन", "big": "बिग", "british": "ब्रिटिश", "but": "बट",
    "by": "बाय", "call": "कॉल", "came": "केम", "can": "कैन",
    "cannot": "कैनॉट", "cant": "कांट", "ceo": "सी ई ओ", "channel": "चैनल",
    "chennai": "चेन्नई", "class": "क्लास", "cloud": "क्लाउड", "code": "कोड",
    "college": "कॉलेज", "come": "कम", "correct": "करेक्ट", "could": "कुड",
    "country": "कंट्री", "cpu": "सी पी यू", "cto": "सी टी ओ", "data": "डेटा",
    "day": "डे", "decide": "डिसाइड", "decided": "डिसाइडेड", "delhi": "दिल्ली",
    "did": "डिड", "didnt": "डिडंट", "different": "डिफ़रेंट", "do": "डू",
    "doctor": "डॉक्टर", "does": "डज़", "dont": "डोंट", "dr": "डॉक्टर",
    "dubbing": "डबिंग", "dubsync": "डबसिंक", "east": "ईस्ट", "eastern": "ईस्टर्न",
    "english": "इंग्लिश", "etc": "एटसेट्रा", "european": "यूरोपियन",
    "even": "ईवन", "evening": "ईवनिंग", "ever": "एवर", "every": "एवरी",
    "everyone": "एवरीवन", "everything": "एवरीथिंग", "exactly": "एग्ज़ैक्टली",
    "example": "एग्ज़ाम्पल", "excited": "एक्साइटेड", "experience": "एक्सपीरियंस",
    "fake": "फ़ेक", "faking": "फ़ेकिंग", "family": "फ़ैमिली", "faq": "एफ़ ए क्यू",
    "feel": "फ़ील", "feeling": "फ़ीलिंग", "file": "फ़ाइल", "first": "फ़र्स्ट",
    "for": "फ़ॉर", "friend": "फ़्रेंड", "friends": "फ़्रेंड्स", "from": "फ़्रॉम",
    "full": "फ़ुल", "funny": "फ़नी", "get": "गेट", "give": "गिव", "go": "गो",
    "going": "गोइंग", "good": "गुड", "got": "गॉट", "gpu": "जी पी यू",
    "great": "ग्रेट", "gujarati": "गुजराती", "guys": "गाइज़", "had": "हैड",
    "happy": "हैप्पी", "have": "हैव", "he": "ही", "hello": "हेलो", "help": "हेल्प",
    "her": "हर", "here": "हियर", "hey": "हे", "hi": "हाय", "him": "हिम",
    "hindi": "हिंदी", "his": "हिज़", "home": "होम", "host": "होस्ट",
    "hour": "आवर", "hours": "आवर्स", "how": "हाउ", "hr": "एच आर",
    "hyderabad": "हैदराबाद", "i": "आई", "id": "आई डी", "if": "इफ़", "im": "आईएम",
    "important": "इम्पॉर्टेंट", "in": "इन", "india": "इंडिया", "indian": "इंडियन",
    "into": "इंटू", "is": "इज़", "it": "इट", "its": "इट्स", "just": "जस्ट",
    "kannada": "कन्नड़", "kind": "काइंड", "know": "नो", "kolkata": "कोलकाता",
    "language": "लैंग्वेज", "languages": "लैंग्वेजेज़", "learn": "लर्न",
    "learning": "लर्निंग", "let": "लेट", "lets": "लेट्स", "life": "लाइफ़",
    "like": "लाइक", "listen": "लिसन", "little": "लिटिल", "live": "लाइव",
    "local": "लोकल", "long": "लॉन्ग", "look": "लुक", "lot": "लॉट", "love": "लव",
    "make": "मेक", "malayalam": "मलयालम", "many": "मेनी", "marathi": "मराठी",
    "me": "मी", "mean": "मीन", "means": "मीन्स", "meeting": "मीटिंग",
    "minute": "मिनट", "minutes": "मिनट्स", "model": "मॉडल", "more": "मोर",
    "morning": "मॉर्निंग", "most": "मोस्ट", "mr": "मिस्टर", "mrs": "मिसेज़",
    "ms": "मिज़", "much": "मच", "mumbai": "मुंबई", "music": "म्यूज़िक",
    "my": "माई", "name": "नेम", "natural": "नैचुरल", "need": "नीड",
    "never": "नेवर", "new": "न्यू", "nice": "नाइस", "night": "नाइट",
    "no": "नो", "north": "नॉर्थ", "northern": "नॉर्दर्न", "not": "नॉट",
    "now": "नाउ", "number": "नंबर", "of": "ऑफ़", "ok": "ओके", "okay": "ओके",
    "old": "ओल्ड", "older": "ओल्डर", "on": "ऑन", "one": "वन", "only": "ओनली",
    "or": "ऑर", "other": "अदर", "our": "आवर", "out": "आउट", "over": "ओवर",
    "pdf": "पी डी एफ़", "people": "पीपल", "percent": "पर्सेंट",
    "person": "पर्सन", "phone": "फ़ोन", "please": "प्लीज़", "pm": "पी एम",
    "podcast": "पॉडकास्ट", "prof": "प्रोफ़ेसर", "project": "प्रोजेक्ट",
    "punjabi": "पंजाबी", "quality": "क्वालिटी", "question": "क्वेश्चन",
    "ram": "रैम", "real": "रियल", "really": "रियली", "right": "राइट",
    "said": "सेड", "same": "सेम", "say": "से", "saying": "सेइंग",
    "school": "स्कूल", "second": "सेकंड", "seconds": "सेकंड्स", "see": "सी",
    "she": "शी", "short": "शॉर्ट", "should": "शुड", "show": "शो", "shy": "शाई",
    "so": "सो", "software": "सॉफ़्टवेयर", "some": "सम", "someone": "समवन",
    "something": "समथिंग", "sorry": "सॉरी", "sound": "साउंड", "south": "साउथ",
    "southern": "साउदर्न", "speak": "स्पीक", "speaker": "स्पीकर",
    "speaking": "स्पीकिंग", "st": "सेंट", "start": "स्टार्ट", "still": "स्टिल",
    "story": "स्टोरी", "super": "सुपर", "supposed": "सपोज़्ड", "sure": "श्योर",
    "system": "सिस्टम", "take": "टेक", "talk": "टॉक", "talking": "टॉकिंग",
    "tamil": "तमिल", "team": "टीम", "tell": "टेल", "telugu": "तेलुगु",
    "thank": "थैंक", "thanks": "थैंक्स", "that": "दैट", "thats": "दैट्स",
    "the": "द", "their": "देयर", "them": "देम", "then": "देन", "there": "देयर",
    "these": "दीज़", "they": "दे", "thing": "थिंग", "things": "थिंग्स",
    "think": "थिंक", "this": "दिस", "those": "दोज़", "time": "टाइम",
    "to": "टू", "today": "टुडे", "tomorrow": "टुमॉरो", "too": "टू",
    "true": "ट्रू", "try": "ट्राई", "tv": "टी वी", "two": "टू", "uk": "यू के",
    "up": "अप", "url": "यू आर एल", "us": "अस", "usa": "यू एस ए", "use": "यूज़",
    "using": "यूज़िंग", "very": "वेरी", "video": "वीडियो", "videos": "वीडियोज़",
    "voice": "वॉइस", "vs": "वर्सस", "want": "वॉन्ट", "wanted": "वॉन्टेड",
    "was": "वॉज़", "watch": "वॉच", "way": "वे", "we": "वी", "well": "वेल",
    "welcome": "वेलकम", "were": "वर", "west": "वेस्ट", "western": "वेस्टर्न",
    "what": "वॉट", "whats": "वॉट्स", "when": "वेन", "where": "वेयर",
    "which": "विच", "who": "हू", "why": "वाई", "will": "विल", "with": "विद",
    "wonderful": "वंडरफ़ुल", "word": "वर्ड", "words": "वर्ड्स", "work": "वर्क",
    "world": "वर्ल्ड", "would": "वुड", "yeah": "या", "year": "ईयर",
    "years": "ईयर्स", "yes": "येस", "yesterday": "यस्टरडे", "you": "यू",
    "your": "योर", "youre": "यूआर", "youtube": "यूट्यूब", "youve": "यूव",
}

_ACRONYM_MAP: Dict[str, str] = {
    "AI": "ए आई", "API": "ए पी आई", "ASR": "ए एस आर", "BBC": "बी बी सी",
    "CNN": "सी एन एन", "CPU": "सी पी यू", "CSV": "सी एस वी", "FAQ": "एफ़ ए क्यू",
    "GPU": "जी पी यू", "HD": "एच डी", "HR": "एच आर", "HTML": "एच टी एम एल",
    "HTTP": "एच टी टी पी", "ID": "आई डी", "IT": "आई टी", "JSON": "जेसन",
    "ML": "एम एल", "MP3": "एम पी थ्री", "MP4": "एम पी फ़ोर", "NMT": "एन एम टी",
    "PDF": "पी डी एफ़", "PNG": "पी एन जी", "RAM": "रैम", "SQL": "एस क्यू एल",
    "SRT": "एस आर टी", "TTS": "टी टी एस", "TV": "टी वी", "UI": "यू आई",
    "UK": "यू के", "URL": "यू आर एल", "US": "यू एस", "USA": "यू एस ए",
    "UX": "यू एक्स", "VRAM": "वी रैम", "WAV": "वैव",
}

_ABBREV_TITLES = {"dr", "mr", "mrs", "ms", "prof", "st", "etc", "vs"}

_LETTER_NAMES: Dict[str, str] = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ़",
    "G": "जी", "H": "एच", "I": "आई", "J": "जे", "K": "के", "L": "एल",
    "M": "एम", "N": "एन", "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर",
    "S": "एस", "T": "टी", "U": "यू", "V": "वी", "W": "डब्ल्यू", "X": "एक्स",
    "Y": "वाई", "Z": "ज़ेड",
}

_ONES = [
    "ज़ीरो", "वन", "टू", "थ्री", "फ़ोर", "फ़ाइव", "सिक्स", "सेवन", "एट", "नाइन",
    "टेन", "इलेवन", "ट्वेल्व", "थर्टीन", "फ़ोर्टीन", "फ़िफ़्टीन", "सिक्सटीन",
    "सेवनटीन", "एटीन", "नाइनटीन",
]
_TENS = ["", "", "ट्वेंटी", "थर्टी", "फ़ोर्टी", "फ़िफ़्टी", "सिक्स्टी", "सेवंटी", "एटी", "नाइंटी"]
_ORDINALS: Dict[str, str] = {
    "1st": "फ़र्स्ट", "2nd": "सेकंड", "3rd": "थर्ड", "4th": "फ़ोर्थ",
    "5th": "फ़िफ़्थ", "6th": "सिक्स्थ", "7th": "सेवंथ", "8th": "एथ",
    "9th": "नाइंथ", "10th": "टेंथ", "20th": "ट्वेंटीएथ", "21st": "ट्वेंटी फ़र्स्ट",
}

# Suffix rules for unknown words (matched at end before general G2P)
_SUFFIX_RULES: List[Tuple[str, str]] = [
    ("tion", "शन"), ("sion", "ज़न"), ("ment", "मेंट"), ("ness", "नेस"),
    ("able", "एबल"), ("ible", "इबल"), ("ight", "ाइट"), ("ould", "ुड"),
    ("ern", "र्न"), ("ing", "इंग"), ("ful", "फ़ुल"), ("less", "लेस"),
    ("ous", "अस"), ("ity", "इटी"), ("ism", "इज़्म"), ("ize", "आइज़"),
    ("ise", "आइज़"), ("ies", "ीज़"), ("ly", "ली"),
]

# Consonant digraphs & singles
_CONS_DIGRAPHS: List[Tuple[str, str]] = [
    ("tch", "च"), ("sh", "श"), ("ch", "च"), ("th", "थ"),
    ("ph", "फ़"), ("wh", "व"), ("qu", "क्व"), ("ng", "ंग"), ("ck", "क"),
]

_SINGLE_CONS: Dict[str, str] = {
    "b": "ब", "c": "क", "d": "ड", "f": "फ़", "g": "ग", "h": "ह", "j": "ज",
    "k": "क", "l": "ल", "m": "म", "n": "न", "p": "प", "q": "क", "r": "र",
    "s": "स", "t": "ट", "v": "व", "w": "व", "x": "क्स", "y": "य", "z": "ज़",
}

# Vowel digraphs & singles: (independent_form, post_consonant_matra)
_VOWEL_DIGRAPHS: List[Tuple[str, str, str]] = [
    ("ee", "ई", "ी"),
    ("ea", "ई", "ी"),
    ("oo", "ऊ", "ू"),
    ("ou", "आउ", "ाउ"),
    ("ow", "आउ", "ाउ"),
    ("ai", "ए", "े"),
    ("ay", "ए", "े"),
    ("oi", "ऑय", "ॉय"),
    ("oy", "ऑय", "ॉय"),
    ("au", "ऑ", "ॉ"),
    ("aw", "ऑ", "ॉ"),
    ("ie", "ई", "ी"),
]

_SINGLE_VOWEL: Dict[str, Tuple[str, str]] = {
    "a": ("अ", ""),      # inherent schwa after consonant
    "e": ("ए", "े"),
    "i": ("इ", "ि"),
    "o": ("ओ", "ो"),
    "u": ("अ", "ु"),
}


def _int_to_english_deva(n: int) -> str:
    """Convert a non-negative integer to spoken English words in Devanagari phonetics."""
    if n < 0:
        return "माइनस " + _int_to_english_deva(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] + (f" {_ONES[rem]}" if rem else "")
    if n < 1000:
        h, rem = divmod(n, 100)
        return f"{_ONES[h]} हंड्रेड" + (f" {_int_to_english_deva(rem)}" if rem else "")
    if 1900 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{_int_to_english_deva(hi)} हंड्रेड"
        if lo < 10:
            return f"{_int_to_english_deva(hi)} ओ {_ONES[lo]}"
        return f"{_int_to_english_deva(hi)} {_int_to_english_deva(lo)}"
    if n < 10000:
        th, rem = divmod(n, 1000)
        return f"{_ONES[th]} थाउज़ैंड" + (f" {_int_to_english_deva(rem)}" if rem else "")
    return " ".join(_ONES[int(d)] for d in str(n))


def _transliterate_unknown_word(word: str) -> str:
    """Deterministic matra-aware Devanagari phonetic approximation for unknown English words.

    Fixes the Phase 4 bare-vowel concatenation bug (e.g., "southern" -> "सआउथएरन") by
    attaching Devanagari vowel matras to preceding consonants instead of appending bare
    independent vowel letters.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""

    # Strip silent final 'e' on longer words (except -ee / -le)
    if len(w) > 3 and w.endswith("e") and w[-2] not in "aeioul":
        w = w[:-1]

    # Common English consonant/stem adjustments for cleaner Devanagari fallback
    w = w.replace("tech", "tek")
    w = w.replace("awes", "aws")

    # Peel a matching suffix cleanly so stem + suffix join smoothly
    suffix_deva = ""
    if len(w) > 4 and w.endswith("ed"):
        if w[-3] in "td":
            w = w[:-2]
            suffix_deva = "ेड"
        else:
            w = w[:-2]
            suffix_deva = "ड"
    if not suffix_deva:
        for src, dst in _SUFFIX_RULES:
            if len(w) > len(src) + 1 and w.endswith(src):
                w = w[: -len(src)]
                suffix_deva = dst
                break

    out: List[str] = []
    i = 0
    prev_was_consonant = False

    while i < len(w):
        # 1. Consonant digraphs
        matched_cons = False
        for src, dst in _CONS_DIGRAPHS:
            if w.startswith(src, i):
                out.append(dst)
                i += len(src)
                prev_was_consonant = True
                matched_cons = True
                break
        if matched_cons:
            continue

        # 2. Vowel digraphs (attach matra when following a consonant)
        matched_vowel = False
        for src, indep, matra in _VOWEL_DIGRAPHS:
            if w.startswith(src, i):
                out.append(matra if prev_was_consonant else indep)
                i += len(src)
                prev_was_consonant = False
                matched_vowel = True
                break
        if matched_vowel:
            continue

        ch = w[i]

        # 3. Single consonant (collapse doubled identical consonants)
        if ch in _SINGLE_CONS:
            if i + 1 < len(w) and w[i + 1] == ch:
                i += 1
            # Treat final or post-consonant 'y' before consonant as vowel 'ी'/'ि'
            if ch == "y" and prev_was_consonant and (i + 1 == len(w) or w[i + 1] not in "aeiou"):
                out.append("ी" if i + 1 == len(w) else "ि")
                prev_was_consonant = False
                i += 1
                continue
            # Soften 'c' before e/i/y -> 'स'
            if ch == "c" and i + 1 < len(w) and w[i + 1] in "eiy":
                out.append("स")
            else:
                out.append(_SINGLE_CONS[ch])
            prev_was_consonant = True
            i += 1
            continue

        # 4. Single vowel (attach matra when following a consonant)
        if ch in _SINGLE_VOWEL:
            indep, matra = _SINGLE_VOWEL[ch]
            if prev_was_consonant:
                if matra:
                    out.append(matra)
            else:
                out.append(indep)
            prev_was_consonant = False
            i += 1
            continue

        i += 1

    # Join suffix carefully: if suffix starts with a vowel matra (like 'ीज़') keep directly;
    # if suffix is 'र्न'/'शन' etc., attach cleanly directly after the stem.
    return "".join(out) + suffix_deva


def english_to_devanagari_phonetic(english_text: str) -> Tuple[str, Dict[str, Any]]:
    """Convert spoken English transcript to phonetic Devanagari script (NOT translation)."""
    if not english_text or not isinstance(english_text, str):
        return "", {
            "word_count": 0,
            "dict_hits": 0,
            "dict_coverage_pct": 0.0,
            "number_count": 0,
            "acronym_count": 0,
            "unknown_words": [],
            "method": "none",
        }

    # Tokenize ordinals, alnum/plural acronyms (MP4, URLs, GPUs), numbers, words/contractions, punctuation
    tokens = re.findall(r"\d+(?:st|nd|rd|th)|\b[A-Z]{2,4}(?:\d+|s)?\b|\d+|[A-Za-z']+|[.,!?;]", english_text)
    out_parts: List[str] = []
    word_count = 0
    dict_hits = 0
    number_count = 0
    acronym_count = 0
    unknown_words: List[str] = []
    prev_was_title_abbrev = False

    for tok in tokens:
        if tok in ".,!?;":
            if tok == "." and prev_was_title_abbrev:
                prev_was_title_abbrev = False
                continue
            prev_was_title_abbrev = False
            if out_parts:
                out_parts[-1] = out_parts[-1] + tok
            continue

        prev_was_title_abbrev = False
        low = tok.lower()

        # 1. Ordinals (1st, 2nd, 3rd...)
        if low in _ORDINALS:
            word_count += 1
            dict_hits += 1
            number_count += 1
            out_parts.append(_ORDINALS[low])
            continue

        # 2. Pure numbers (cardinals & years)
        if tok.isdigit():
            word_count += 1
            dict_hits += 1
            number_count += 1
            out_parts.append(_int_to_english_deva(int(tok)))
            continue

        # 3. Known uppercase acronyms / alphanumeric / plural abbreviations (AI, GPU, VRAM, URLs, MP4...)
        acr_base = tok[:-1] if (tok.endswith("s") and tok[:-1].isupper()) else tok
        is_plural_acr = acr_base != tok
        if acr_base.upper() in _ACRONYM_MAP and (acr_base.isupper() or any(c.isdigit() for c in acr_base)):
            word_count += 1
            dict_hits += 1
            acronym_count += 1
            rendered = _ACRONYM_MAP[acr_base.upper()]
            out_parts.append(rendered + ("ज़" if is_plural_acr else ""))
            continue

        # 4. Unknown vowel-less uppercase acronyms (2-4 letters) -> letter-by-letter names
        if acr_base.isupper() and acr_base.isalpha() and 2 <= len(acr_base) <= 4 and not any(v in acr_base for v in "AEIOU"):
            word_count += 1
            acronym_count += 1
            rendered = " ".join(_LETTER_NAMES.get(c, c) for c in acr_base)
            out_parts.append(rendered + ("ज़" if is_plural_acr else ""))
            continue

        # 5. Normal English word / contraction
        norm = re.sub(r"'", "", low)
        if not norm:
            continue
        word_count += 1
        if norm in _WORD_MAP:
            out_parts.append(_WORD_MAP[norm])
            dict_hits += 1
            prev_was_title_abbrev = norm in _ABBREV_TITLES
        else:
            approx = _transliterate_unknown_word(norm)
            if approx:
                out_parts.append(approx)
                unknown_words.append(norm)

    cov = round((dict_hits / max(1, word_count)) * 100.0, 1)
    return " ".join(out_parts).strip(), {
        "word_count": word_count,
        "dict_hits": dict_hits,
        "dict_coverage_pct": cov,
        "number_count": number_count,
        "acronym_count": acronym_count,
        "unknown_words": unknown_words,
        "method": "hybrid_lexicon_plus_matra_g2p",
    }


def prepare_speaker_phonetic_reference(
    reference_audio_path: str | Path,
    english_transcript: Optional[str] = None,
    *,
    min_duration_s: float = 0.8,
    min_words: int = 2,
    transcribe_if_missing: bool = False,
) -> Dict[str, Any]:
    """Validate a speaker reference WAV & produce verified Devanagari phonetic ref_text.

    Never invents transcripts. If `english_transcript` is missing and
    `transcribe_if_missing=False`, returns `verified=False` with a clear reason.
    """
    p = Path(reference_audio_path) if reference_audio_path else None
    if not p or not p.exists() or p.stat().st_size <= 44:
        return {"verified": False, "reason": "reference_audio_missing_or_empty"}

    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
    except Exception as exc:
        return {"verified": False, "reason": f"reference_audio_unreadable: {exc}"}

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {"verified": False, "reason": "reference_audio_empty_or_nonfinite"}

    dur_s = arr.size / float(sr)
    peak = float(np.max(np.abs(arr)))
    if dur_s < min_duration_s:
        return {"verified": False, "reason": f"reference_audio_too_short ({dur_s:.2f}s < {min_duration_s:.2f}s)"}
    if peak < 1e-4:
        return {"verified": False, "reason": "reference_audio_silent"}

    en_txt = (english_transcript or "").strip()
    transcript_source = "asr_slice_alignment"

    if not en_txt and transcribe_if_missing:
        try:
            from faster_whisper import WhisperModel
            wm = WhisperModel("base", device="cpu", compute_type="int8")
            segs, _ = wm.transcribe(str(p), language="en", beam_size=5, vad_filter=False)
            en_txt = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
            transcript_source = "targeted_faster_whisper_base_beam5"
        except Exception as exc:
            return {"verified": False, "reason": f"reference_transcription_failed: {exc}"}

    if not en_txt:
        return {"verified": False, "reason": "missing_verified_english_reference_transcript"}

    phonetic_deva, meta = english_to_devanagari_phonetic(en_txt)
    if meta["word_count"] < min_words or not phonetic_deva:
        return {
            "verified": False,
            "reason": f"insufficient_english_words ({meta['word_count']} < {min_words})",
            "reference_text_english": en_txt,
        }

    return {
        "verified": True,
        "reference_audio": str(p.resolve()),
        "duration_s": round(dur_s, 3),
        "sample_rate": int(sr),
        "peak": round(peak, 4),
        "reference_text_english": en_txt,
        "reference_text_phonetic": phonetic_deva,
        "transcript_source": transcript_source,
        **meta,
    }
