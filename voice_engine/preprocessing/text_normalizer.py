"""EXPERIMENTAL Phase 2A Module — Indic Text Normalizer (Hindi & Kannada).

Normalizes numbers, years, dates, times, currencies, percentages, common units,
abbreviations/acronyms, and punctuation into natural spoken Devanagari ('hi') or
Kannada ('kn') text prior to TTS synthesis.

Does NOT modify any existing DubSync AI application module.
Does NOT alter sentence meaning or translate English prose.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Hindi (Devanagari) number words 0..99
# ---------------------------------------------------------------------------
_HI_0_99: List[str] = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सतासी", "अठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पंचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]

_HI_MONTHS: Dict[int, str] = {
    1: "जनवरी", 2: "फ़रवरी", 3: "मार्च", 4: "अप्रैल", 5: "मई", 6: "जून",
    7: "जुलाई", 8: "अगस्त", 9: "सितंबर", 10: "अक्टूबर", 11: "नवंबर", 12: "दिसंबर",
}

_HI_LETTERS: Dict[str, str] = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ़", "G": "जी",
    "H": "एच", "I": "आई", "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन",
    "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी", "U": "यू",
    "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाई", "Z": "ज़ेड",
}

_HI_UNITS: Dict[str, str] = {
    "km": "किलोमीटर", "m": "मीटर", "cm": "सेंटीमीटर", "mm": "मिलीमीटर",
    "kg": "किलोग्राम", "g": "ग्राम", "mg": "मिलीग्राम", "l": "लीटर", "ml": "मिलीलीटर",
    "gb": "जीबी", "mb": "एमबी", "kb": "केबी", "tb": "टीबी",
    "hr": "घंटे", "hrs": "घंटे", "min": "मिनट", "mins": "मिनट", "sec": "सेकंड", "secs": "सेकंड",
}

_HI_ACRONYMS: Dict[str, str] = {
    "AI": "ए आई", "API": "ए पी आई", "URL": "यू आर एल", "PDF": "पी डी एफ़",
    "GPU": "जी पी यू", "CPU": "सी पी यू", "RAM": "रैम", "AQI": "ए क्यू आई",
    "NYU": "एन वाई यू", "USA": "यू एस ए", "UK": "यू के", "UN": "यू एन",
    "TTS": "टी टी एस", "ASR": "ए एस आर", "CEO": "सी ई ओ", "TV": "टी वी",
}

# ---------------------------------------------------------------------------
# Kannada number words
# ---------------------------------------------------------------------------
_KN_0_19: List[str] = [
    "ಸೊನ್ನೆ", "ಒಂದು", "ಎರಡು", "ಮೂರು", "ನಾಲ್ಕು", "ಐದು", "ಆರು", "ಏಳು", "ಎಂಟು", "ಒಂಬತ್ತು",
    "ಹತ್ತು", "ಹನ್ನೊಂದು", "ಹನ್ನೆರಡು", "ಹದಿಮೂರು", "ಹದಿನಾಲ್ಕು", "ಹದಿನೈದು",
    "ಹದಿನಾರು", "ಹದಿನೇಳು", "ಹದಿನೆಂಟು", "ಹತ್ತೊಂಬತ್ತು",
]

_KN_TENS: Dict[int, str] = {
    20: "ಇಪ್ಪತ್ತು", 30: "ಮೂವತ್ತು", 40: "ನಲವತ್ತು", 50: "ಐವತ್ತು",
    60: "ಅರವತ್ತು", 70: "ಎಪ್ಪತ್ತು", 80: "ಎಂಬತ್ತು", 90: "ತೊಂಬತ್ತು",
}

_KN_TENS_COMBINE: Dict[int, str] = {
    20: "ಇಪ್ಪತ್ತ", 30: "ಮೂವತ್ತ", 40: "ನಲವತ್ತ", 50: "ಐವತ್ತ",
    60: "ಅರವತ್ತ", 70: "ಎಪ್ಪತ್ತ", 80: "ಎಂಬತ್ತ", 90: "ತೊಂಬತ್ತ",
}

_KN_HUNDREDS: Dict[int, str] = {
    1: "ನೂರು", 2: "ಇನ್ನೂರು", 3: "ಮುನ್ನೂರು", 4: "ನಾಲ್ನೂರು", 5: "ಐನೂರು",
    6: "ಆರುನೂರು", 7: "ಏಳುನೂರು", 8: "ಎಂಟುನೂರು", 9: "ಒಂಬೈನೂರು",
}

_KN_HUNDREDS_COMBINE: Dict[int, str] = {
    1: "ನೂರ", 2: "ಇನ್ನೂರ", 3: "ಮುನ್ನೂರ", 4: "ನಾಲ್ನೂರ", 5: "ಐನೂರ",
    6: "ಆರುನೂರ", 7: "ಏಳುನೂರ", 8: "ಎಂಟುನೂರ", 9: "ಒಂಬೈನೂರ",
}

_KN_MONTHS: Dict[int, str] = {
    1: "ಜನವರಿ", 2: "ಫೆಬ್ರವರಿ", 3: "ಮಾರ್ಚ್", 4: "ಏಪ್ರಿಲ್", 5: "ಮೇ", 6: "ಜೂನ್",
    7: "ಜುಲೈ", 8: "ಆಗಸ್ಟ್", 9: "ಸೆಪ್ಟೆಂಬರ್", 10: "ಅಕ್ಟೋಬರ್", 11: "ನವೆಂಬರ್", 12: "ಡಿಸೆಂಬರ್",
}

_KN_LETTERS: Dict[str, str] = {
    "A": "ಎ", "B": "ಬಿ", "C": "ಸಿ", "D": "ಡಿ", "E": "ಇ", "F": "ಎಫ್", "G": "ಜಿ",
    "H": "ಎಚ್", "I": "ಐ", "J": "ಜೆ", "K": "ಕೆ", "L": "ಎಲ್", "M": "ಎಂ", "N": "ಎನ್",
    "O": "ಒ", "P": "ಪಿ", "Q": "ಕ್ಯೂ", "R": "ಆರ್", "S": "ಎಸ್", "T": "ಟಿ", "U": "ಯು",
    "V": "ವಿ", "W": "ಡಬ್ಲ್ಯು", "X": "ಎಕ್ಸ್", "Y": "ವೈ", "Z": "ಜೆಡ್",
}

_KN_UNITS: Dict[str, str] = {
    "km": "ಕಿಲೋಮೀಟರ್", "m": "ಮೀಟರ್", "cm": "ಸೆಂಟಿಮೀಟರ್", "mm": "ಮಿಲಿಮೀಟರ್",
    "kg": "ಕಿಲೋಗ್ರಾಂ", "g": "ಗ್ರಾಂ", "mg": "ಮಿಲಿಗ್ರಾಂ", "l": "ಲೀಟರ್", "ml": "ಮಿಲಿಲೀಟರ್",
    "gb": "ಜಿಬಿ", "mb": "ಎಂಬಿ", "kb": "ಕೆಬಿ", "tb": "ಟಿಬಿ",
    "hr": "ಗಂಟೆ", "hrs": "ಗಂಟೆ", "min": "ನಿಮಿಷ", "mins": "ನಿಮಿಷ", "sec": "ಸೆಕೆಂಡ್", "secs": "ಸೆಕೆಂಡ್",
}

_KN_ACRONYMS: Dict[str, str] = {
    "AI": "ಎ ಐ", "API": "ಎ ಪಿ ಐ", "URL": "ಯು ಆರ್ ಎಲ್", "PDF": "ಪಿ ಡಿ ಎಫ್",
    "GPU": "ಜಿ ಪಿ ಯು", "CPU": "ಸಿ ಪಿ ಯು", "RAM": "ರ‍್ಯಾಮ್", "AQI": "ಎ ಕ್ಯೂ ಐ",
    "NYU": "ಎನ್ ವೈ ಯು", "USA": "ಯು ಎಸ್ ಎ", "UK": "ಯು ಕೆ", "UN": "ಯು ಎನ್",
    "TTS": "ಟಿ ಟಿ ಎಸ್", "ASR": "ಎ ಎಸ್ ಆರ್", "CEO": "ಸಿ ಇ ಒ", "TV": "ಟಿ ವಿ",
}

# Digit normalization tables (convert Devanagari/Kannada digits to ASCII first for parsing)
_NATIVE_DIGITS = str.maketrans("०१२३४५६७८९೦೧೨೩೪೫೬೭೮೯", "01234567890123456789")


def int_to_hi(n: int) -> str:
    """Convert non-negative integer to spoken Hindi (Indian numbering system)."""
    if n < 0:
        return "ऋण " + int_to_hi(-n)
    if n < 100:
        return _HI_0_99[n]
    parts: List[str] = []
    if n >= 10_000_000:
        parts.append(f"{int_to_hi(n // 10_000_000)} करोड़")
        n %= 10_000_000
    if n >= 100_000:
        parts.append(f"{int_to_hi(n // 100_000)} लाख")
        n %= 100_000
    if n >= 1_000:
        parts.append(f"{int_to_hi(n // 1_000)} हज़ार")
        n %= 1_000
    if n >= 100:
        parts.append(f"{_HI_0_99[n // 100]} सौ")
        n %= 100
    if n > 0:
        parts.append(_HI_0_99[n])
    return " ".join(parts)


def int_to_kn(n: int) -> str:
    """Convert non-negative integer to spoken Kannada (Indian numbering system)."""
    if n < 0:
        return "ಋಣ " + int_to_kn(-n)
    if n < 20:
        return _KN_0_19[n]
    if n < 100:
        tens, rem = (n // 10) * 10, n % 10
        return _KN_TENS[tens] if rem == 0 else f"{_KN_TENS_COMBINE[tens]} {_KN_0_19[rem]}"
    parts: List[str] = []
    if n >= 10_000_000:
        q, n = divmod(n, 10_000_000)
        parts.append(f"{int_to_kn(q)} ಕೋಟಿ")
    if n >= 100_000:
        q, n = divmod(n, 100_000)
        parts.append(f"{int_to_kn(q)} ಲಕ್ಷ")
    if n >= 1_000:
        q, n = divmod(n, 1_000)
        if q == 1:
            parts.append("ಒಂದು ಸಾವಿರದ" if n > 0 else "ಒಂದು ಸಾವಿರ")
        else:
            parts.append(f"{int_to_kn(q)} ಸಾವಿರದ" if n > 0 else f"{int_to_kn(q)} ಸಾವಿರ")
    if n >= 100:
        q, n = divmod(n, 100)
        parts.append(_KN_HUNDREDS_COMBINE[q] if n > 0 else _KN_HUNDREDS[q])
    if n > 0:
        parts.append(int_to_kn(n))
    return " ".join(parts)


def _num_to_words(n: int, lang: str) -> str:
    return int_to_hi(n) if lang == "hi" else int_to_kn(n)


def _spell_digits(s: str, lang: str) -> str:
    table = _HI_0_99 if lang == "hi" else _KN_0_19
    return " ".join(table[int(ch)] for ch in s if ch.isdigit())


def _spell_acronym(token: str, lang: str) -> str:
    acros = _HI_ACRONYMS if lang == "hi" else _KN_ACRONYMS
    letters = _HI_LETTERS if lang == "hi" else _KN_LETTERS
    if token in acros:
        return acros[token]
    return " ".join(letters.get(ch, ch) for ch in token)


def normalize_text(text: str, lang: str, user_glossary: Dict[str, str] | None = None) -> Tuple[str, List[str]]:
    """Normalize text for Hindi ('hi') or Kannada ('kn') TTS synthesis.

    Returns (normalized_text, list_of_applied_rules).
    """
    if not text or not isinstance(text, str):
        return "", []
    code = lang.lower().strip()
    if code.startswith("hi"):
        code = "hi"
    elif code.startswith("kn"):
        code = "kn"
    else:
        raise ValueError(f"Unsupported language for Indic text normalization: '{lang}' (expected 'hi' or 'kn').")

    applied: List[str] = []
    out = text.translate(_NATIVE_DIGITS)
    if out != text:
        applied.append("native_digits_to_ascii_parse")

    # 1. Strip invisible / junk chars (keep ZWJ/ZWNJ only inside words when helpful; remove BOM/replacement)
    cleaned = out.replace("\ufeff", "").replace("\ufffd", "")
    # Normalize Unicode quotes & dashes
    cleaned = cleaned.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    cleaned = cleaned.replace("—", ", ").replace("–", " से " if code == "hi" else " ಇಂದ ")
    if cleaned != out:
        applied.append("punctuation_quotes_dashes")
    out = cleaned

    # 2. Normalize ellipses & repeated punctuation (preserve single natural pause)
    new_out = re.sub(r"\.{2,}|…", ",", out)
    new_out = re.sub(r"([!?।])\1+", r"\1", new_out)
    new_out = re.sub(r"\s+([,.!?।;:])", r"\1", new_out)
    if new_out != out:
        applied.append("ellipsis_and_punct_collapse")
    out = new_out

    # 3. Dates: DD/MM/YYYY or DD-MM-YYYY
    months = _HI_MONTHS if code == "hi" else _KN_MONTHS

    def _date_repl(m: re.Match) -> str:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            applied.append(f"date:{m.group(0)}")
            return f"{_num_to_words(d, code)} {months[mo]} {_num_to_words(y, code)}"
        return m.group(0)

    out = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", _date_repl, out)

    # 4. Times: HH:MM (AM/PM optional)
    def _time_repl(m: re.Match) -> str:
        hh, mm = int(m.group(1)), int(m.group(2))
        ampm = (m.group(3) or "").strip().upper()
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            applied.append(f"time:{m.group(0)}")
            h_word = _num_to_words(hh, code)
            if code == "hi":
                period = "सुबह " if ampm == "AM" else ("शाम " if ampm == "PM" else "")
                return f"{period}{h_word} बजकर {_num_to_words(mm, code)} मिनट" if mm else f"{period}{h_word} बजे"
            period = "ಬೆಳಿಗ್ಗೆ " if ampm == "AM" else ("ಸಂಜೆ " if ampm == "PM" else "")
            return f"{period}{h_word} ಗಂಟೆ {_num_to_words(mm, code)} ನಿಮಿಷ" if mm else f"{period}{h_word} ಗಂಟೆ"
        return m.group(0)

    out = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*(AM|PM|am|pm))?\b", _time_repl, out)

    # 5. Currencies: ₹500, Rs. 500, $10, €20
    def _curr_repl(m: re.Match) -> str:
        sym, num_s = m.group(1), m.group(2).replace(",", "")
        if not num_s.isdigit():
            return m.group(0)
        val = int(num_s)
        applied.append(f"currency:{m.group(0)}")
        w = _num_to_words(val, code)
        if sym in ("₹", "Rs", "Rs.", "INR"):
            return f"{w} रुपये" if code == "hi" else f"{w} ರೂಪಾಯಿ"
        if sym in ("$", "USD"):
            return f"{w} डॉलर" if code == "hi" else f"{w} ಡಾಲರ್"
        if sym in ("€", "EUR"):
            return f"{w} यूरो" if code == "hi" else f"{w} ಯೂರೋ"
        return w

    out = re.sub(r"(₹|\$|€|Rs\.?|INR|USD|EUR)\s?(\d[\d,]*)", _curr_repl, out)

    # 6. Percentages: 50% or 12.5%
    def _pct_repl(m: re.Match) -> str:
        raw = m.group(1).replace(",", "")
        applied.append(f"percent:{m.group(0)}")
        if "." in raw:
            a, b = raw.split(".", 1)
            dot = "दशमलव" if code == "hi" else "ದಶಮಾಂಶ"
            unit = "प्रतिशत" if code == "hi" else "ಶೇಕಡಾ"
            return (
                f"{_num_to_words(int(a), code)} {dot} {_spell_digits(b, code)} {unit}"
                if code == "hi"
                else f"{unit} {_num_to_words(int(a), code)} {dot} {_spell_digits(b, code)}"
            )
        w = _num_to_words(int(raw), code)
        return f"{w} प्रतिशत" if code == "hi" else f"ಶೇಕಡಾ {w}"

    out = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s?%", _pct_repl, out)

    # 7. Numbers with common units (e.g., 10 km, 6 GB, 25 min)
    units = _HI_UNITS if code == "hi" else _KN_UNITS
    unit_pat = "|".join(sorted(units.keys(), key=len, reverse=True))

    def _unit_repl(m: re.Match) -> str:
        num_s, u = m.group(1).replace(",", ""), m.group(2).lower()
        applied.append(f"unit:{m.group(0)}")
        if "." in num_s:
            a, b = num_s.split(".", 1)
            dot = "दशमलव" if code == "hi" else "ದಶಮಾಂಶ"
            return f"{_num_to_words(int(a), code)} {dot} {_spell_digits(b, code)} {units[u]}"
        return f"{_num_to_words(int(num_s), code)} {units[u]}"

    out = re.sub(rf"\b(\d[\d,]*(?:\.\d+)?)\s*({unit_pat})\b", _unit_repl, out, flags=re.IGNORECASE)

    # 8. Decimals (standalone)
    def _dec_repl(m: re.Match) -> str:
        applied.append(f"decimal:{m.group(0)}")
        dot = "दशमलव" if code == "hi" else "ದಶಮಾಂಶ"
        return f"{_num_to_words(int(m.group(1)), code)} {dot} {_spell_digits(m.group(2), code)}"

    out = re.sub(r"\b(\d+)\.(\d+)\b", _dec_repl, out)

    # 9. Integer numbers / years (comma-stripped)
    # Note: Do NOT use \b after ASCII digits when followed immediately by Indic vowel/script without space
    def _int_repl(m: re.Match) -> str:
        raw = m.group(1).replace(",", "")
        if not raw.isdigit():
            return m.group(0)
        val = int(raw)
        if len(raw) >= 10:  # phone / ID numbers -> digit by digit
            applied.append(f"digit_seq:{raw}")
            return _spell_digits(raw, code)
        applied.append(f"number:{raw}")
        return _num_to_words(val, code)

    out = re.sub(r"(?<!\w)(\d[\d,]*)(?!\w)", _int_repl, out)

    # 10. Acronyms (2-5 uppercase Latin letters, e.g., AQI, NYU, AI, GPU)
    def _acro_repl(m: re.Match) -> str:
        tok = m.group(1)
        if tok in {"AM", "PM"}:
            return tok
        applied.append(f"acronym:{tok}")
        return _spell_acronym(tok, code)

    out = re.sub(r"(?<![A-Za-z])([A-Z]{2,5})(?![A-Za-z])", _acro_repl, out)

    # 11. Sentence-final period normalization for Hindi (Devanagari danda)
    if code == "hi":
        new_hi = re.sub(r"([\u0900-\u097F])\.(?=\s|$)", r"\1।", out)
        if new_hi != out:
            applied.append("hi_danda_normalization")
            out = new_hi

    # 12. Collapse whitespace cleanly
    out = re.sub(r"\s+", " ", out).strip()

    # 13. Apply user glossary overrides last so user wins
    if user_glossary:
        for src, dst in user_glossary.items():
            if src in out:
                out = out.replace(src, dst)
                applied.append(f"glossary:{src}")

    return out, applied


if __name__ == "__main__":
    samples = [
        ("hi", "तो, मैं 2013 से 2017 तक कॉलेज गया था, ठीक है? AI और ₹500 पर 12.5% छूट 15/08/2026 को।"),
        ("kn", "ಆದ್ದರಿಂದ, ನಾನು 2013 ರಲ್ಲಿ ಕಾಲೇಜಿಗೆ ಹೋದರು. ನೀವು NYU ಯಲ್ಲಿ AQI ಮತ್ತು 10 km ಓಡಿದೆ."),
    ]
    for lg, txt in samples:
        norm, rules = normalize_text(txt, lg)
        print(f"[{lg}] IN : {txt}")
        print(f"[{lg}] OUT: {norm}")
        print(f"[{lg}] RULES: {rules}")
