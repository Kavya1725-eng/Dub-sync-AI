# DubSync AI — Phase 5: G2P Pronunciation Report

**Date:** 2026-12-27  
**Project:** `D:\projects\DubSync AI`  
**Modified File:** [phonetic_ref.py](file:///d:/projects/DubSync%20AI/services/tts/phonetic_ref.py) *(backup: `backups/pre_phase5_20261227/phonetic_ref.py`)*  
**Validation JSON:** [phase5_validation_results.json](file:///d:/projects/DubSync%20AI/reports/phase5_validation_results.json)  
**Overall Verdict:** **`PASS` (Phase 4 artifact fixed, zero ASCII/digit leakage, honest fallback telemetry)** — *with unknown-word rule limitations documented below*

---

## 1. Root Cause of `"Southern" → "सआउथएरन"`

In Phase 4's [phonetic_ref.py](file:///d:/projects/DubSync%20AI/backups/pre_phase5_20261227/phonetic_ref.py):
1. `"southern"` was missing from `_WORD_MAP`, so it hit `_transliterate_unknown_word("southern")`.
2. `_transliterate_unknown_word()` appended **bare independent Devanagari vowel letters** (`आउ`, `ए`, `इ`, `ओ`, `अ`) directly after consonants instead of vowel matras (`ाउ`, `े`, `ि`, `ो`, `ु`), turning:
   `s` → `स` + `ou` → `आउ` + `th` → `थ` + `e` → `ए` + `r` → `र` + `n` → `न` = **`"सआउथएरन"`**.
3. Numbers, ordinals, and uppercase acronyms (e.g., `2026`, `1st`, `GPU`, `VRAM`, `URLs`, `MP4`) had no dedicated spoken-English expansion rules.

---

## 2. Implemented Fixes (`hybrid_lexicon_plus_matra_g2p`)

No third-party pronunciation packages were installed (`cmudict`, `pronouncing`, `g2p_en`, `phonemizer`, `indic_transliteration`, `aksharamukha`, `epitran`, `nltk`, `inflect`, `num2words` were verified absent in `.venv`; virtual environments were left untouched per safety rules).

1. **Matra-aware Devanagari G2P rules (`_transliterate_unknown_word()`):**
   - Attaches proper post-consonant matras (`ाउ`, `े`, `ि`, `ो`, `ु`, `ी`, `ू`, `ॉ`, `ॉय`) instead of bare independent vowels.
   - Adds suffix rules (`-tion`, `-sion`, `-ment`, `-ness`, `-able`, `-ible`, `-ight`, `-ould`, `-ern`, `-ing`, `-ful`, `-less`, `-ous`, `-ity`, `-ism`, `-ize/-ise`, `-ies`, `-ly`, `-ed`).
   - Handles silent final `e`, doubled consonants, soft `c`, and final/post-consonant `y` as vowel `ी`/`ि`.
   - **Verified on `"southern"` bypassing the dictionary:** `"सआउथएरन"` → **`"साउथर्न"`**.
2. **Expanded verified pronunciation dictionary (`_WORD_MAP`):**
   - Added directional/identity adjectives (`southern → साउदर्न`, `northern`, `eastern`, `western`, `american`, `british`, `european`, `asian`, Indian language names), cities (`bengaluru`, `bangalore`, `mumbai`, `delhi`, `chennai`, `hyderabad`, `kolkata`), common domain terms, and title abbreviations (`dr`, `mr`, `mrs`, `ms`, `prof`, `st`, `etc`, `vs` with trailing dot suppression on `Dr.`).
3. **Deterministic spoken-English numbers, ordinals & acronyms:**
   - Years (`2026 → ट्वेंटी ट्वेंटी सिक्स`), cardinals (`24 → ट्वेंटी फ़ोर`), ordinals (`1st → फ़र्स्ट`, `2nd → सेकंड`).
   - Acronyms & plural/alnum abbreviations (`AI`, `API`, `ASR`, `BBC`, `CNN`, `CPU`, `GPU`, `MP4`, `PDF`, `RAM`, `TTS`, `TV`, `UI`, `UK`, `URL/URLs`, `US`, `USA`, `VRAM`, `WAV`, etc.) plus letter-name fallback for unknown vowel-less 2–4 letter acronyms.
4. **Honesty & telemetry metadata:**
   - Every call explicitly returns `dict_coverage_pct`, `number_count`, `acronym_count`, `unknown_words`, and `method = "hybrid_lexicon_plus_matra_g2p"`.
   - Never invents missing speech or translates meaning into Hindi; original speaker reference audio files are never modified.

---

## 3. Live & Stress-Test Results

### Live Diarized Speaker Reference Prep (Both Phase 5 HI & KN Runs)

| Speaker | EN Transcript (ASR-Verified) | Dict Coverage | Unknown Words | Result |
|---|---|---:|---|---|
| `SPEAKER_00` | *"And not just that, all right? If you're a Southern, if you cannot have a..."* | **`100.0%`** *(was `93.3%`)* | `[]` | **`"साउदर्न"`** *(was `"सआउथएरन"`!)* |
| `SPEAKER_01` | *"this is not how you are supposed to talk"* | **`100.0%`** | `[]` | `verified=True` |
| `SPEAKER_02` | *"This is how you're nice accent."* | **`100.0%`** | `[]` | `verified=True` |
| `SPEAKER_03` | *"If you have a nice accent or something that means you are faking it."* | **`100.0%`** | `[]` | `verified=True` |

### Stress Tests: Unfamiliar Names, Numbers, Abbreviations, Acronyms & Loanwords (`5/5` ASCII-Clean)

| English Test Input | Devanagari Phonetic Output | ASCII / Digit Leak | Dict Cov | Unknown Words |
|---|---|---:|---:|---|
| `"If you are a Southern Indian speaking English."` | `"इफ़ यू आर अ साउदर्न इंडियन स्पीकिंग इंग्लिश."` | `False` | `100.0%` | `[]` |
| `"Dr. Priya Sharma and Marcus Jackson joined the AI podcast in 2026."` | `"डॉक्टर परिय शरम ऐंड मरकुस जकसोन जॉयनड द ए आई पॉडकास्ट इन ट्वेंटी ट्वेंटी सिक्स."` | `False` | `58.3%` | `priya, sharma, marcus, jackson, joined` |
| `"On the 1st and 2nd day, we tested GPU VRAM and API URLs with MP4 files."` | `"ऑन द फ़र्स्ट ऐंड सेकंड डे, वी टेसटेड जी पी यू वी रैम ऐंड ए पी आई यू आर एलज़ विद एम पी फ़ोर फ़िलेस."` | `False` | `87.5%` | `tested, files` |
| `"About 24 minutes in Bengaluru, Hyderabad, and Chennai for BBC and CNN."` | `"अबाउट ट्वेंटी फ़ोर मिनट्स इन बेंगलुरु, हैदराबाद, ऐंड चेन्नई फ़ॉर बी बी सी ऐंड सी एन एन."` | `False` | `100.0%` | `[]` |
| `"Supernatural storytelling with awesome technology and coffee."` | `"सुपेरनटुरल सटोरिटेलइंग विद ऑसोम टेकनोलोगी ऐंड कोफ़ी."` | `False` | `28.6%` | `supernatural, storytelling, awesome, technology, coffee` |

---

## 4. Honest Remaining G2P Limitations
- **Rule-based fallback on out-of-dictionary words** (English's irregular spelling-to-sound rules) still produces imperfect approximations for unseen names and words — e.g., `priya → परिय`, `sharma → शरम`, `marcus → मरकुस`, `jackson → जकसोन`, `files → फ़िलेस`, `technology → टेकनोलोगी`, `coffee → कोफ़ी`.
- These words are **explicitly listed in `unknown_words`** and lower `dict_coverage_pct`, so they are never falsely reported as dictionary-verified.
- **Recommended future upgrade (optional, requires user approval to install a new package):** integrating a verified offline pronunciation lexicon such as `cmudict` / `pronouncing` (mapping ARPAbet phonemes directly to Devanagari) would eliminate nearly all unseen-word spelling approximations without modifying PyTorch/CUDA.
