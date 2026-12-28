# SECTION 1.5 — TRANSLATION ISSUES CATALOG (FOR SECTION 6)

**Catalog Date:** 2026-10-04T08:26:00Z  
**Scope:** Documents awkward, overly literal, or unidiomatic translation outputs observed from NLLB-200 during Section 1 and Section 1.5 validation on `two_person_test.mp4`.  
**Note:** As per instructions, translation was NOT altered in this section. These items are cataloged for resolution in Section 6.

---

## 1. Catalog of Identified Translation Issues

| # | English Source | Hindi Translation | Kannada Translation | Issue Type | Why It Affects Dubbing Quality |
|---|---|---|---|---|---|
| **1** | *"You got literally the sheen in you."* | आप शाब्दिक रूप से तुम में चमकता है। | ನಿಮ್ಮಂತೆಯೇ. ನೀವು ಅಕ್ಷರಶಃ ನಿನ್ನಲ್ಲಿ ಹೊಳೆಯುವ. | Literal pun translation | The name pun "sheen" is translated literally as "glow/shine" rather than keeping the proper name and wordplay context. |
| **2** | *"and today we're joined by the wonderful Dr. Sana Sajin."* | और आज हम शामिल हो गए हैं अद्भुत डॉ. साना साजिन द्वारा। | ಮತ್ತು ಇಂದು ನಾವು ಸೇರಿಕೊಂಡಿದ್ದೇವೆ ಅದ್ಭುತ ಡಾ. ಸನಾ ಸಜೀನ್ ಅವರಿಂದ. | Passive-agent syntax error | "हम शामिल हो गए हैं ... द्वारा" implies the hosts were joined by someone else instead of "हमारे साथ जुड़ी हैं डॉ. साना". |
| **3** | *"people who are bubbly and happy all the time."* | लोग जो बुलबुला और खुश हैं हर समय. | ಬೂದು ಮತ್ತು ಸಂತೋಷದ ಜನರು ಎಲ್ಲಾ ಸಮಯದಲ್ಲೂ. | Literal word translation | "bubbly" is translated literally as "बुलबुला" (soap bubble) in Hindi and "ಬೂದು" (grey) in Kannada instead of "हंसमुख / उत्साही" (cheerful). |
| **4** | *"I was watching all of your reels, I was like, your energy is contagious."* | मैं अपने सभी रीलों को देख रहा था, मैं था जैसे, अपनी ऊर्जा संक्रामक है. | ನಾನು ನಿಮ್ಮ ಎಲ್ಲಾ ರೋಲ್ಗಳನ್ನು ನೋಡುತ್ತಿದ್ದೆ, ನಾನು, ನಿಮ್ಮ ಶಕ್ತಿ ಸಾಂಕ್ರಾಮಿಕವಾಗಿದೆ. | Calque colloquialism ("I was like") | Colloquial filler "I was like" is translated as word-for-word "मैं था जैसे", which is ungrammatical in spoken Hindi. |
| **5** | *"We started with medicine, right? Should we go there?"* | हम दवा के साथ शुरू किया, है ना? हम वहाँ जाना चाहिए? | ನಾವು ಔಷಧದೊಂದಿಗೆ ಪ್ರಾರಂಭಿಸಿದ್ದೇವೆ, ಸರಿ? ನಾವು ಅಲ್ಲಿಗೆ ಹೋಗಬೇಕೇ? | Postposition case mismatch | "हम दवा के साथ शुरू किया" misses the ergative marker "हमने ... शुरुआत की". |
| **6** | *"So why did I want to be a doctor? Yeah. Somehow, because my family..."* | तो मैं क्यों चाहता था हाँ. किसी तरह, क्योंकि मेरे परिवार में... | ಹಾಗಾದರೆ ನಾನು ಯಾಕೆ ಬಯಸಿದ್ದೆ ಹೌದು. ಹೇಗಾದರೂ, ನನ್ನ ಕುಟುಂಬದಲ್ಲಿ... | Missing gender agreement | "चाहता था" uses masculine gender for a female speaker ("Dr. Sana Sajan"). |

---

## 2. Recommendations for Section 6 (Translation Refinement)
1. **Context & Speaker Gender Awareness:** Feed speaker gender (`female`) into translation prompt or post-processing rules to ensure correct inflection (`चाहती थी` vs `चाहता था`).
2. **Idiomatic Indian Conversational Mapping:** Map colloquial English idioms (*bubbly*, *I was like*, *sheen in you*) to natural conversational expressions.
3. **Ergative Marker Calibration:** Ensure correct Hindi ergative markers (`ने`) for transitive past verbs (`हमने शुरुआत की`).
