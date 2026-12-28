import os
import sys
import time
import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def test_nllb():
    model_name = "facebook/nllb-200-distilled-600M"
    print(f"Loading tokenizer for {model_name}...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    print(f"Tokenizer loaded in {time.time() - t0:.2f}s")

    print(f"Loading model {model_name}...")
    t0 = time.time()
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.2f}s")

    test_sentences = [
        "Welcome everyone.",
        "Today we will demonstrate real-time AI video dubbing.",
        "DubSync AI synchronizes speech and translation."
    ]

    for target_lang, nllb_code, lang_name in [("hi", "hin_Deva", "Hindi"), ("kn", "kan_Knda", "Kannada")]:
        print(f"\n--- Testing translation to {lang_name} ({target_lang} -> {nllb_code}) ---")
        target_token_id = tokenizer.convert_tokens_to_ids(nllb_code)
        
        inputs = tokenizer(test_sentences, return_tensors="pt", padding=True, truncation=True, max_length=128)
        
        t0 = time.time()
        with torch.inference_mode():
            generated_tokens = model.generate(
                **inputs,
                forced_bos_token_id=target_token_id,
                max_length=128,
                num_beams=2
            )
        translations = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        dur = time.time() - t0
        print(f"Batch generation completed in {dur:.2f}s")
        
        for orig, trans in zip(test_sentences, translations):
            print(f"EN: {orig}")
            print(f"-> {lang_name}: {trans}\n")

if __name__ == "__main__":
    test_nllb()
