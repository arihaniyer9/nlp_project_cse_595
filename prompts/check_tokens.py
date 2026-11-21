"""Verify that the abstain word is a single token in every candidate tokenizer.

Usage:
    python prompts/check_tokens.py [--word UNKNOWN]

Downloads only tokenizer files. Exits non-zero if any tokenizer splits the word.
Checked 2026-11-12: "UNKNOWN" is token id 51378 in all four tokenizers below.
"""

from __future__ import annotations

import argparse
import sys

CANDIDATES = [
    "Qwen/Qwen2.5-0.5B-Instruct",  # dry-run model
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen3-4B",
]


def check(word: str, models: list[str]) -> bool:
    from transformers import AutoTokenizer

    from tf.data.prompts import build_prompt

    ok = True
    for m in models:
        tok = AutoTokenizer.from_pretrained(m)
        ids = tok.encode(word, add_special_tokens=False)
        # Also check the word as the first assistant token, i.e. after the generation prompt, for
        # both prompts whose first token is read as the decision (threshold, abstain_option).
        # Same rendering as training (Qwen3 in non-thinking mode).
        for name, t in (("threshold", 0.55), ("abstain_option", None)):
            prefix = build_prompt(tok, name, "What is the capital of France?", t=t, abstain_word=word)
            full = tok.encode(prefix + word, add_special_tokens=False)
            base = tok.encode(prefix, add_special_tokens=False)
            tail = full[len(base):]
            status = "OK" if len(ids) == 1 and tail == ids else "FAIL"
            ok &= status == "OK"
            print(f"{status:4s} {m:32s} {name:15s} ids={ids} in-context={tail}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--word", default="UNKNOWN")
    ap.add_argument("--models", nargs="*", default=CANDIDATES)
    args = ap.parse_args()
    sys.exit(0 if check(args.word, args.models) else 1)


if __name__ == "__main__":
    main()
