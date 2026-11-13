"""TriviaQA answer normalization.

Follows the official TriviaQA evaluation normalization (lowercase, replace underscores,
strip punctuation, remove the articles a/an/the, collapse whitespace), with two additions
used for matching: Unicode accent folding and mapping of spelled-out numbers to digits.
"""

from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation) | {"‘", "’", "´", "`", "“", "”", "–", "—"}

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6}


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize_answer(text: str) -> str:
    """Official-style TriviaQA normalization plus accent folding."""
    text = strip_accents(text).lower().replace("_", " ")
    # Remove thousands separators inside numbers before punctuation is stripped.
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = "".join(" " if ch in _PUNCT else ch for ch in text)
    stripped = " ".join(_ARTICLES.sub(" ", text).split())
    # If the text is only articles (e.g. the gold answer is the letter "A"), keep it.
    return stripped if stripped else " ".join(text.split())


def words_to_numbers(text: str) -> str:
    """Replace runs of English number words in normalized text with digits.

    "twenty one" -> "21", "one hundred and five" -> "105", "seven" -> "7".
    """
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] not in _UNITS and tokens[i] not in _TENS and tokens[i] not in _SCALES:
            out.append(tokens[i])
            i += 1
            continue
        total, current, j, consumed = 0, 0, i, False
        while j < len(tokens):
            tok = tokens[j]
            if tok in _UNITS:
                current += _UNITS[tok]
            elif tok in _TENS:
                current += _TENS[tok]
            elif tok in _SCALES:
                scale = _SCALES[tok]
                if scale == 100:
                    current = max(current, 1) * 100
                else:
                    total += max(current, 1) * scale
                    current = 0
            elif tok == "and" and consumed and j + 1 < len(tokens) and (tokens[j + 1] in _UNITS or tokens[j + 1] in _TENS):
                pass
            else:
                break
            consumed = True
            j += 1
        if not consumed:
            out.append(tokens[i])
            i += 1
            continue
        out.append(str(total + current))
        i = j
    return " ".join(out)


def canonical(text: str) -> str:
    """Normalization used for matching: :func:`normalize_answer` then number words to digits."""
    return words_to_numbers(normalize_answer(text))
