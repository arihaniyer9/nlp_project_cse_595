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


def _is_number_word(tok: str) -> bool:
    return tok in _UNITS or tok in _TENS or tok in _SCALES


def _parse_number_run(tokens: list[str], i: int) -> tuple[list[int], int]:
    """Parse the run of number words starting at ``tokens[i]``.

    Returns the numbers in the run and the index just after it. A word that cannot continue
    the current number starts a new one, so "nineteen forty five" is [19, 45] (not 19+40+5)
    and "one two" is [1, 2]. A unit may follow a tens word ("twenty one"); anything may
    follow "hundred" or a scale word; "and" is allowed only after "hundred" or a scale word.
    """
    numbers: list[int] = []
    total = current = 0
    last: str | None = None  # kind of the previous word in the current number
    j = i
    while j < len(tokens):
        tok = tokens[j]
        if tok in _UNITS:
            kind = "unit" if _UNITS[tok] < 10 else "teen"
            fits = last in (None, "hundred", "scale") or (last == "tens" and kind == "unit")
            value = _UNITS[tok]
        elif tok in _TENS:
            kind, fits, value = "tens", last in (None, "hundred", "scale"), _TENS[tok]
        elif tok == "hundred":
            kind, fits, value = "hundred", last in (None, "unit", "teen") and current < 100, 0
        elif tok in _SCALES:
            kind, fits, value = "scale", last != "scale", 0
        elif tok == "and" and last in ("hundred", "scale") and j + 1 < len(tokens) and (tokens[j + 1] in _UNITS or tokens[j + 1] in _TENS):
            j += 1
            continue
        else:
            break
        if not fits:  # this word starts a new number; reconsider it with a fresh state
            numbers.append(total + current)
            total = current = 0
            last = None
            continue
        if kind == "hundred":
            current = max(current, 1) * 100
        elif kind == "scale":
            total += max(current, 1) * _SCALES[tok]
            current = 0
        else:
            current += value
        last = kind
        j += 1
    numbers.append(total + current)
    return numbers, j


def _merge_years(numbers: list[int]) -> list[str]:
    """Read "nineteen forty five" ([19, 45]) as 1945 and "twenty twenty" ([20, 20]) as 2020."""
    out: list[str] = []
    k = 0
    while k < len(numbers):
        if k + 1 < len(numbers) and 11 <= numbers[k] <= 20 and 10 <= numbers[k + 1] <= 99:
            out.append(f"{numbers[k]}{numbers[k + 1]:02d}")
            k += 2
        else:
            out.append(str(numbers[k]))
            k += 1
    return out


def words_to_numbers(text: str) -> str:
    """Replace runs of English number words in normalized text with digits.

    "twenty one" -> "21", "one hundred and five" -> "105", "seven" -> "7",
    "nineteen forty five" -> "1945" (years are read as two-digit pairs, not summed).
    """
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if not _is_number_word(tokens[i]):
            out.append(tokens[i])
            i += 1
            continue
        numbers, i = _parse_number_run(tokens, i)
        out.extend(_merge_years(numbers))
    return " ".join(out)


def canonical(text: str) -> str:
    """Normalization used for matching: :func:`normalize_answer` then number words to digits."""
    return words_to_numbers(normalize_answer(text))
