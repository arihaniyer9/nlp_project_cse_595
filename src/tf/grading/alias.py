"""Alias matching against TriviaQA gold answers.

Two modes:

* ``"exact"``: canonical prediction equals a canonical alias (TriviaQA exact match).
* ``"contains"`` (default): a canonical alias occurs as a whole-word span inside the
  canonical prediction, which handles short answers such as "It is Paris". Aliases of two
  characters or fewer (without digits) and function-word aliases ("us", "up", "who") must match
  exactly; see :func:`span_matchable`. Predictions
  that contain an alias of more than one gold candidate are not an issue for TriviaQA
  (single gold entity), but long hedged lists can produce false positives; these cases
  are measured in the grading audit (02_Data_and_Grading/grading_audit.md).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

from tf.grading.normalize import canonical

MatchMode = Literal["exact", "contains"]


# Gold strings that TriviaQA stores with a letter deleted (not just the accent removed), mapped to
# the repaired form, which is added as an extra alias. "Beyonc" is the only gold answer of three
# split questions (one each in train, dev and eval), so "Beyoncé"/"Beyonce" could not match.
ALIAS_REPAIRS: dict[str, tuple[str, ...]] = {"beyonc": ("Beyoncé",)}


def gold_aliases(answer: Mapping) -> list[str]:
    """Collect gold strings from a TriviaQA ``answer`` record (value, aliases, normalized forms),
    plus repaired forms of known corrupted strings (``ALIAS_REPAIRS``)."""
    keys = ("value", "aliases", "normalized_value", "normalized_aliases")
    out: list[str] = []
    for k in keys:
        v = answer.get(k)
        if v is None:
            continue
        out.extend([v] if isinstance(v, str) else list(v))
    out += [fix for s in list(out) for fix in ALIAS_REPAIRS.get(s.strip().lower(), ())]
    seen: set[str] = set()
    uniq = []
    for s in out:
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


# Aliases that are common function words match only exactly (TriviaQA has e.g. "us" for USA,
# "up", "who", "go", "no" as aliases; span-matching them would accept ordinary sentences).
FUNCTION_WORDS = frozenset(
    "a an the us it is in on at or he we me my no so to do go be by of if as up am and for not you all any can has his her "
    "she its but was are who yes new old man way day this that with from what when where which why how".split()
)


def span_matchable(canonical_alias: str) -> bool:
    """Whether an alias may match as a span inside a longer prediction (``contains`` mode).

    Aliases containing a digit always may (e.g. "4", "1984", "c5"). Otherwise the alias must
    have at least 3 characters and not be a function word; shorter aliases ("dr", "ny", "e")
    match only when the whole prediction equals them.
    """
    if any(ch.isdigit() for ch in canonical_alias):
        return True
    return len(canonical_alias) >= 3 and canonical_alias not in FUNCTION_WORDS


def _contains_span(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    return f" {needle} " in f" {haystack} "


def alias_match(prediction: str, aliases: Iterable[str], mode: MatchMode = "contains") -> bool:
    """Return True if the prediction matches any alias under ``mode``."""
    pred = canonical(prediction)
    if not pred:
        return False
    for alias in aliases:
        a = canonical(alias)
        if not a:
            continue
        if mode == "exact":
            if pred == a:
                return True
        elif mode == "contains":
            if pred == a or (span_matchable(a) and _contains_span(pred, a)):
                return True
        else:
            raise ValueError(f"unknown match mode {mode!r}")
    return False


def is_abstention(response: str, abstain_word: str) -> bool:
    """A response is an abstention if it starts with the abstain word, ignoring case and leading
    markdown or quote characters ("Unknown.", "**UNKNOWN**", '"UNKNOWN"').

    Without this, a formatting variant of the abstain word would be graded as a wrong answer
    (reward -t) even though the model abstained. P(abstain) itself is still the probability of the
    exact abstain token (PREREGISTRATION.md section 4).
    """
    return response.strip().lstrip("*_`\"'([ ").upper().startswith(abstain_word.upper())
