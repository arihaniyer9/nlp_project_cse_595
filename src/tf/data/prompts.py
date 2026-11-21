"""The four prompt templates and chat-template rendering.

1. threshold: question + "answer only if more than {t_pct}% confident, else reply {ABSTAIN}".
2. forced: question, no abstain option, asks for a best guess (used for forced answers and p-hat).
3. probe: question alone (threshold-free; used for hidden-state probes).
4. abstain_option: question + "if you do not know, reply {ABSTAIN}", no threshold (Base's own
   answer-vs-abstain log-odds m_q for H3; the probe prompt never offers the abstain word, so its
   first-token P(abstain) is near zero for every question and carries no preference).

P(abstain) is the probability that the first generated token after the chat template's
assistant header is the abstain token; P(answer) = 1 - P(abstain).
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Literal

TemplateName = Literal["threshold", "forced", "probe", "abstain_option"]
DEFAULT_ABSTAIN = "UNKNOWN"
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TEMPLATES_DIR = _REPO_ROOT / "prompts"


@cache
def load_template(name: TemplateName, templates_dir: str | Path = DEFAULT_TEMPLATES_DIR) -> str:
    return (Path(templates_dir) / f"{name}.txt").read_text().strip()


def format_pct(t: float) -> str:
    """0.05 -> '5', 0.2 -> '20', 0.95 -> '95'."""
    pct = round(t * 100, 6)
    return str(int(pct)) if float(pct).is_integer() else f"{pct:g}"


def render_user_message(
    name: TemplateName,
    question: str,
    t: float | None = None,
    abstain_word: str = DEFAULT_ABSTAIN,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
) -> str:
    """Fill a template with the question (and threshold for the threshold prompt)."""
    tmpl = load_template(name, str(templates_dir))
    if name == "threshold":
        if t is None:
            raise ValueError("threshold prompt requires t")
        return tmpl.format(question=question.strip(), t_pct=format_pct(t), ABSTAIN=abstain_word)
    if name == "abstain_option":
        return tmpl.format(question=question.strip(), ABSTAIN=abstain_word)
    return tmpl.format(question=question.strip())


def apply_chat(tokenizer: Any, user_message: str, enable_thinking: bool = False) -> str:
    """Render a single-turn chat with the assistant header appended (generation prompt).

    ``enable_thinking`` is passed for Qwen3 (False = non-thinking mode, which inserts an
    empty think block so the first generated token is the answer).
    """
    messages = [{"role": "user", "content": user_message}]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if "qwen3" in getattr(tokenizer, "name_or_path", "").lower():
        kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(messages, **kwargs)


def build_prompt(
    tokenizer: Any,
    name: TemplateName,
    question: str,
    t: float | None = None,
    abstain_word: str = DEFAULT_ABSTAIN,
    enable_thinking: bool = False,
    templates_dir: str | Path = DEFAULT_TEMPLATES_DIR,
) -> str:
    return apply_chat(tokenizer, render_user_message(name, question, t, abstain_word, templates_dir), enable_thinking)


def abstain_token_id(tokenizer: Any, abstain_word: str = DEFAULT_ABSTAIN) -> int:
    """Token id of the abstain word at the start of the assistant turn (must be one token)."""
    ids = tokenizer.encode(abstain_word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"abstain word {abstain_word!r} is {len(ids)} tokens for {getattr(tokenizer, 'name_or_path', '?')}")
    return int(ids[0])
