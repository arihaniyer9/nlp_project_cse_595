from pathlib import Path

import pytest

from tf.config import Config, load_config, parse_overrides
from tf.data.prompts import format_pct, render_user_message

ROOT = Path(__file__).resolve().parents[1]


def test_all_configs_load_and_hash_stably():
    hashes = {}
    for p in sorted((ROOT / "configs").rglob("*.yaml")):
        c = load_config(p)
        assert isinstance(c, Config)
        assert c.hash() == load_config(p).hash()
        hashes[p.name] = c.hash()
    assert len(set(hashes.values())) == len(hashes)  # every config is distinct


def test_overrides_change_hash():
    base = load_config(ROOT / "configs" / "rl.yaml")
    other = load_config(ROOT / "configs" / "rl.yaml", parse_overrides(["train.lr=5e-5"]))
    assert other.train.lr == 5e-5 and other.hash() != base.hash()
    with pytest.raises(KeyError):
        load_config(ROOT / "configs" / "rl.yaml", {"train": {"not_a_key": 1}})


@pytest.mark.parametrize("t,s", [(0.05, "5"), (0.2, "20"), (0.15, "15"), (0.95, "95"), (0.85, "85")])
def test_format_pct(t, s):
    assert format_pct(t) == s


def test_templates():
    msg = render_user_message("threshold", "What is 2+2?", t=0.35, abstain_word="UNKNOWN")
    assert "35%" in msg and "UNKNOWN" in msg and "What is 2+2?" in msg
    forced = render_user_message("forced", "Q?")
    assert "UNKNOWN" not in forced and "best guess" in forced
    assert render_user_message("probe", "Q?").strip() == "Question: Q?"
    opt = render_user_message("abstain_option", "Q?", abstain_word="UNKNOWN")
    assert "UNKNOWN" in opt and "%" not in opt and "Q?" in opt
    with pytest.raises(ValueError):
        render_user_message("threshold", "Q?")
