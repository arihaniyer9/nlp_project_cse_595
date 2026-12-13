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


KL_CONFIGS = ["rl.yaml", "rl_target.yaml", "rl_bonus.yaml", "rl_2epoch.yaml", "sweeps/calibrate_delta.yaml",
              "sweeps/rl_bonus_calibrated.yaml", "sweeps/rl_lr1e-5.yaml", "sweeps/rl_lr2e-5.yaml", "sweeps/rl_lr5e-5.yaml",
              "sweeps/rl_target_lambda0.1.yaml", "sweeps/rl_target_lambda0.3.yaml", "sweeps/rl_target_lambda1.0.yaml",
              "rl_selected.yaml", "rl_target_selected.yaml", "rl_bonus_selected.yaml"]


@pytest.mark.parametrize("name,condition,lr,lam,delta", [
    ("rl_selected.yaml", "rl", 2e-5, 0.0, 0.0),
    ("rl_target_selected.yaml", "rl_target", 2e-5, 0.3, 0.0),
    ("rl_bonus_selected.yaml", "rl_bonus", 2e-5, 0.0, 48.52229),
])
def test_selected_configs_match_the_sweeps(name, condition, lr, lam, delta):
    """K6 winners (05_Sweeps/sweeps.md) and the K5 delta with the KL term."""
    t = load_config(ROOT / "configs" / name).train
    assert (t.condition, t.lr, t.target_lambda, t.bonus_delta, t.steps) == (condition, lr, lam, delta, 250)


@pytest.mark.parametrize("name", KL_CONFIGS)
def test_rl_conditions_use_the_kl_anchor(name):
    """Deviation 2026-11-29: every RL-based condition has the same KL term, including the decision token."""
    t = load_config(ROOT / "configs" / name).train
    assert t.kl_coef == 0.00125 and t.kl_exclude_decision_token is False


@pytest.mark.parametrize("name", ["taps_accuracy.yaml", "conf.yaml", "base.yaml"])
def test_no_kl_outside_the_rl_conditions(name):
    t = load_config(ROOT / "configs" / name).train
    assert t.kl_coef == 0.0 and t.kl_exclude_decision_token is True
