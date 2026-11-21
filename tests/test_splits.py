import json

from tf.data.splits import dedup_by_question, load_split_ids, make_splits, save_splits, select_split_rows


def _records(prefix, n, dup_every=0):
    out = []
    for i in range(n):
        q = f"Question number {i}?" if not (dup_every and i % dup_every == 0 and i) else "The duplicated question?"
        out.append({"question_id": f"{prefix}{i:05d}", "question": q})
    return out


def test_counts_disjoint_and_deterministic(tmp_path):
    train = _records("tr", 300) + [{"question_id": "trX", "question": "question number 5"}]  # overlaps val text
    val = _records("va", 200, dup_every=50)
    s1 = make_splits(train, val, n_train=100, n_dev=40, n_eval=60, seed=595)
    s2 = make_splits(list(reversed(train)), list(reversed(val)), n_train=100, n_dev=40, n_eval=60, seed=595)
    assert s1 == s2
    assert [len(s1[k]) for k in ("train", "dev", "eval")] == [100, 40, 60]
    assert not set(s1["dev"]) & set(s1["eval"])
    save_splits(s1, tmp_path, meta={"seed": 595})
    assert load_split_ids("dev", tmp_path) == s1["dev"]
    assert json.loads((tmp_path / "train.json").read_text())["n"] == 100


def test_dedup():
    val = _records("va", 200, dup_every=50)
    assert len(dedup_by_question(val)) == 200 - 3 + 1


def test_train_excludes_heldout_text():
    train = [{"question_id": f"t{i}", "question": f"q{i}"} for i in range(50)]
    val = [{"question_id": f"v{i}", "question": f"q{i}"} for i in range(20)]
    s = make_splits(train, val, n_train=30, n_dev=5, n_eval=10, seed=1)
    held = {f"q{v[1:]}" for v in s["dev"] + s["eval"]}
    assert not held & {f"q{t[1:]}" for t in s["train"]}


def test_committed_splits_match_spec():
    """The committed data/splits/*.json files have the preregistered sizes, seed, and are disjoint."""
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1] / "data" / "splits"
    if not (root / "train.json").exists():
        pytest.skip("splits not generated yet (scripts/make_splits.py)")
    splits = {k: json.loads((root / f"{k}.json").read_text()) for k in ("train", "dev", "eval")}
    assert {k: v["n"] for k, v in splits.items()} == {"train": 8000, "dev": 1000, "eval": 2000}
    for v in splits.values():
        assert len(v["question_ids"]) == v["n"] == len(set(v["question_ids"]))
        assert v["meta"] == {"dataset": "mandarjoshi/trivia_qa", "subset": "rc.nocontext", "seed": 595}
    ids = [set(v["question_ids"]) for v in splits.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_select_split_rows_keeps_one_row_per_id():
    """TriviaQA repeats a question once per evidence document; each split ID must load once."""
    rows = [
        {"question_id": "q2", "question": "B", "doc": 1},
        {"question_id": "q1", "question": "A", "doc": 1},
        {"question_id": "q2", "question": "B", "doc": 2},
        {"question_id": "q3", "question": "C", "doc": 1},  # not in the split
        {"question_id": "q1", "question": "A", "doc": 2},
    ]
    out = select_split_rows(rows, {"q1", "q2"})
    assert [r["question_id"] for r in out] == ["q1", "q2"]
    assert all(r["doc"] == 1 for r in out)  # the first row seen is kept
