"""Build disjoint TriviaQA splits (IDs only are saved and committed).

* train (8,000): sampled from the TriviaQA ``train`` split.
* dev (1,000) and eval (2,000): sampled from the ``validation`` split after
  deduplicating by normalized question text.

Questions whose normalized text appears in dev/eval are excluded from train. Sampling uses
``numpy.random.default_rng(seed)`` over records sorted by question ID, so the result does
not depend on loading order.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from tf.grading.normalize import normalize_answer


def _qkey(record: Mapping) -> str:
    return normalize_answer(record["question"])


def dedup_by_question(records: Iterable[Mapping]) -> list[Mapping]:
    """Keep the first record (by question ID order) for each normalized question text."""
    seen: set[str] = set()
    out = []
    for r in sorted(records, key=lambda r: r["question_id"]):
        k = _qkey(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def make_splits(
    train_records: Iterable[Mapping],
    val_records: Iterable[Mapping],
    n_train: int = 8000,
    n_dev: int = 1000,
    n_eval: int = 2000,
    seed: int = 595,
) -> dict[str, list[str]]:
    """Return question IDs for train/dev/eval.

    Args:
        train_records: records with ``question_id`` and ``question`` from the train split.
        val_records: same, from the validation split.
    """
    rng = np.random.default_rng(seed)
    val = dedup_by_question(val_records)
    if len(val) < n_dev + n_eval:
        raise ValueError(f"validation split has {len(val)} unique questions, need {n_dev + n_eval}")
    perm = rng.permutation(len(val))
    dev = [val[i] for i in perm[:n_dev]]
    ev = [val[i] for i in perm[n_dev : n_dev + n_eval]]
    held_out = {_qkey(r) for r in dev + ev}

    train_pool = [r for r in dedup_by_question(train_records) if _qkey(r) not in held_out]
    if len(train_pool) < n_train:
        raise ValueError(f"train pool has {len(train_pool)} questions, need {n_train}")
    tperm = rng.permutation(len(train_pool))
    train = [train_pool[i] for i in tperm[:n_train]]
    return {
        "train": sorted(r["question_id"] for r in train),
        "dev": sorted(r["question_id"] for r in dev),
        "eval": sorted(r["question_id"] for r in ev),
    }


def save_splits(splits: Mapping[str, list[str]], out_dir: str | Path, meta: Mapping | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        payload = {"split": name, "n": len(ids), "meta": dict(meta or {}), "question_ids": list(ids)}
        (out / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")


def load_split_ids(split: str, splits_dir: str | Path = "data/splits") -> list[str]:
    return json.loads((Path(splits_dir) / f"{split}.json").read_text())["question_ids"]


def load_triviaqa(dataset: str = "mandarjoshi/trivia_qa", subset: str = "rc.nocontext"):  # pragma: no cover - network
    """Load TriviaQA via ``datasets`` (returns a DatasetDict)."""
    from datasets import load_dataset

    return load_dataset(dataset, subset)


def load_questions(split: str, splits_dir: str | Path = "data/splits", dataset: str = "mandarjoshi/trivia_qa", subset: str = "rc.nocontext") -> list[dict]:  # pragma: no cover - network
    """Load full records (question, aliases) for one of our splits."""
    from tf.grading.alias import gold_aliases

    ids = set(load_split_ids(split, splits_dir))
    ds = load_triviaqa(dataset, subset)
    source = "train" if split == "train" else "validation"
    return [{"question_id": r["question_id"], "question": r["question"], "aliases": gold_aliases(r["answer"])}
            for r in select_split_rows(ds[source], ids)]


def select_split_rows(rows: Iterable[Mapping], ids: set[str]) -> list[Mapping]:
    """Rows whose ``question_id`` is in ``ids``: one row per ID (the first seen), sorted by ID.

    TriviaQA repeats a question once per evidence document, so without deduplication the dev
    split (1,000 IDs) loads as 1,796 records and some questions are counted several times.
    """
    seen: dict[str, Mapping] = {}
    for r in rows:
        if r["question_id"] in ids and r["question_id"] not in seen:
            seen[r["question_id"]] = r
    return [seen[q] for q in sorted(seen)]


def load_dryrun_questions() -> list[dict]:
    """Four hand-written questions bundled with the package for CPU dry runs."""
    path = Path(__file__).with_name("dryrun_questions.json")
    return json.loads(path.read_text())
