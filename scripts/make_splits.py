"""Build the 8k/1k/2k TriviaQA splits (seed 595) and save question IDs to data/splits/*.json."""

from tf.data.splits import load_triviaqa, make_splits, save_splits

from _common import ROOT, base_parser, resolve_config


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = resolve_config(args)
    d = cfg.data
    ds = load_triviaqa(d.dataset, d.subset)
    cols = ["question_id", "question"]
    train = ds["train"].select_columns(cols).to_list()
    val = ds["validation"].select_columns(cols).to_list()
    splits = make_splits(train, val, d.n_train, d.n_dev, d.n_eval, d.seed)
    save_splits(splits, ROOT / d.splits_dir, meta={"dataset": d.dataset, "subset": d.subset, "seed": d.seed})
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
