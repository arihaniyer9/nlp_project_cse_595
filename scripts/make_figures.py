"""Render all report figures from outputs/results.json (or the mock fixture with --mock)."""

import argparse
from pathlib import Path

from tf.plots.figures import load_results, make_mock_results, render_all

from _common import ROOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "outputs" / "results.json")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures")
    ap.add_argument("--fmt", default="pdf")
    args = ap.parse_args()
    res = make_mock_results() if args.mock else load_results(args.results)
    for p in render_all(res, args.out, args.fmt):
        print(p)


if __name__ == "__main__":
    main()
