"""Recompute BM25 (and optionally dense/hybrid) on one dataset and compare with
the committed metrics. Used by CI.

    python -m ei.verify --data-dir data --dataset scifact --methods bm25_nostem bm25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .beir import CHECKSUMS, download, load
from .benchmark import DENSE_MODEL, run_dataset


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--dataset", default="scifact", choices=sorted(CHECKSUMS))
    parser.add_argument("--methods", nargs="+", default=["bm25_nostem", "bm25"])
    parser.add_argument("--tolerance", type=float, default=0.002, help="allowed nDCG@10 difference")
    args = parser.parse_args(argv)
    if {"bm25+ce", "hybrid+ce"} & set(args.methods):
        parser.error("re-ranking is too slow for CI; verify first-stage methods only")

    committed = json.loads((args.results / args.dataset / "metrics.json").read_text())["methods"]
    encoder = None
    if {"dense", "hybrid"} & set(args.methods):
        from .dense import sentence_transformer

        encoder = sentence_transformer(*DENSE_MODEL)
    data = load(download(args.dataset, args.data_dir))
    fresh = run_dataset(data, args.methods, None, encoder, None, log=lambda _: None)["summary"]["methods"]
    failures = 0
    for method in args.methods:
        expected, actual = committed[method]["ndcg@10"], fresh[method]["ndcg@10"]
        ok = abs(expected - actual) <= args.tolerance
        failures += not ok
        print(f"{method}: committed nDCG@10 {expected:.4f}, reproduced {actual:.4f} -> {'OK' if ok else 'MISMATCH'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
