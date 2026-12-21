#!/usr/bin/env python3
"""Regenerate SBB-BK evaluation JSON with a validation-tuned operating point.

The tuned limit and threshold are read from tune_annif.py output. Full-list
ranking metrics and the original top-k blocks are retained, while set_metrics
also contains a ``tuned`` block for the selected multi-label operating point.
"""

import argparse
import json
from pathlib import Path

from tune_annif import REPO_DIR, apply_cutoff, load_classes, load_validation_data, write_json
from bk_metrics import build_multihot, ranking_metrics, set_metrics

TOP_K = (1, 2, 3, 5)


def resolve_repo_path(value):
    """Resolve a stored relative path against the repository root when possible."""
    path = Path(value)
    if path.is_absolute():
        return path
    repo_path = REPO_DIR / path
    return repo_path if repo_path.exists() else path


def build_results(tuning_path, pred_path, csv_path):
    """Build compatible evaluation results using the tuning file's best cutoff."""
    with open(tuning_path, encoding="utf-8") as fh:
        tuning = json.load(fh)
    best = tuning["best"]
    classes = load_classes(resolve_repo_path(tuning["vocab_file"]))
    gold_lists, scored_lists = load_validation_data(pred_path, csv_path, classes)
    ranked_lists = [[key for key, _ in scored] for scored in scored_lists]
    y_true, _ = build_multihot(gold_lists, [[] for _ in gold_lists], classes)

    set_results = {}
    for k in TOP_K:
        pred_lists = [ranked[:k] for ranked in ranked_lists]
        _, y_pred = build_multihot(gold_lists, pred_lists, classes)
        set_results[f"top_{k}"] = set_metrics(y_true, y_pred)

    limit = best["limit"]
    threshold = best["threshold"]
    tuned_lists = [apply_cutoff(scored, limit, threshold) for scored in scored_lists]
    _, y_tuned = build_multihot(gold_lists, tuned_lists, classes)
    tuned_metrics = set_metrics(y_true, y_tuned)
    set_results["tuned"] = tuned_metrics

    return {
        "csv_file": str(csv_path),
        "pred_file": str(pred_path),
        "documents": len(gold_lists),
        "no_gold": sum(not gold for gold in gold_lists),
        "empty_prediction": sum(not ranked for ranked in ranked_lists),
        "ranking": ranking_metrics(gold_lists, ranked_lists),
        "set_metrics": set_results,
        "pred_k": ",".join(str(k) for k in TOP_K),
        "tuned": {
            "limit": limit,
            "threshold": threshold,
            "empty_predictions": sum(not pred for pred in tuned_lists),
            "validation_csv": tuning.get("csv_file"),
            "selection_metric": tuning.get("selection_metric"),
        },
    }, tuned_metrics


def parse_args():
    """Parse paths for one tuned evaluation result and optional copies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuning_file", type=Path, help="JSON written by tune_annif.py")
    parser.add_argument("pred_file", type=Path, help="full ranked prediction JSONL")
    parser.add_argument("csv_file", type=Path, help="labelled evaluation CSV")
    parser.add_argument("output_file", type=Path, help="destination evaluation JSON")
    parser.add_argument("--copy-to", type=Path, action="append", default=[],
                        help="also write the same JSON to this path; may be repeated")
    return parser.parse_args()


def main():
    """Regenerate one evaluation JSON and report its tuned metrics."""
    args = parse_args()
    try:
        results, tuned_metrics = build_results(args.tuning_file, args.pred_file, args.csv_file)
        write_json(args.output_file, results)
        for copy_path in args.copy_to:
            write_json(copy_path, results)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    tuned = results["tuned"]
    print(f"Wrote {args.output_file}")
    for copy_path in args.copy_to:
        print(f"Wrote {copy_path}")
    print(f"Tuned limit={tuned['limit']}, threshold={tuned['threshold']:g}; "
          f"macro-F1={tuned_metrics['f1_macro']:.6f}, "
          f"micro-F1={tuned_metrics['f1_micro']:.6f}, "
          f"empty={tuned['empty_predictions']}")


if __name__ == "__main__":
    main()
