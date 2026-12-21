#!/usr/bin/env python3
"""Tune Annif inference limit and score threshold on a labelled validation CSV.

The input JSONL must contain full ranked predictions from predict_annif.py. Each
candidate applies a score threshold followed by a top-limit cutoff, then uses the
shared BK metrics. The best candidate maximizes macro-F1 over the full vocabulary.
"""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))

from bk_metrics import build_multihot, ranking_metrics, set_metrics
from eval_annif_shared import gold_key, load_classes

DEFAULT_VAL_CSV = REPO_DIR / "data-pipeline" / "data" / "splits" / "default" / "val.csv"
DEFAULT_VOCAB = SCRIPT_DIR / "data" / "projects" / "bk-main" / "bk_hauptklassen.tsv"
DEFAULT_OUTPUT = SCRIPT_DIR / "data" / "tuning_val.json"
DEFAULT_LIMITS = [1, 2, 3, 5, 10, 48]
DEFAULT_THRESHOLDS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]


def int_list(value):
    """Parse a comma-separated list of positive integers."""
    try:
        values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("limits must be positive integers")
    return values


def float_list(value):
    """Parse a comma-separated list of finite, non-negative thresholds."""
    try:
        values = sorted({float(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values or any(not math.isfinite(item) or item < 0 for item in values):
        raise argparse.ArgumentTypeError("thresholds must be finite and non-negative")
    return values


def load_prediction_occurrences(pred_path):
    """Load scored predictions grouped by ID while preserving repeated rows."""
    predictions = {}
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            doc_id = str(rec["id"])
            scored = [(p["notation"], p["score"]) for p in rec["ranked"]]
            predictions.setdefault(doc_id, []).append(scored)
    return predictions


def load_validation_data(pred_path, csv_path, classes):
    """Load aligned gold labels and scored predictions, rejecting invalid rows."""
    predictions = load_prediction_occurrences(pred_path)
    class_set = set(classes)
    gold_lists = []
    scored_lists = []
    occurrence_indices = {}

    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "id" not in reader.fieldnames or "bk_column" not in reader.fieldnames:
            raise ValueError("validation CSV must contain id and bk_column columns")
        for row in reader:
            doc_id = row["id"]
            occurrence = occurrence_indices.get(doc_id, 0)
            if doc_id not in predictions or occurrence >= len(predictions[doc_id]):
                raise ValueError(f"no prediction for document {doc_id} occurrence {occurrence + 1}")
            occurrence_indices[doc_id] = occurrence + 1

            gold = [gold_key(part) for part in (row.get("bk_column") or "").split("|") if part.strip()]
            scored = predictions[doc_id][occurrence]
            unknown = sorted({key for key in gold + [key for key, _ in scored] if key not in class_set})
            if unknown:
                raise ValueError(f"unknown class key(s) {unknown} for document {doc_id}")
            gold_lists.append(gold)
            scored_lists.append(scored)

    if not gold_lists:
        raise ValueError("validation CSV contains no documents")
    return gold_lists, scored_lists


def apply_cutoff(scored, limit, threshold):
    """Apply score thresholding and then retain at most limit ranked labels."""
    return [key for key, score in scored if score >= threshold][:limit]


def select_best(trials):
    """Select by macro-F1, micro-F1, then lower limit and threshold."""
    return min(
        trials,
        key=lambda trial: (
            -trial["metrics"]["f1_macro"],
            -trial["metrics"]["f1_micro"],
            trial["limit"],
            trial["threshold"],
        ),
    )


def evaluate_grid(gold_lists, scored_lists, classes, limits, thresholds):
    """Evaluate every limit/threshold pair and return trials plus ranking metrics."""
    ranked_lists = [[key for key, _ in scored] for scored in scored_lists]
    y_true, _ = build_multihot(gold_lists, [[] for _ in gold_lists], classes)
    trials = []

    for limit, threshold in itertools.product(limits, thresholds):
        pred_lists = [apply_cutoff(scored, limit, threshold) for scored in scored_lists]
        _, y_pred = build_multihot(gold_lists, pred_lists, classes)
        trials.append({
            "limit": limit,
            "threshold": threshold,
            "empty_predictions": sum(not pred for pred in pred_lists),
            "metrics": set_metrics(y_true, y_pred),
        })

    return trials, ranking_metrics(gold_lists, ranked_lists)


def write_json(path, results):
    """Write tuning results as UTF-8 JSON, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def parse_args():
    """Parse command-line arguments for validation tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred_file", type=Path, help="full ranked prediction JSONL from predict_annif.py")
    parser.add_argument("csv_file", type=Path, nargs="?", default=DEFAULT_VAL_CSV,
                        help=f"labelled validation CSV (default: {DEFAULT_VAL_CSV})")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB,
                        help="Annif vocabulary TSV used to define the class set")
    parser.add_argument("--limits", type=int_list, default=DEFAULT_LIMITS,
                        help="comma-separated positive result limits (default: 1,2,3,5,10,48)")
    parser.add_argument("--thresholds", type=float_list, default=DEFAULT_THRESHOLDS,
                        help="comma-separated non-negative score thresholds (default: 0,0.01,0.05,0.1,0.2,0.5)")
    parser.add_argument("--json", dest="json_out", type=Path, default=DEFAULT_OUTPUT,
                        help=f"output JSON path (default: {DEFAULT_OUTPUT})")
    return parser.parse_args()


def main():
    """Run the validation grid search and report the selected inference cutoff."""
    args = parse_args()
    try:
        classes = load_classes(args.vocab)
        if not classes:
            raise ValueError(f"vocabulary contains no classes: {args.vocab}")
        gold_lists, scored_lists = load_validation_data(args.pred_file, args.csv_file, classes)
        trials, ranking = evaluate_grid(
            gold_lists, scored_lists, classes, args.limits, args.thresholds
        )
        best = select_best(trials)
        results = {
            "csv_file": str(args.csv_file),
            "pred_file": str(args.pred_file),
            "vocab_file": str(args.vocab),
            "documents": len(gold_lists),
            "no_gold": sum(not gold for gold in gold_lists),
            "selection_metric": "f1_macro",
            "tie_breakers": ["f1_micro", "lower limit", "lower threshold"],
            "limits": args.limits,
            "thresholds": args.thresholds,
            "ranking": ranking,
            "trials": trials,
            "best": best,
        }
        write_json(args.json_out, results)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print(f"Documents: {len(gold_lists)}  (no gold: {results['no_gold']})")
    print("limit  threshold  f1_macro  f1_micro  empty_predictions")
    for trial in trials:
        metrics = trial["metrics"]
        print(f"{trial['limit']:>5}  {trial['threshold']:>9g}  "
              f"{metrics['f1_macro']:>8.4f}  {metrics['f1_micro']:>8.4f}  "
              f"{trial['empty_predictions']:>17}")
    print(f"\nBest by f1_macro: limit={best['limit']}, threshold={best['threshold']:g}")
    print(f"  f1_macro={best['metrics']['f1_macro']:.6f}  "
          f"f1_micro={best['metrics']['f1_micro']:.6f}  "
          f"f1_macro_present={best['metrics']['f1_macro_present']:.6f}")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
