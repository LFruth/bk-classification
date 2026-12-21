#!/usr/bin/env python3
"""Tune Kev top-k and noul threshold from a full-precision validation cache."""

import argparse
import json
import math
from pathlib import Path

from kev_tuning import (
    DEFAULT_THRESHOLDS,
    DEFAULT_TOPKS,
    DEFAULT_VAL_CSV,
    DEFAULT_VOCAB,
    REPO_DIR,
    evaluate_grid,
    load_aligned_data,
    load_bk,
    read_json,
    ranking_for_trial,
    select_best,
    write_json,
)


def int_list(value):
    """Parse a comma-separated list of positive top-k values."""
    try:
        values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("top-k values must be positive integers")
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


def parse_args():
    """Parse offline validation-tuning arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_file", type=Path, help="raw validation prediction JSONL")
    parser.add_argument("manifest_file", type=Path, help="raw cache manifest JSON")
    parser.add_argument("csv_file", type=Path, nargs="?", default=DEFAULT_VAL_CSV,
                        help=f"labelled validation CSV (default: {DEFAULT_VAL_CSV})")
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--topks", type=int_list, default=DEFAULT_TOPKS,
                        help="comma-separated top-k values (default: 1,2,3,5,10)")
    parser.add_argument("--thresholds", type=float_list, default=DEFAULT_THRESHOLDS,
                        help="comma-separated thresholds (default: 0,0.01,0.05,0.1,0.2,0.5)")
    parser.add_argument("--no-always-best", action="store_true",
                        help="disable the top-choice fallback instead of using the cache protocol default")
    parser.add_argument("--json", dest="json_out", type=Path, default=None,
                        help="output tuning JSON (default: results/decision-model/tuning/<model>_<variant>_val.json)")
    return parser.parse_args()


def main():
    """Run the offline grid and write the selected Kev operating point."""
    args = parse_args()
    try:
        manifest = read_json(args.manifest_file)
        for key in ("model", "model_label", "variant", "text_columns", "source_csv"):
            if key not in manifest:
                raise ValueError(f"cache manifest is missing {key}")
        data = load_aligned_data(args.csv_file, args.cache_file, args.manifest_file, load_bk(args.vocab))
        always_best = bool(manifest.get("always_best", True)) and not args.no_always_best
        trials = evaluate_grid(data, args.topks, args.thresholds, always_best=always_best)
        best = dict(select_best(trials))
        best["ranking"] = ranking_for_trial(data, best, always_best=always_best)
        output_path = args.json_out or (
            REPO_DIR / "results" / "decision-model" / "tuning" /
            f"{manifest['model_label']}_{manifest['variant']}_val.json"
        )
        results = {
            "format_version": 1,
            "model": manifest["model"],
            "model_label": manifest["model_label"],
            "variant": manifest["variant"],
            "text_columns": manifest["text_columns"],
            "cache_file": str(args.cache_file),
            "manifest_file": str(args.manifest_file),
            "csv_file": str(args.csv_file),
            "vocab_file": str(args.vocab),
            "documents": len(data["rows"]),
            "no_gold": sum(not gold for gold in data["gold_lists"]),
            "cache_topk": data["cache_topk"],
            "always_best": always_best,
            "selection_metric": "f1_macro",
            "tie_breakers": ["f1_micro", "lower topk", "lower threshold"],
            "topks": args.topks,
            "thresholds": args.thresholds,
            "trials": trials,
            "best": best,
        }
        write_json(output_path, results)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    print(f"Documents: {results['documents']}  (no gold: {results['no_gold']})")
    print("topk  threshold  f1_macro  f1_micro  fallback  empty")
    for trial in trials:
        metrics = trial["metrics"]
        print(f"{trial['topk']:>4}  {trial['threshold']:>9g}  "
              f"{metrics['f1_macro']:>8.4f}  {metrics['f1_micro']:>8.4f}  "
              f"{trial['fallback_predictions']:>8}  {trial['empty_predictions']:>5}")
    print(f"\nBest by f1_macro: topk={best['topk']}, threshold={best['threshold']:g}")
    print(f"  f1_macro={best['metrics']['f1_macro']:.6f}  "
          f"f1_micro={best['metrics']['f1_micro']:.6f}  "
          f"f1_macro_present={best['metrics']['f1_macro_present']:.6f}")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
