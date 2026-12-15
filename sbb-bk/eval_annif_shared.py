#!/usr/bin/env python3
"""Evaluate Annif bk-main predictions with the shared metric definitions.

Reads the prediction JSONL produced by predict_annif.py plus the original dataset
CSV (gold in `bk_column`, Hauptklasse notations like "50.00 | 54.00") and reports
the shared set metrics (multi-hot, top-k predictions) and ranking metrics from
scripts/bk_metrics.py, so results are directly comparable with the random
baseline and the registry eval.

Usage (from the annif folder, with a Python that has numpy + scikit-learn):
    ..\\.venv\\Scripts\\python.exe eval_annif_shared.py \
        data/annif_preds_registry_eval.jsonl data/registry_eval.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from bk_metrics import build_multihot, ranking_metrics, set_metrics

VOCAB_PATH = Path(__file__).resolve().parent / "bk-hauptklassen-omikuji" / "bk_hauptklassen.tsv"


def load_classes(vocab_path):
    # ordered list of the 48 Hauptklasse keys from the model vocabulary
    classes = set()
    with open(vocab_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                classes.add(line.split("\t")[0].strip("<>").rstrip("/").rsplit("/", 1)[-1])
    return sorted(classes)


def gold_key(notation):
    # map a BK notation such as "50.00" to its Hauptklasse key "50"
    return notation.strip().split(".")[0]


def load_predictions(pred_path):
    # predictions keyed by document id: (Hauptklasse key, score) in rank order
    preds = {}
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            preds[rec["id"]] = [(p["notation"], p["score"]) for p in rec["ranked"]]
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred_file", help="prediction JSONL from predict_annif.py")
    ap.add_argument("csv_file", help="original dataset CSV with bk_column gold")
    ap.add_argument("--pred-k", default="1,2,3,5",
                    help="comma-separated k values for top-k set metrics (default: 1,2,3,5)")
    ap.add_argument("--pred-threshold", type=float, default=None,
                    help="use a score threshold instead of top-k cutoffs for the set metrics: "
                         "predicts every class with score >= threshold (overrides --pred-k)")
    ap.add_argument("--json", dest="json_out", help="write all metrics to this JSON file")
    args = ap.parse_args()

    classes = load_classes(VOCAB_PATH)
    preds = load_predictions(args.pred_file)

    gold_lists, ranked_lists, scored_lists = [], [], []
    with open(args.csv_file, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            gold = [gold_key(p) for p in row["bk_column"].split("|") if p.strip()]
            scored = preds.get(row["id"])
            if scored is None:
                sys.exit(f"ERROR: no prediction for document {row['id']}")
            ranked = [k for k, _ in scored]
            unknown = [k for k in gold + ranked if k not in classes]
            if unknown:
                sys.exit(f"ERROR: unknown class key(s) {unknown} for document {row['id']}")
            gold_lists.append(gold)
            ranked_lists.append(ranked)
            scored_lists.append(scored)

    empty_gold = sum(1 for g in gold_lists if not g)
    empty_pred = sum(1 for r in ranked_lists if not r)
    print(f"Documents: {len(gold_lists)}  (no gold: {empty_gold}, empty prediction: {empty_pred})")

    results = {
        "csv_file": args.csv_file,
        "pred_file": args.pred_file,
        "documents": len(gold_lists),
        "no_gold": empty_gold,
        "empty_prediction": empty_pred,
        "ranking": ranking_metrics(gold_lists, ranked_lists),
        "set_metrics": {},
    }

    print("\nRanking metrics (full ranked list, shared definitions):")
    for key, value in results["ranking"].items():
        print(f"  {key:<20} {value:.4f}")

    if args.pred_threshold is not None:
        pred_lists = [[k for k, s in scored if s >= args.pred_threshold] for scored in scored_lists]
        n_empty = sum(1 for p in pred_lists if not p)
        results["pred_threshold"] = args.pred_threshold
        label = f"threshold_{args.pred_threshold}"
        print(f"\nSet metrics (all predictions with score >= {args.pred_threshold} "
              f"as multi-label output; {n_empty} documents without any prediction):")
        y_true, y_pred = build_multihot(gold_lists, pred_lists, classes)
        metrics = set_metrics(y_true, y_pred)
        results["set_metrics"][label] = metrics
        for key, value in metrics.items():
            print(f"  {key:<20} {value:.4f}")
    else:
        results["pred_k"] = args.pred_k
        for k in [int(x) for x in args.pred_k.split(",")]:
            pred_lists = [ranked[:k] for ranked in ranked_lists]
            y_true, y_pred = build_multihot(gold_lists, pred_lists, classes)
            metrics = set_metrics(y_true, y_pred)
            results["set_metrics"][f"top_{k}"] = metrics
            print(f"\nSet metrics (top-{k} predictions as multi-label output):")
            for key, value in metrics.items():
                print(f"  {key:<20} {value:.4f}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
