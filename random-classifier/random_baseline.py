# Random baseline for BK multi-label classification: ranks the full class universe
# per row (uniform or frequency-weighted random permutation) and cuts the predicted
# label set at a size sampled from the dataset's own label-count distribution, so
# set and ranking metrics see the same prediction. Uses no text, so it is a lower
# reference for the trained classifier on the same eval rows.
# Run: python scripts/random_baseline.py --eval-file data/registry_eval.csv

import argparse
import json
import logging
import math
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data-pipeline" / "bk_mapping"))
from bk_metrics import build_multihot, ranking_metrics, set_metrics
from bk_parser import Basisklassifikation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("random_baseline")

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = REPO_DIR / "data-pipeline" /  "data" / "splits" / "default" / "test.csv"
DEFAULT_OUT = REPO_DIR / "results" / "random" / "random_baseline_test.json"


# Maps a BK code to its base class (second level, e.g. 44.00) by walking up the broader chain.
def to_base_class(code, items):
    code = str(code).strip()
    if code not in items:
        return None
    if code.endswith(".00"):
        return code
    current = code
    for _ in range(10):
        broader = items.get(current, {}).get("broader") or []
        if not broader:
            return None
        current = broader[0]
        if current.endswith(".00"):
            return current
    return None


# Extracts ordered, de-duplicated base-class keys from one row's raw label field.
def row_gold(raw, items):
    keys = []
    for part in str(raw or "").replace(";", "|").split("|"):
        base = to_base_class(part.strip(), items)
        if base and base not in keys:
            keys.append(base)
    return keys


# Loads a CSV and returns the per-row gold base-class key lists.
def load_gold(path: Path, items: dict) -> list:
    df = pd.read_csv(path, low_memory=False, dtype=str)
    label_col = "bk_keys" if "bk_keys" in df.columns else "bk_column"
    logger.info("Loaded %d rows from %s (label column: %s)", len(df), path.name, label_col)
    return [row_gold(raw, items) for raw in df[label_col].fillna("")]


# Learns the label-count distribution (how many labels per row) from gold row lists.
def learn_counts(gold_lists: list) -> tuple[list, list]:
    counts = Counter(len(g) for g in gold_lists if g)
    values = sorted(counts)
    weights = [counts[v] for v in values]
    return values, weights


# Ranks the full class universe for one row: a uniform random permutation, or a
# frequency-weighted one (Plackett-Luce, drawn via exponential keys).
def rank_row(rng: random.Random, classes: list, class_weights: list, weighted: bool) -> list:
    if weighted:
        keys = [-math.log(1.0 - rng.random()) / w for w in class_weights]
        return [c for _, c in sorted(zip(keys, classes))]
    return rng.sample(classes, len(classes))


# Samples one row's prediction: a full ranking of the class universe plus the
# top-k cut as the predicted set, with k from the empirical label-count distribution.
def sample_row(rng: random.Random, count_values: list, count_weights: list,
               classes: list, class_weights: list, weighted: bool) -> tuple[list, list]:
    ranked = rank_row(rng, classes, class_weights, weighted)
    k = rng.choices(count_values, weights=count_weights, k=1)[0]
    return ranked, ranked[:k]


# Computes all evaluation metrics for one strategy: set metrics on the predicted
# sets and ranking metrics on the full ranked lists.
def compute_metrics(gold: list, ranked_lists: list, pred_lists: list) -> dict:
    classes_all = sorted({k for g in gold for k in g} | {k for p in pred_lists for k in p})
    y_true, y_pred = build_multihot(gold_lists=gold, pred_lists=pred_lists, classes=classes_all)
    metrics = set_metrics(y_true, y_pred)
    metrics.update(ranking_metrics(gold, ranked_lists))
    return metrics


# Parses CLI arguments for eval data, sampling seed and output path.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Random baseline for BK multi-label classification")
    p.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE,
                   help="CSV with labelled rows to predict on")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bk = Basisklassifikation()

    gold = load_gold(args.eval_file, bk.items)
    if not gold:
        raise SystemExit(f"No rows with labels found in {args.eval_file}")

    # Label-count distribution, class universe and sampling weights from the eval rows
    count_values, count_weights = learn_counts(gold)
    class_counts = Counter(k for g in gold for k in g)
    classes = sorted(k for k, item in bk.items.items() if k.endswith(".00"))
    class_weights = [class_counts[c] + 1 for c in classes]

    results = {
        "baseline": "random_baseline",
        "eval_file": str(args.eval_file),
        "seed": args.seed,
        "n_rows": len(gold),
        "strategies": {},
    }
    for strategy in ("uniform", "weighted"):
        weighted = strategy == "weighted"
        rng = random.Random(args.seed)
        predictions = [sample_row(rng, count_values, count_weights, classes, class_weights,
                                  weighted=weighted) for _ in gold]
        ranked_lists = [ranked for ranked, _ in predictions]
        pred_lists = [pred for _, pred in predictions]
        metrics = compute_metrics(gold, ranked_lists, pred_lists)
        results["strategies"][strategy] = {"metrics": metrics}

        print(f"== {strategy} ==")
        for name, value in metrics.items():
            print(f"{name:>14}: {value:.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved results to %s", args.out)


if __name__ == "__main__":
    main()
