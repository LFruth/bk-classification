#!/usr/bin/env python3
"""Render the LaTeX results-table body from evaluation result JSONs.

Reads the random-baseline, SBB-BK, kev-classifier, and bk-XLM-R classifier results and
prints LaTeX rows for the results table to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Result loading
# ---------------------------------------------------------------------------


def load_json(path):
    """Read a JSON file; return None (with a warning) if unavailable."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except OSError as exc:
        print(f"warning: cannot read {path}: {exc}", file=sys.stderr)
        return None


def build_rows(results_dir, registry=False):
    """Collect (label, metrics) rows for one panel from the result files.

    ``registry`` selects the Text+ registry results instead of the test split.
    Returns (rows, n) where n is the evaluation-set size if reported.
    """
    rows = []
    n = None

    # Random baselines: uniform and weighted strategies
    random_file = results_dir / "random" / (
        "random_baseline_registry.json" if registry else "random_baseline_test.json"
    )
    random_payload = load_json(random_file)
    if random_payload:
        n = random_payload.get("n_rows")
        for name, strategy in random_payload.get("strategies", {}).items():
            rows.append(
                {
                    "label": f"Random ({name})",
                    "r5": strategy["metrics"].get("recall_at_5"),
                    "mrr": strategy["metrics"].get("mrr"),
                    "micro": strategy["metrics"].get("f1_micro"),
                    "macro": strategy["metrics"].get("f1_macro_present"),
                }
            )

    # SBB-BK variants: ranking metrics plus tuned set metrics when available
    sbb_kind = "registry" if registry else "test"
    for variant in ("t", "tds"):
        path = results_dir / "sbb-bk" / f"sbb-bk_results_{sbb_kind}_{variant}.json"
        payload = load_json(path)
        if payload is None:
            continue
        n = n or payload.get("documents")
        set_metrics = payload["set_metrics"]
        operating_metrics = set_metrics.get("tuned", set_metrics["top_1"])
        rows.append(
            {
                "label": "SBB-BK-" + variant.upper(),
                "r5": payload["ranking"]["recall_at_5"],
                "mrr": payload["ranking"]["mrr"],
                "micro": operating_metrics["f1_micro"],
                "macro": operating_metrics["f1_macro_present"],
            }
        )


    # Kev-9b results: decision-model evaluation
    kev_file = results_dir / "decision-model" / (
        "kev9b_registry_eval_rank_verify_results.json"
        if registry
        else "kev9b_test_rank_verify_results.json"
    )
    kev_payload = load_json(kev_file)
    if kev_payload:
        n = n or kev_payload.get("n_rows")
        rows.append(
            {
                "label": "Kev-9b",
                "r5": kev_payload["metrics"].get("recall_at_5"),
                "mrr": kev_payload["metrics"].get("mrr"),
                "micro": kev_payload["metrics"].get("f1_micro"),
                "macro": kev_payload["metrics"].get("f1_macro_present"),
            }
        )
    kev_file = results_dir / "decision-model" / (
        "kev27b_registry_eval_rank_verify_results.json"
        if registry
        else "kev27b_test_rank_verify_results.json"
    )
    kev_payload = load_json(kev_file)
    if kev_payload:
        n = n or kev_payload.get("n_rows")
        rows.append(
            {
                "label": "Kev-27b",
                "r5": kev_payload["metrics"].get("recall_at_5"),
                "mrr": kev_payload["metrics"].get("mrr"),
                "micro": kev_payload["metrics"].get("f1_micro"),
                "macro": kev_payload["metrics"].get("f1_macro_present"),
            }
        )
        
    
    # Classifier runs: one row per results file
    pattern = "*_registry_eval_results.json" if registry else "*_test_results.json"
    for path in sorted((results_dir / "classifier").glob(pattern)):
        payload = load_json(path)
        if payload is None:
            continue
        n = n or payload.get("n_rows_used")
        rows.append(
            {
                "label": path.stem.replace("_test_results", "").replace(
                    "_registry_eval_results", ""
                ),
                "r5": payload["metrics"]["recall_at_5"],
                "mrr": payload["metrics"]["mrr"],
                "micro": payload["metrics"]["f1_micro"],
                "macro": payload["metrics"]["f1_macro_present"],
            }
        )

    return rows, n


def format_n(n):
    """Format the evaluation-set size with LaTeX-safe thousands separators."""
    return f"{n:,}".replace(",", r"{,}")


def render_rows(rows):
    """Render the collected rows as LaTeX table body lines."""
    # Column maxima for bolding the best value per column
    best = {
        key: max((row[key] for row in rows if row.get(key) is not None), default=None)
        for key in ("r5", "mrr", "micro", "macro")
    }
    lines = []
    for row in rows:
        cells = []
        for key in ("r5", "mrr", "micro", "macro"):
            value = row.get(key)
            if value is None:
                cells.append("--")
            elif value == best.get(key):
                cells.append(f"\\textbf{{{value:.3f}}}")
            else:
                cells.append(f"{value:.3f}")
        lines.append(f"{row['label']} & {' & '.join(cells)} \\\\")
    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Render the LaTeX results-table body from evaluation results."
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Results directory (default: auto-detect)",
    )
    args = parser.parse_args()
    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        # The results directory sits next to the scripts directory in the repo
        script_dir = Path(__file__).resolve().parent
        results_dir = script_dir / "results"
        if not results_dir.is_dir():
            results_dir = script_dir.parent / "results"
            
    # Panel A: test split; Panel B: Text+ registry evaluation set
    rows, n = build_rows(results_dir)
    registry_rows, registry_n = build_rows(results_dir, registry=True)

    def header(label, n_text):
        """Panel header row in LaTeX."""
        return f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label} ($n = {format_n(n_text)}$)}}}}\\\\[2pt]"
    lines = [
        header("Panel A: Test split", n),
        *render_rows(rows),
        r"\midrule",
        header("Panel B: Text+ evaluation set", registry_n),
        *render_rows(registry_rows),
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
