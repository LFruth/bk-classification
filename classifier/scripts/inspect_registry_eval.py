"""Per-resource inspection of registry eval predictions.

Joins a registry_eval_results.json (per-row predictions from eval_model.py)
with registry_eval.csv (the model inputs: titles, descriptions, bk_column) and
prints, for every resource, the model input text, the thresholded prediction and
the ground truth. Rows are split into two groups - with a description and with
title only / a very short description - and per-group metrics (P@1, exact set
match, micro/macro-F1, Hamming loss) show how much the description helps.
Writes a structured markdown report next to the results file.

Run:  python scripts/inspect_registry_eval.py
      python scripts/inspect_registry_eval.py --group no-desc --limit 20
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss

from classifier.scripts.bk_parser import Basisklassifikation
from classifier.scripts.text_input import build_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("inspect_registry_eval")

# Keep umlauts and other non-ASCII readable on Windows consoles where possible
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_FILE = REPO_DIR / "data" / "registry_eval.csv"
DESC_MIN_LEN = 80  # rows with a shorter description count as "title only"
SNIPPET_LEN = 300  # max characters of the input text shown per row


# Parses CLI arguments for the results file, the eval CSV and output options.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect registry eval predictions per resource.")
    p.add_argument("--results", type=Path,
                   help="registry_eval_results.json (default: newest models/*_registry_eval_results.json)")
    p.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE, help="CSV with the model inputs")
    p.add_argument("--group", choices=["all", "with-desc", "no-desc"], default="all",
                   help="Which rows to print (metrics are always reported for both groups)")
    p.add_argument("--desc-min-len", type=int, default=DESC_MIN_LEN,
                   help="Descriptions at least this long count as 'with description'")
    p.add_argument("--limit", type=int, default=0,
                   help="Show only the first N rows per group in output and report (0 = all)")
    p.add_argument("--snippet-len", type=int, default=SNIPPET_LEN,
                   help="Max input text characters shown per row")
    p.add_argument("--out", type=Path, help="Markdown report path (default: next to the results file)")
    return p.parse_args()


# Finds the newest registry_eval_results.json under models/ (by numeric prefix).
def newest_results_file() -> Path:
    def order(path: Path) -> int:
        head = path.name.split("_", 1)[0]
        return int(head) if head.isdigit() else -1

    best = max(REPO_DIR.glob("models/runs/*_registry_eval_results.json"), key=order, default=None)
    if best is None:
        sys.exit("No models/*_registry_eval_results.json found - run eval_model.py first")
    return best


# Loads the eval CSV and builds the model input text.
def load_inputs(eval_file: Path) -> pd.DataFrame:
    # low_memory=False: the chunked default parses numeric-looking bk_column values as floats
    df = pd.read_csv(eval_file, low_memory=False)
    df["text"] = df.apply(build_text, axis=1)
    return df


# Joins predictions and inputs on id and tags each row with its description group.
def merge_data(df: pd.DataFrame, results: dict, desc_min_len: int) -> pd.DataFrame:
    preds = {p["id"]: p for p in results["predictions"]}
    df = df.copy()
    df["pred"] = df["id"].astype(str).map(preds)
    missing_pred = int(df["pred"].isna().sum())
    missing_input = sorted(set(preds) - set(df["id"].astype(str)))
    if missing_pred:
        logger.warning("%d eval rows have no prediction entry", missing_pred)
    if missing_input:
        logger.warning("%d prediction ids missing from the eval CSV: %s", len(missing_input), missing_input[:5])
    df = df[df["pred"].notna()].reset_index(drop=True)
    df["true"] = df["pred"].map(lambda p: p["true"])
    df["predicted"] = df["pred"].map(lambda p: p["predicted"])
    df["top3"] = df["pred"].map(lambda p: p["top3"])
    desc_len = df["descriptions"].fillna("").astype(str).str.strip().str.len()
    df["group"] = np.where(desc_len >= desc_min_len, "with-desc", "no-desc")
    return df


# Computes metrics for a set of rows over the labels that occur in those rows.
def group_metrics(df: pd.DataFrame, rows: list, label2id: dict) -> Optional[dict]:
    if not rows:
        return None
    labels = sorted({k for idx in rows for k in df.at[idx, "true"] + df.at[idx, "predicted"] if k in label2id})
    col = {k: i for i, k in enumerate(labels)}
    y_true = np.zeros((len(rows), len(labels)), dtype=np.int32)
    y_pred = np.zeros((len(rows), len(labels)), dtype=np.int32)
    for i, idx in enumerate(rows):
        for k in df.at[idx, "true"]:
            if k in col:
                y_true[i, col[k]] = 1
        for k in df.at[idx, "predicted"]:
            if k in col:
                y_pred[i, col[k]] = 1
    hits = [bool(df.at[idx, "top3"]) and df.at[idx, "top3"][0]["key"] == df.at[idx, "true"][0] for idx in rows]
    return {
        "n": len(rows),
        "p_at_1": float(np.mean(hits)),
        "exact_match": float(np.mean([set(df.at[idx, "predicted"]) == set(df.at[idx, "true"]) for idx in rows])),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


# Collapses whitespace and truncates a text for display, marking the cut with an ellipsis.
def snippet(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# Prints one resource block to the console.
def print_row(row: pd.Series, display: dict, snippet_len: int) -> None:
    tag = "with description" if row["group"] == "with-desc" else "title only / short description"
    print(f"\n=== {row['id']}  [{tag}] ===")
    print(f"Input: {snippet(row['text'], snippet_len)}")
    truth = ", ".join(display.get(k, k) for k in row["true"]) or "(none)"
    probs = {t["key"]: t["prob"] for t in row["top3"]}
    predicted = ", ".join(f"{k} (p={probs[k]:.2f})" if k in probs else k for k in row["predicted"]) or "(none above threshold)"
    top3 = " | ".join(f"{display.get(t['key'], t['key'])} ({t['prob']:.2f})" for t in row["top3"])
    print(f"Truth:     {truth}")
    print(f"Predicted: {predicted}")
    print(f"Top-3:     {top3}")


# Prints the group comparison as a small console table.
def print_group_table(metrics: dict) -> None:
    print("\n=== Group comparison ===")
    print(f"{'Group':<24}{'Rows':>6}{'P@1':>8}{'Exact':>8}{'MicroF1':>9}{'MacroF1':>9}{'Hamming':>9}")
    for name, m in metrics.items():
        if not m:
            print(f"{name:<24}{0:>6}  (no rows)")
            continue
        print(f"{name:<24}{m['n']:>6}{m['p_at_1']:>8.3f}{m['exact_match']:>8.3f}"
              f"{m['f1_micro']:>9.3f}{m['f1_macro']:>9.3f}{m['hamming_loss']:>9.4f}")


# Escapes pipes and truncates a text so it is safe inside a markdown table cell.
def md_cell(text: str, limit: int) -> str:
    return snippet(text, limit).replace("|", "\\|")


# Renders one resource as a markdown table row.
def md_row(row: pd.Series, display: dict, snippet_len: int) -> str:
    truth = ", ".join(display.get(k, k) for k in row["true"]) or "(none)"
    probs = {t["key"]: t["prob"] for t in row["top3"]}
    predicted = ", ".join(f"{k} ({probs[k]:.2f})" if k in probs else k for k in row["predicted"]) or "(none above threshold)"
    top1 = f"{row['top3'][0]['key']} ({row['top3'][0]['prob']:.2f})" if row["top3"] else "-"
    hit = "yes" if row["top3"] and row["top3"][0]["key"] == row["true"][0] else "no"
    return (f"| `{row['id']}` | {md_cell(row['text'], snippet_len)} | {md_cell(truth, 200)} "
            f"| {md_cell(predicted, 200)} | {top1} | {hit} |")


# Renders the full markdown report: header, group comparison and one table per group.
def render_markdown(df: pd.DataFrame, results: dict, results_file: Path,
                    args: argparse.Namespace, metrics: dict, display: dict, groups: list) -> str:
    lines = ["# Registry eval inspection", ""]
    lines.append(f"- Results: `{results_file.name}` (model: `{results.get('model_dir', '-')}`)")
    try:
        eval_file_display = f"`{args.eval_file.relative_to(REPO_DIR)}`"
    except ValueError:
        eval_file_display = f"`{args.eval_file}`"
    lines.append(f"- Eval file: {eval_file_display}")
    n_with = int((df["group"] == "with-desc").sum())
    lines.append(f"- Rows compared: {len(df)} ({n_with} with description >= {args.desc_min_len} chars, "
                 f"{len(df) - n_with} title-only/short)")
    lines.append("- Group metrics are computed over the labels that occur in each group.")
    lines += ["", "## Group comparison", ""]
    lines.append("| Group | Rows | P@1 | Exact set match | Micro-F1 | Macro-F1 | Hamming loss |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, m in metrics.items():
        if not m:
            lines.append(f"| {name} | 0 | - | - | - | - | - |")
            continue
        lines.append(f"| {name} | {m['n']} | {m['p_at_1']:.3f} | {m['exact_match']:.3f} "
                     f"| {m['f1_micro']:.3f} | {m['f1_macro']:.3f} | {m['hamming_loss']:.4f} |")
    for group in groups:
        rows = list(df.index[df["group"] == group])
        title = (f"WITH description (>= {args.desc_min_len} chars)" if group == "with-desc"
                 else f"NO/short description (< {args.desc_min_len} chars)")
        lines += ["", f"## {title} - {len(rows)} rows", ""]
        if args.limit > 0:
            rows = rows[: args.limit]
            lines.append(f"(limited to the first {args.limit} rows via --limit)")
        lines.append("| id | input (title \\| description) | truth | predicted | top-1 | top-1 hit |")
        lines.append("|---|---|---|---|---|---|")
        for idx in rows:
            lines.append(md_row(df.loc[idx], display, args.snippet_len))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    results_file = args.results or newest_results_file()
    if not results_file.exists():
        sys.exit(f"Results file not found: {results_file}")
    with open(results_file, encoding="utf-8") as f:
        results = json.load(f)
    logger.info("Results: %s (model: %s)", results_file.name, results.get("model_dir", "-"))

    df = merge_data(load_inputs(args.eval_file), results, args.desc_min_len)
    bk = Basisklassifikation()
    display = {key: f"{key} {bk.get_label(key) or ''}".strip() for key in bk.items}
    label2id = {key: i for i, key in enumerate(display)}

    # Group comparison: overall plus both description groups, always in full
    metrics = {
        "ALL rows": group_metrics(df, list(df.index), label2id),
        "WITH description": group_metrics(df, list(df.index[df["group"] == "with-desc"]), label2id),
        "NO/short description": group_metrics(df, list(df.index[df["group"] == "no-desc"]), label2id),
    }
    print_group_table(metrics)

    # Per-row output for the selected groups
    groups = ["with-desc", "no-desc"] if args.group == "all" else [args.group]
    for group in groups:
        rows = list(df.index[df["group"] == group])
        if args.limit > 0:
            rows = rows[: args.limit]
        for idx in rows:
            print_row(df.loc[idx], display, args.snippet_len)

    out_name = results_file.name.replace("_registry_eval_results.json", "_registry_eval_inspection.md")
    out_path = args.out or results_file.with_name(out_name if out_name != results_file.name
                                                  else results_file.stem + "_inspection.md")
    out_path.write_text(render_markdown(df, results, results_file, args, metrics, display, groups), encoding="utf-8")
    logger.info("Wrote markdown report to %s", out_path)


if __name__ == "__main__":
    main()
