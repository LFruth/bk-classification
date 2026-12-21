# Evaluates the Kev decision model with rank-then-verify on one or more labelled CSVs, in
# one flat step per file: a single choice question over all BK base classes (.00) per row
# ranks the options, then the top-k candidates are each verified with a noul (yes/no)
# question, all sent in one request (the server caches the state, so the extra questions
# are cheap). No level-by-level walk. Each eval file gets its own predictions CSV, markdown
# report and results JSON, so e.g. the registry eval and the test split run in one go.
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

from bk_parser import Basisklassifikation
from kev_classifier import KEVClassifier

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from bk_metrics import build_multihot, ranking_metrics, set_metrics

DATA_DIR = REPO_DIR / "data-pipeline" / "data"
EVAL_FILE = DATA_DIR / "tplus" / "registry_eval.csv"
OUT_DIR = Path(__file__).resolve().parent

SCOPE = "base classes"


def load_eval_rows(path=EVAL_FILE, limit=None, sample=None, seed=42):
    # load labelled eval rows from a CSV, optionally reduced to a random sample or a limit
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if sample:
        random.Random(seed).shuffle(rows)
        rows = rows[:sample]
    if limit:
        rows = rows[:limit]
    return rows


def row_text(row):
    text = row['titles']
    if row['descriptions']:
        text += "\n" + row['descriptions']
    if row['subjects']:
        text += "\n" + row['subjects']
    return text


def base_gold(bk, bk_column):
    # base classes (.00) of a row's gold bk codes, hierarchy-walked for safety
    gold = set()
    for key in bk_column.split("|") if bk_column else []:
        current = key.strip()
        if current not in bk.items:
            continue
        if current.endswith(".00"):
            gold.add(current)
            continue
        for _ in range(10):
            broader = bk.items.get(current, {}).get("broader") or []
            if not broader:
                break
            current = broader[0]
            if current.endswith(".00"):
                gold.add(current)
                break
    return gold


def base_gold_ordered(bk, bk_column):
    # like base_gold, but keeps the row's own label order (first = primary) and de-duplicates
    gold = []
    for key in bk_column.split("|") if bk_column else []:
        current = key.strip()
        if current not in bk.items:
            continue
        if current.endswith(".00"):
            if current not in gold:
                gold.append(current)
            continue
        for _ in range(10):
            broader = bk.items.get(current, {}).get("broader") or []
            if not broader:
                break
            current = broader[0]
            if current.endswith(".00"):
                if current not in gold:
                    gold.append(current)
                break
    return gold


def class_counts(results, classes):
    # set-based per-class tp/fp/fn over the thresholded label sets
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    for r in results:
        for c in classes:
            if c in r["predicted_l2"] and c in r["gold"]:
                tp[c] += 1
            elif c in r["predicted_l2"]:
                fp[c] += 1
            elif c in r["gold"]:
                fn[c] += 1
    return tp, fp, fn


def per_class_report(results, classes):
    # per-class support/precision/recall/F1, skipping classes without support or predictions
    tp, fp, fn = class_counts(results, classes)
    rows = []
    for c in classes:
        support = tp[c] + fn[c]
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if support == 0 and tp[c] + fp[c] == 0:
            continue
        rows.append((c, support, p, r, f1))
    return rows


# Collapses whitespace and truncates a text for display, marking the cut with an ellipsis.
def snippet(text, limit):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# Escapes pipes and truncates a text so it is safe inside a markdown table cell.
def md_cell(text, limit):
    return snippet(text, limit).replace("|", "\\|")


def base_keys(bk):
    # flat label options: all base classes (.00) across the vocabulary
    return sorted(k for k in bk.items if k.endswith(".00"))


def classify_rows(rows, clf, bk, topk):
    # one flat rank-then-verify over all base classes per row: one choice question ranks the
    # options, the top-k candidates are verified with noul questions sent in one request
    keys = base_keys(bk)
    results = []
    for i, row in enumerate(rows, 1):
        text = row_text(row)
        res = clf.classify_level_verified(text, level_keys=keys, k=topk, scope=SCOPE)
        # ranking for the metrics: verified classes first (by noul p), then the choice ranking
        predicted = {l["key"] for l in res["labels"]}
        ranked = [l["key"] for l in res["labels"]] + [
            s["key"] for s in res["all_scores"] if s["key"] not in predicted]
        results.append({
            **row,
            "gold": base_gold(bk, row["bk_column"]),
            "gold_ordered": base_gold_ordered(bk, row["bk_column"]),
            "predicted_l2": predicted,
            # top-10 so the ranking metrics at k=10 are meaningful (verified candidates
            # first, then the remaining choice ranking)
            "ranked_l2": ranked[:10],
            "verify_l2": res["verify"],
        })
        if i % 10 == 0 or i == len(rows):
            print(f"  classified {i}/{len(rows)}")
    return results


def compute_all_metrics(results, classes):
    # canonical metrics from bk_metrics: set metrics (multi-hot over gold vs predicted
    # label sets) plus ranking metrics from the per-row ranked candidates; empty
    # results would crash sklearn, so they yield an empty dict
    if not results:
        return {}
    gold_lists = [sorted(r["gold"]) for r in results]
    pred_lists = [sorted(r["predicted_l2"]) for r in results]
    y_true, y_pred = build_multihot(gold_lists, pred_lists, classes)
    metrics = set_metrics(y_true, y_pred)
    metrics.update(ranking_metrics([r["gold_ordered"] for r in results],
                                   [r["ranked_l2"] for r in results]))
    return metrics


# All reported metrics in display order: ranking metrics first, then set metrics.
METRIC_TABLE = [
    ("P@1 (primary)", "p_at_1_primary"),
    ("P@2 (primary)", "p_at_2_primary"),
    ("primary hit@5", "primary_hit_at_5"),
    ("primary hit@10", "primary_hit_at_10"),
    ("precision@5", "precision_at_5"),
    ("precision@10", "precision_at_10"),
    ("recall@5", "recall_at_5"),
    ("recall@10", "recall_at_10"),
    ("MRR", "mrr"),
    ("micro-F1", "f1_micro"),
    ("macro-F1", "f1_macro"),
    ("macro-F1 (present)", "f1_macro_present"),
    ("micro precision", "precision_micro"),
    ("macro precision", "precision_macro"),
    ("micro recall", "recall_micro"),
    ("macro recall", "recall_macro"),
    ("jaccard (samples)", "jaccard_samples"),
    ("jaccard (macro)", "jaccard_macro"),
    ("hamming loss", "hamming_loss"),
    ("exact match", "exact_match"),
]


def report(name, results, classes, metrics):
    # print the shared ranking metrics, set-based F1 and the per-class table for one eval file
    n = len(results)
    print(f"\n{name} on {n} rows")
    if n == 0:
        return
    rank = ranking_metrics([r["gold_ordered"] for r in results], [r["ranked_l2"] for r in results])
    print(f"P@1 (primary in top prediction): {rank.get('p_at_1_primary', 0.0):.3f}")
    print(f"P@2 (primary in top-2):          {rank.get('p_at_2_primary', 0.0):.3f}")
    print(f"recall@5 (gold in top-5):        {rank.get('recall_at_5', 0.0):.3f}")
    print(f"MRR (first gold hit):            {rank.get('mrr', 0.0):.3f}")
    print(f"set-based: micro-F1={metrics.get('f1_micro', 0.0):.3f}  macro-F1={metrics.get('f1_macro', 0.0):.3f}  hamming={metrics.get('hamming_loss', 0.0):.3f}")
    print("\nPer-class (support / precision / recall / F1):")
    for c, support, p, r, f1 in per_class_report(results, classes):
        print(f"  {c:>7}  support={support:>3}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")


def render_markdown(results, classes, eval_file, args, display, metrics):
    # flat rank-then-verify report: metrics, per-class table, per-row predictions (no L1 step)
    threshold = args.threshold if args.threshold is not None else 0.5
    lines = ["# Kev rank-then-verify evaluation (flat over all base classes)", ""]
    lines.append(f"- Eval file: `{eval_file}`")
    lines.append(f"- Method: one choice question ranks all base classes, the top-{args.topk} are verified "
                 f"with noul questions (threshold {threshold})")
    lines.append(f"- Rows: {len(results)} | Kev server: `{args.kev_url}`")
    lines += ["", "## Metrics", ""]
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for label, key in METRIC_TABLE:
        lines.append(f"| {label} | {metrics.get(key, 0.0):.3f} |")
    lines += ["", "## Per-class (support / precision / recall / F1)", ""]
    lines.append("| key | label | support | precision | recall | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for c, support, p, r, f1 in per_class_report(results, classes):
        lines.append(f"| `{c}` | {md_cell(display.get(c, c), 60)} | {support} | {p:.3f} | {r:.3f} | {f1:.3f} |")
    lines += ["", "## Per-row predictions", ""]
    lines.append("| id | title | truth | predicted | top suggestion | hit |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        truth = ", ".join(r["gold_ordered"]) or "(none)"
        pred = ", ".join(sorted(r["predicted_l2"])) or "-"
        top = r["ranked_l2"][0] if r["ranked_l2"] else "-"
        hit = "yes" if r["ranked_l2"] and r["gold_ordered"] and r["ranked_l2"][0] == r["gold_ordered"][0] else "no"
        lines.append(f"| `{r['id']}` | {md_cell(r['titles'], 100)} | {md_cell(truth, 100)} | {pred} | {top} | {hit} |")
    lines.append("")
    return "\n".join(lines)


def write_predictions(results, path):
    # write per-row multi-label predictions with gold classes and noul probabilities
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "titles", "gold", "predicted", "top", "noul_p"])
        for r in results:
            writer.writerow([
                r["id"],
                r["titles"],
                ";".join(sorted(r["gold"])),
                ";".join(sorted(r["predicted_l2"])),
                r["ranked_l2"][0] if r["ranked_l2"] else "",
                ";".join(f"{k}={p:.3f}" for k, p in sorted(r["verify_l2"].items(), key=lambda kv: kv[1], reverse=True)),
            ])


def write_results_json(path, eval_file, results, classes, args, metrics):
    # write run config, all set and ranking metrics, and the per-class report as JSON
    per_class = [
        {"key": c, "support": s, "precision": p, "recall": r, "f1": f1}
        for c, s, p, r, f1 in per_class_report(results, classes)
    ]
    payload = {
        "model": "kev-rank-verify (flat, choice ranking + noul verification)",
        "eval_file": str(eval_file),
        "n_rows": len(results),
        "topk": args.topk,
        "threshold": args.threshold,
        "kev_url": args.kev_url,
        "metrics": metrics,
        "per_class": per_class,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def evaluate_file(eval_file, args, clf, bk, display):
    # run the full rank-then-verify evaluation for one labelled CSV and write its outputs
    rows = load_eval_rows(path=eval_file, limit=args.limit, sample=args.sample or None, seed=args.seed)
    print(f"Loaded {len(rows)} rows from {eval_file}")
    results = classify_rows(rows, clf, bk, topk=args.topk)
    stem = Path(eval_file).stem
    predictions_path = OUT_DIR / f"{stem}_rank_verify_predictions.csv"
    write_predictions(results, predictions_path)
    print(f"Predictions written to {predictions_path}")
    classes = sorted(set().union(*(r["gold"] | r["predicted_l2"] for r in results))) if results else []
    metrics = compute_all_metrics(results, classes)
    report("Rank-then-verify evaluation (flat over all base classes, choice ranking + noul verification)", results, classes, metrics)
    report_path = Path(args.out) if args.out else OUT_DIR / f"{stem}_rank_verify_report.md"
    report_path.write_text(render_markdown(results, classes, eval_file, args, display, metrics), encoding="utf-8")
    print(f"Report written to {report_path}")
    results_path = Path(args.out_json) if args.out_json else OUT_DIR / f"{stem}_rank_verify_results.json"
    write_results_json(results_path, eval_file, results, classes, args, metrics)
    print(f"Results JSON written to {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Kev decision model with rank-then-verify (flat over all base classes: choice ranking + noul verification of the top-k options) on one or more labelled eval CSVs")
    parser.add_argument("--sample", type=int, default=0, help="random sample size (0 = all rows)")
    parser.add_argument("--limit", type=int, default=None, help="take only the first N rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-file", nargs="+", default=[str(EVAL_FILE)],
                        help="CSV(s) with labelled eval rows, evaluated one after another (default: data-pipeline/data/tplus/registry_eval.csv)")
    parser.add_argument("--topk", type=int, default=10, help="number of top-ranked options verified with noul questions")
    parser.add_argument("--threshold", type=float, default=None, help="noul verification threshold (default: classifier default)")
    parser.add_argument("--kev-url", default=os.environ.get("KEV_URL", "http://127.0.0.1:8008"),
                        help="base URL of the Kev server (env: KEV_URL)")
    parser.add_argument("--out", default=None,
                        help="Markdown report path (single eval file only; default: <eval-file-stem>_rank_verify_report.md next to this script)")
    parser.add_argument("--out-json", default=None,
                        help="Results JSON path (single eval file only; default: <eval-file-stem>_rank_verify_results.json next to this script)")
    args = parser.parse_args()

    if len(args.eval_file) > 1 and (args.out or args.out_json):
        print("Note: --out/--out-json apply to a single eval file only; using <eval-file-stem>-based default paths")
        args.out = None
        args.out_json = None

    bk = Basisklassifikation()
    clf = KEVClassifier(base_url=args.kev_url, threshold=args.threshold)
    display = {key: f"{key} {bk.get_label(key) or ''}".strip() for key in bk.items}
    for eval_file in args.eval_file:
        evaluate_file(eval_file, args, clf, bk, display)


if __name__ == "__main__":
    main()
