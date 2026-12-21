#!/usr/bin/env python3
"""Regenerate Kev prediction, report, and JSON outputs from a tuned raw cache."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from eval_decision_model import (
    compute_all_metrics,
    per_class_report,
    render_markdown,
    write_predictions,
)
from kev_tuning import (
    load_aligned_data,
    load_bk,
    read_json,
    reconstruct_prediction,
    write_json,
)

LEGACY_THRESHOLD = 0.5
RANKING_LIMIT = 10


def make_result_rows(data, topk, threshold, always_best):
    """Reconstruct evaluator-compatible rows for one operating point."""
    rows = []
    for source, record, gold in zip(data["rows"], data["records"], data["gold_lists"]):
        reconstructed = reconstruct_prediction(
            record, topk, threshold, data["cache_topk"], always_best
        )
        choice_keys = [entry["key"] for entry in record["choice"][:topk]]
        verify = {entry["key"]: entry["score"] for entry in record["verify"]}
        rows.append({
            **source,
            "titles": source.get("titles", ""),
            "gold": set(gold),
            "gold_ordered": gold,
            "predicted_l2": set(reconstructed["predicted"]),
            "ranked_l2": reconstructed["ranked"][:RANKING_LIMIT],
            "verify_l2": {key: verify[key] for key in choice_keys},
            "fallback": reconstructed["fallback"],
        })
    return rows


def observed_classes(rows):
    """Return the legacy evaluator's observed gold/predicted class inventory."""
    return sorted(set().union(*(row["gold"] | row["predicted_l2"] for row in rows))) if rows else []


def per_class_payload(rows, classes):
    """Convert per-class tuples to the existing result JSON representation."""
    return [
        {"key": key, "support": support, "precision": precision, "recall": recall, "f1": f1}
        for key, support, precision, recall, f1 in per_class_report(rows, classes)
    ]


def build_outputs(tuning_path, cache_path, manifest_path, csv_path, bk):
    """Build legacy and tuned result payloads plus tuned evaluator rows."""
    tuning = read_json(tuning_path)
    manifest = read_json(manifest_path)
    for key in ("model", "model_label", "variant", "text_columns"):
        if tuning.get(key) != manifest.get(key):
            raise ValueError(f"tuning/cache metadata mismatch for {key}")
    data = load_aligned_data(csv_path, cache_path, manifest_path, bk)
    best = tuning["best"]
    always_best = bool(tuning.get("always_best", manifest.get("always_best", True)))

    tuned_rows = make_result_rows(data, best["topk"], best["threshold"], always_best)
    tuned_metrics = compute_all_metrics(tuned_rows, data["classes"])
    legacy_always_best = bool(manifest.get("always_best", True))
    legacy_rows = make_result_rows(data, data["cache_topk"], LEGACY_THRESHOLD, legacy_always_best)
    legacy_classes = observed_classes(legacy_rows)
    legacy_metrics = compute_all_metrics(legacy_rows, legacy_classes)
    fallback_count = sum(row["fallback"] for row in tuned_rows)
    empty_count = sum(not row["predicted_l2"] for row in tuned_rows)

    payload = {
        "model": "kev-rank-verify (flat, choice ranking + noul verification)",
        "model_name": manifest["model"],
        "model_label": manifest["model_label"],
        "variant": manifest["variant"],
        "text_columns": manifest["text_columns"],
        "eval_file": str(csv_path),
        "n_rows": len(data["rows"]),
        "topk": data["cache_topk"],
        "threshold": None,
        "legacy_default_threshold": LEGACY_THRESHOLD,
        "kev_url": manifest.get("kev_url", ""),
        "metrics": legacy_metrics,
        "per_class": per_class_payload(legacy_rows, legacy_classes),
        "cache_file": str(cache_path),
        "manifest_file": str(manifest_path),
        "tuning_file": str(tuning_path),
        "tuned": {
            "topk": best["topk"],
            "threshold": best["threshold"],
            "always_best": always_best,
            "validation_csv": tuning.get("csv_file"),
            "selection_metric": tuning.get("selection_metric"),
            "fallback_predictions": fallback_count,
            "empty_predictions": empty_count,
            "metrics": tuned_metrics,
            "per_class": per_class_payload(tuned_rows, data["classes"]),
        },
    }
    return payload, tuned_rows, data, tuning, manifest


def render_tuned_report(rows, data, tuning, manifest, csv_path, bk):
    """Render the existing Markdown report with model and tuning metadata added."""
    display = {key: f"{key} {bk.get_label(key) or ''}".strip() for key in bk.items}
    args = SimpleNamespace(
        topk=tuning["best"]["topk"],
        threshold=tuning["best"]["threshold"],
        kev_url=manifest.get("kev_url", ""),
    )
    metrics = compute_all_metrics(rows, data["classes"])
    report = render_markdown(rows, data["classes"], csv_path, args, display, metrics)
    lines = report.splitlines()
    metadata = [
        f"- Model: `{manifest['model']}` (`{manifest['model_label']}`)",
        f"- Input variant: `{manifest['variant']}` (`{', '.join(manifest['text_columns'])}`)",
        f"- Tuned on: `{tuning.get('csv_file', '')}`",
    ]
    return "\n".join(lines[:2] + metadata + lines[2:]) + "\n"


def parse_args():
    """Parse cache, tuning, evaluation CSV, and output-prefix arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuning_file", type=Path, help="JSON written by tune_decision_model.py")
    parser.add_argument("cache_file", type=Path, help="raw evaluation prediction JSONL")
    parser.add_argument("manifest_file", type=Path, help="raw evaluation cache manifest JSON")
    parser.add_argument("csv_file", type=Path, help="labelled evaluation CSV")
    parser.add_argument("output_prefix", type=Path,
                        help="output prefix; writes _predictions.csv, _report.md, and _results.json")
    parser.add_argument("--vocab", type=Path, default=None, help="BK vocabulary JSON (default: cache vocabulary)")
    return parser.parse_args()


def main():
    """Regenerate all three Kev output artifacts for one model/input variant."""
    args = parse_args()
    try:
        bk = load_bk(args.vocab) if args.vocab else load_bk()
        payload, rows, data, tuning, manifest = build_outputs(
            args.tuning_file, args.cache_file, args.manifest_file, args.csv_file, bk
        )
        prefix = args.output_prefix
        prefix.parent.mkdir(parents=True, exist_ok=True)
        predictions_path = Path(f"{prefix}_predictions.csv")
        report_path = Path(f"{prefix}_report.md")
        results_path = Path(f"{prefix}_results.json")
        write_predictions(rows, predictions_path)
        report_path.write_text(
            render_tuned_report(rows, data, tuning, manifest, args.csv_file, bk), encoding="utf-8"
        )
        write_json(results_path, payload)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    tuned = payload["tuned"]
    metrics = tuned["metrics"]
    print(f"Wrote {predictions_path}")
    print(f"Wrote {report_path}")
    print(f"Wrote {results_path}")
    print(f"Tuned topk={tuned['topk']}, threshold={tuned['threshold']:g}; "
          f"macro-F1={metrics['f1_macro']:.6f}, micro-F1={metrics['f1_micro']:.6f}, "
          f"fallback={tuned['fallback_predictions']}, empty={tuned['empty_predictions']}")


if __name__ == "__main__":
    main()
