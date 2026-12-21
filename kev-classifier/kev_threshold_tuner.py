#!/usr/bin/env python3
"""Tune Kev noul thresholds from full-precision validation predictions.

A reachable Kev server is assumed when a cache must be created; this module never
builds or starts Docker containers. Cached scores can be reused for offline tuning.
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))

from bk_metrics import build_multihot, ranking_metrics, set_metrics
from bk_parser import Basisklassifikation
from eval_decision_model import base_gold_ordered
from kev_classifier import KEVClassifier, MODEL as DEFAULT_KEV_MODEL

DEFAULT_VAL_CSV = REPO_DIR / "data-pipeline" / "data" / "splits" / "default" / "val.csv"
DEFAULT_VOCAB = REPO_DIR / "data-pipeline" / "bk_mapping" / "bk_vocab.json"
DEFAULT_TEXT_COLUMNS = ("titles", "descriptions", "subjects")
DEFAULT_THRESHOLDS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.5)
CACHE_FORMAT_VERSION = 1


def read_json(path):
    """Read one UTF-8 JSON document."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, payload):
    """Write one UTF-8 JSON document, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def normalize_columns(value):
    """Return a non-empty tuple of stripped CSV column names."""
    items = value.split(",") if isinstance(value, str) else value
    columns = tuple(item.strip() for item in items if item.strip())
    if not columns:
        raise ValueError("at least one text column is required")
    return columns


def normalize_thresholds(value):
    """Return sorted unique finite non-negative thresholds."""
    items = value.split(",") if isinstance(value, str) else value
    try:
        thresholds = sorted({float(item) for item in items})
    except (TypeError, ValueError) as exc:
        raise ValueError("thresholds must be numbers") from exc
    if not thresholds or any(not math.isfinite(item) or item < 0 for item in thresholds):
        raise ValueError("thresholds must be finite and non-negative")
    return thresholds


class KEVThresholdTuner:
    """Cache live Kev validation scores and tune the noul threshold offline."""

    def __init__(self, model=DEFAULT_KEV_MODEL, model_label=None,
                 kev_url="http://127.0.0.1:8008", topk=10, always_best=True,
                 vocab_path=None, classifier=None, bk=None, progress_every=100):
        """Initialize the tuner without contacting the Kev server."""
        if not model:
            raise ValueError("model is required")
        if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
            raise ValueError("topk must be a positive integer")
        if progress_every < 1:
            raise ValueError("progress_every must be positive")
        self.model = model
        self.model_label = model_label or model
        self.kev_url = kev_url.rstrip("/")
        self.topk = topk
        self.always_best = bool(always_best)
        self.progress_every = progress_every
        self.vocab_path = Path(vocab_path) if vocab_path else DEFAULT_VOCAB
        self.bk = bk if bk is not None else Basisklassifikation(self.vocab_path)
        self.classes = sorted(key for key in self.bk.items if key.endswith(".00"))
        if not self.classes or topk > len(self.classes):
            raise ValueError("topk exceeds the available base-class inventory")
        if classifier is None:
            classifier = KEVClassifier(
                base_url=self.kev_url, model=model, threshold=0.0, always_best=False
            )
            classifier.bk = self.bk
        self.classifier = classifier

    @staticmethod
    def build_text(row, text_columns):
        """Build input text using the evaluator's newline-joined convention."""
        columns = list(text_columns)
        text = row.get(columns[0]) or ""
        for column in columns[1:]:
            value = row.get(column) or ""
            if value:
                text += "\n" + value
        return text

    def _read_rows(self, csv_path, text_columns=None):
        """Read CSV rows and validate required columns without collapsing IDs."""
        required = {"id", "bk_column"}
        if text_columns:
            required.update(text_columns)
        with open(csv_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"CSV is missing columns: {sorted(missing)}")
            rows = list(reader)
        if not rows:
            raise ValueError("CSV contains no documents")
        return rows

    @staticmethod
    def manifest_path_for(cache_path, manifest_path=None):
        """Return the explicit or conventional manifest path for a cache."""
        return Path(manifest_path) if manifest_path else Path(cache_path).with_suffix(".manifest.json")

    def _score_entries(self, entries, label, require_descending=False):
        """Validate scored entries and return their class keys in stored order."""
        if not isinstance(entries, list):
            raise ValueError(f"{label} must be a list")
        keys = []
        previous = None
        for entry in entries:
            if not isinstance(entry, dict) or "key" not in entry or "score" not in entry:
                raise ValueError(f"invalid {label} entry")
            key = entry["key"]
            score = entry["score"]
            if key not in self.classes or key in keys:
                raise ValueError(f"unknown or duplicate class {key} in {label}")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError(f"invalid score for {key} in {label}")
            if require_descending and previous is not None and score > previous:
                raise ValueError(f"{label} entries are not sorted by descending score")
            keys.append(key)
            previous = score
        return keys

    def _validate_record(self, record):
        """Validate one cached row against the class inventory and cache top-k."""
        if not isinstance(record, dict) or isinstance(record.get("row"), bool) \
                or not isinstance(record.get("row"), int) or record["row"] < 0:
            raise ValueError("cache row must be a non-negative integer")
        if "id" not in record:
            raise ValueError("cache record is missing id")
        choice_keys = self._score_entries(record.get("choice"), "choice", True)
        if not choice_keys:
            raise ValueError("choice ranking must not be empty")
        verify_keys = self._score_entries(record.get("verify"), "verify")
        if set(verify_keys) != set(choice_keys[:self.topk]) or len(verify_keys) != len(choice_keys[:self.topk]):
            raise ValueError(f"verification candidates do not match choice top-{self.topk}")

    def cache_validation(self, csv_path, cache_path, text_columns=DEFAULT_TEXT_COLUMNS,
                         manifest_path=None, force=False):
        """Generate a full-precision validation cache through the running server."""
        csv_path = Path(csv_path)
        cache_path = Path(cache_path)
        manifest_path = self.manifest_path_for(cache_path, manifest_path)
        if not force and (cache_path.exists() or manifest_path.exists()):
            raise FileExistsError("cache already exists; use force=True to replace it")
        columns = normalize_columns(text_columns)
        rows = self._read_rows(csv_path, columns)
        manifest = {
            "format_version": CACHE_FORMAT_VERSION,
            "model": self.model,
            "model_label": self.model_label,
            "kev_url": self.kev_url,
            "topk": self.topk,
            "always_best": self.always_best,
            "text_columns": list(columns),
            "source_csv": str(csv_path),
            "rows": len(rows),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        cache_tmp = cache_path.with_name(cache_path.name + ".tmp")
        manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
        try:
            with open(cache_tmp, "w", encoding="utf-8", newline="") as out:
                for index, row in enumerate(rows):
                    result = self.classifier.classify_level_verified(
                        self.build_text(row, columns), level_keys=self.classes,
                        k=self.topk, scope="base classes",
                    )
                    choice = [
                        {"key": entry["key"], "score": entry["score"]}
                        for entry in result["all_scores"]
                    ]
                    verified = result.get("verify") or {}
                    verify = [
                        {"key": entry["key"], "score": verified[entry["key"]]}
                        for entry in choice[:self.topk] if entry["key"] in verified
                    ]
                    record = {"row": index, "id": str(row["id"]), "choice": choice, "verify": verify}
                    self._validate_record(record)
                    out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    if (index + 1) % self.progress_every == 0 or index + 1 == len(rows):
                        out.flush()
                        print(f"cached {index + 1}/{len(rows)}")
            write_json(manifest_tmp, manifest)
            cache_tmp.replace(cache_path)
            manifest_tmp.replace(manifest_path)
        finally:
            for temporary in (cache_tmp, manifest_tmp):
                if temporary.exists():
                    temporary.unlink()
        return manifest

    def _gold_for_row(self, row):
        """Map one row's BK codes to ordered base-class gold labels."""
        codes = [part.strip() for part in (row.get("bk_column") or "").split("|") if part.strip()]
        unknown = [code for code in codes if code not in self.bk.items]
        if unknown:
            raise ValueError(f"unknown gold code(s) {unknown} for row {row['id']}")
        gold = base_gold_ordered(self.bk, row.get("bk_column") or "")
        if codes and not gold:
            raise ValueError(f"no base-class mapping for row {row['id']}")
        return gold

    def _load_aligned(self, csv_path, cache_path, manifest_path):
        """Load and validate cache rows aligned to CSV row indices and IDs."""
        rows = self._read_rows(csv_path)
        manifest = read_json(manifest_path)
        if manifest.get("format_version") != CACHE_FORMAT_VERSION:
            raise ValueError("unsupported or missing cache format_version")
        for key, expected in (("model", self.model), ("model_label", self.model_label),
                              ("topk", self.topk), ("always_best", self.always_best)):
            if manifest.get(key) != expected:
                raise ValueError(f"cache manifest mismatch for {key}")
        if manifest.get("rows") != len(rows):
            raise ValueError("manifest row count does not match the CSV")
        records = []
        with open(cache_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
        if len(records) != len(rows):
            raise ValueError("cache and CSV row counts differ")
        by_row = {}
        for record in records:
            self._validate_record(record)
            index = record["row"]
            if index >= len(rows) or index in by_row:
                raise ValueError(f"invalid or duplicate cache row {index}")
            by_row[index] = record
        aligned = []
        gold_lists = []
        for index, row in enumerate(rows):
            if index not in by_row or str(by_row[index]["id"]) != str(row["id"]):
                raise ValueError(f"cache/CSV alignment mismatch at row {index}")
            aligned.append(by_row[index])
            gold_lists.append(self._gold_for_row(row))
        return rows, aligned, gold_lists, manifest

    def _predict(self, record, threshold):
        """Reconstruct one row's labels and ranking at a noul threshold."""
        choice = record["choice"]
        verified = {entry["key"]: entry["score"] for entry in record["verify"]}
        selected = [
            (entry["key"], verified[entry["key"]])
            for entry in choice[:self.topk] if verified[entry["key"]] >= threshold
        ]
        selected.sort(key=lambda item: item[1], reverse=True)
        predicted = [key for key, _ in selected]
        fallback = False
        if not predicted and self.always_best:
            predicted = [choice[0]["key"]]
            fallback = True
        predicted_set = set(predicted)
        ranked = predicted + [entry["key"] for entry in choice if entry["key"] not in predicted_set]
        return {"predicted": predicted, "ranked": ranked, "fallback": fallback}

    def tune_from_cache(self, csv_path, cache_path, manifest_path=None,
                        thresholds=DEFAULT_THRESHOLDS, output_path=None):
        """Tune thresholds from an existing cache without contacting Kev."""
        csv_path = Path(csv_path)
        cache_path = Path(cache_path)
        manifest_path = self.manifest_path_for(cache_path, manifest_path)
        thresholds = normalize_thresholds(thresholds)
        rows, records, gold_lists, manifest = self._load_aligned(csv_path, cache_path, manifest_path)
        y_true, _ = build_multihot(gold_lists, [[] for _ in gold_lists], self.classes)
        trials = []
        for threshold in thresholds:
            reconstructed = [self._predict(record, threshold) for record in records]
            pred_lists = [result["predicted"] for result in reconstructed]
            _, y_pred = build_multihot(gold_lists, pred_lists, self.classes)
            trials.append({
                "threshold": threshold,
                "fallback_predictions": sum(result["fallback"] for result in reconstructed),
                "empty_predictions": sum(not pred for pred in pred_lists),
                "metrics": set_metrics(y_true, y_pred),
            })
        best = dict(min(trials, key=lambda trial: (
            -trial["metrics"]["f1_macro"], -trial["metrics"]["f1_micro"], trial["threshold"]
        )))
        best["ranking"] = ranking_metrics(gold_lists, [
            self._predict(record, best["threshold"])["ranked"][:10] for record in records
        ])
        results = {
            "format_version": CACHE_FORMAT_VERSION,
            "model": self.model,
            "model_label": self.model_label,
            "kev_url": self.kev_url,
            "topk": self.topk,
            "always_best": self.always_best,
            "text_columns": manifest.get("text_columns"),
            "cache_file": str(cache_path),
            "manifest_file": str(manifest_path),
            "csv_file": str(csv_path),
            "documents": len(rows),
            "no_gold": sum(not gold for gold in gold_lists),
            "selection_metric": "f1_macro",
            "tie_breakers": ["f1_micro", "lower threshold"],
            "thresholds": thresholds,
            "trials": trials,
            "best": best,
        }
        if output_path:
            write_json(output_path, results)
        return results

    def tune(self, csv_path, cache_path, text_columns=DEFAULT_TEXT_COLUMNS,
             thresholds=DEFAULT_THRESHOLDS, output_path=None, manifest_path=None, force=False):
        """Reuse a complete cache or create it live, then tune thresholds."""
        cache_path = Path(cache_path)
        manifest_path = self.manifest_path_for(cache_path, manifest_path)
        cache_exists = cache_path.exists()
        manifest_exists = manifest_path.exists()
        if cache_exists != manifest_exists and not force:
            raise ValueError("both cache and manifest are required; use force=True to regenerate")
        if force or not cache_exists:
            self.cache_validation(csv_path, cache_path, text_columns, manifest_path, force=force)
        return self.tune_from_cache(csv_path, cache_path, manifest_path, thresholds, output_path)


def parse_args():
    """Parse command-line arguments for live caching and offline tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("val_file", type=Path, nargs="?", default=DEFAULT_VAL_CSV)
    parser.add_argument("cache_file", type=Path, help="raw validation JSONL cache")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--model", default=DEFAULT_KEV_MODEL,
                        help="model name sent in requests (default: kev-latest, as in the eval script)")
    parser.add_argument("--model-label", required=True,
                        help="local identity for the loaded checkpoint, e.g. kev9b or kev27b")
    parser.add_argument("--kev-url", default=os.environ.get("KEV_URL", "http://127.0.0.1:8008"))
    parser.add_argument("--text-columns", default=",".join(DEFAULT_TEXT_COLUMNS),
                        help="columns used only when creating a cache")
    parser.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS))
    parser.add_argument("--json", dest="json_out", type=Path, required=True, help="tuning JSON output")
    parser.add_argument("--force", action="store_true", help="regenerate an existing cache")
    parser.add_argument("--no-always-best", action="store_true", help="disable top-choice fallback")
    return parser.parse_args()


def main():
    """Run the threshold tuner and print every validation trial."""
    args = parse_args()
    try:
        tuner = KEVThresholdTuner(
            model=args.model, model_label=args.model_label, kev_url=args.kev_url,
            always_best=not args.no_always_best,
        )
        results = tuner.tune(
            args.val_file, args.cache_file, text_columns=args.text_columns,
            thresholds=args.thresholds, output_path=args.json_out,
            manifest_path=args.manifest, force=args.force,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    print("threshold  f1_macro  f1_micro  fallback  empty")
    for trial in results["trials"]:
        metrics = trial["metrics"]
        print(f"{trial['threshold']:>9g}  {metrics['f1_macro']:>8.4f}  "
              f"{metrics['f1_micro']:>8.4f}  {trial['fallback_predictions']:>8}  "
              f"{trial['empty_predictions']:>5}")
    best = results["best"]
    print(f"\nBest threshold: {best['threshold']:g} (topk={results['topk']})")
    print(f"  f1_macro={best['metrics']['f1_macro']:.6f}  "
          f"f1_micro={best['metrics']['f1_micro']:.6f}  "
          f"f1_macro_present={best['metrics']['f1_macro_present']:.6f}")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
