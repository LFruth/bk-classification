#!/usr/bin/env python3
"""Shared raw-cache, cutoff, and metric helpers for Kev decision-model tuning."""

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
from bk_parser import Basisklassifikation
from eval_decision_model import base_gold_ordered, base_keys

DEFAULT_VAL_CSV = REPO_DIR / "data-pipeline" / "data" / "splits" / "default" / "val.csv"
DEFAULT_VOCAB = REPO_DIR / "data-pipeline" / "bk_mapping" / "bk_vocab.json"
DEFAULT_TOPKS = [1, 2, 3, 5, 10]
DEFAULT_THRESHOLDS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
CACHE_FORMAT_VERSION = 1


def build_text(row, text_columns):
    """Build Kev input text using the existing newline-joined column convention."""
    parts = []
    for index, column in enumerate(text_columns):
        value = row.get(column) or ""
        if index == 0 or value:
            parts.append(value)
    return "\n".join(parts)


def parse_text_columns(value):
    """Parse and validate a comma-separated text-column list."""
    columns = [column.strip() for column in value.split(",") if column.strip()]
    if not columns:
        raise ValueError("at least one text column is required")
    return columns


def variant_for_columns(text_columns):
    """Return the reporting variant for the two supported input layouts."""
    columns = list(text_columns)
    if columns == ["titles"]:
        return "t"
    if columns == ["titles", "descriptions", "subjects"]:
        return "tds"
    return "custom"


def load_bk(vocab_path=DEFAULT_VOCAB):
    """Load the BK vocabulary used for gold mapping and the fixed class inventory."""
    return Basisklassifikation(vocab_path)


def validate_gold_codes(bk, bk_column):
    """Reject unknown, cyclic, or unmappable gold codes before metric computation."""
    for raw_key in (bk_column or "").split("|"):
        key = raw_key.strip()
        if not key:
            continue
        current = key
        seen = set()
        while True:
            if current in seen:
                raise ValueError(f"cyclic gold hierarchy for {key}")
            seen.add(current)
            item = bk.items.get(current)
            if item is None:
                raise ValueError(f"unknown gold code {key}")
            if current.endswith(".00"):
                break
            broader = item.get("broader") or []
            if not broader:
                raise ValueError(f"gold code {key} has no base-class mapping")
            current = broader[0]


def read_csv_rows(csv_path):
    """Read labelled rows while preserving their original order and repeated IDs."""
    with open(csv_path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "id" not in reader.fieldnames or "bk_column" not in reader.fieldnames:
            raise ValueError("CSV must contain id and bk_column columns")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no documents")
    return rows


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


def read_cache(cache_path):
    """Read raw JSONL records without collapsing repeated document IDs."""
    records = []
    with open(cache_path, encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"cache line {line_number} is not an object")
            records.append(record)
    if not records:
        raise ValueError("cache contains no records")
    return records


def _validate_score_entries(entries, classes, label, require_descending=True):
    """Validate scored cache entries and return their keys in stored order."""
    if not isinstance(entries, list):
        raise ValueError(f"{label} must be a list")
    keys = []
    previous_score = None
    for entry in entries:
        if not isinstance(entry, dict) or "key" not in entry or "score" not in entry:
            raise ValueError(f"invalid {label} entry")
        key = entry["key"]
        score = entry["score"]
        if key not in classes:
            raise ValueError(f"unknown class key {key} in {label}")
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError(f"invalid score for {key} in {label}")
        if require_descending and previous_score is not None and score > previous_score:
            raise ValueError(f"{label} entries are not sorted by descending score")
        if key in keys:
            raise ValueError(f"duplicate class key {key} in {label}")
        keys.append(key)
        previous_score = score
    return keys


def validate_record(record, classes, cache_topk):
    """Validate one raw record against the class inventory and cache top-k."""
    if not isinstance(record.get("row"), int) or record["row"] < 0:
        raise ValueError("cache record row must be a non-negative integer")
    if "id" not in record:
        raise ValueError("cache record is missing id")
    choice_keys = _validate_score_entries(record.get("choice"), classes, "choice")
    verify_keys = _validate_score_entries(record.get("verify"), classes, "verify", require_descending=False)
    expected = choice_keys[:cache_topk]
    if set(verify_keys) != set(expected):
        raise ValueError(f"verification candidates do not match choice top-{cache_topk} for row {record['row']}")
    return choice_keys


def load_aligned_data(csv_path, cache_path, manifest_path, bk):
    """Align CSV rows and raw records by row index and ID, then map gold labels."""
    rows = read_csv_rows(csv_path)
    records = read_cache(cache_path)
    manifest = read_json(manifest_path)
    if manifest.get("format_version") != CACHE_FORMAT_VERSION:
        raise ValueError("unsupported or missing cache format_version")
    cache_topk = manifest.get("cache_topk")
    if not isinstance(cache_topk, int) or cache_topk < 1:
        raise ValueError("manifest cache_topk must be a positive integer")
    if manifest.get("rows") != len(rows):
        raise ValueError("manifest row count does not match the CSV")
    if len(records) != len(rows):
        raise ValueError("cache and CSV row counts differ")

    classes = base_keys(bk)
    class_set = set(classes)
    records_by_row = {}
    for record in records:
        row_index = record.get("row")
        if not isinstance(row_index, int) or row_index < 0 or row_index >= len(rows):
            raise ValueError("cache contains an invalid row index")
        if row_index in records_by_row:
            raise ValueError(f"cache contains duplicate row {row_index}")
        records_by_row[row_index] = record
    if set(records_by_row) != set(range(len(rows))):
        raise ValueError("cache does not contain every CSV row")

    gold_lists = []
    aligned_records = []
    for index, row in enumerate(rows):
        record = records_by_row[index]
        if str(record.get("id")) != str(row["id"]):
            raise ValueError(f"cache/CSV alignment mismatch at row {index}")
        validate_record(record, class_set, cache_topk)
        try:
            validate_gold_codes(bk, row.get("bk_column") or "")
        except ValueError as exc:
            raise ValueError(f"invalid gold at row {index}: {exc}") from exc
        gold = base_gold_ordered(bk, row.get("bk_column") or "")
        unknown = sorted(set(gold) - class_set)
        if unknown:
            raise ValueError(f"unknown gold class(es) {unknown} at row {index}")
        gold_lists.append(gold)
        aligned_records.append(record)

    return {
        "rows": rows,
        "records": aligned_records,
        "manifest": manifest,
        "classes": classes,
        "gold_lists": gold_lists,
        "cache_topk": cache_topk,
    }


def reconstruct_prediction(record, topk, threshold, cache_topk, always_best=True):
    """Reconstruct Kev labels and ranking from raw choice and verification scores."""
    if topk < 1 or topk > cache_topk:
        raise ValueError(f"topk {topk} exceeds cache topk {cache_topk} or is not positive")
    choice = record["choice"]
    candidate_keys = [entry["key"] for entry in choice[:topk]]
    verify = {entry["key"]: entry["score"] for entry in record["verify"]}
    missing = [key for key in candidate_keys if key not in verify]
    if missing:
        raise ValueError(f"missing verification scores for {missing}")

    verified = [(key, verify[key]) for key in candidate_keys if verify[key] >= threshold]
    verified.sort(key=lambda item: item[1], reverse=True)
    predicted = [key for key, _ in verified]
    fallback = False
    if not predicted and always_best and choice:
        predicted = [choice[0]["key"]]
        fallback = True

    predicted_set = set(predicted)
    ranked = predicted + [entry["key"] for entry in choice if entry["key"] not in predicted_set]
    return {
        "predicted": predicted,
        "ranked": ranked,
        "fallback": fallback,
    }


def select_best(trials):
    """Select by macro-F1, micro-F1, then lower top-k and threshold."""
    return min(
        trials,
        key=lambda trial: (
            -trial["metrics"]["f1_macro"],
            -trial["metrics"]["f1_micro"],
            trial["topk"],
            trial["threshold"],
        ),
    )


def evaluate_grid(data, topks=DEFAULT_TOPKS, thresholds=DEFAULT_THRESHOLDS, always_best=True):
    """Evaluate all cached top-k/threshold combinations with shared set metrics."""
    if not topks or not thresholds:
        raise ValueError("topk and threshold grids must not be empty")
    if any(topk < 1 or topk > data["cache_topk"] for topk in topks):
        raise ValueError("requested topk exceeds the cached candidate count")
    classes = data["classes"]
    gold_lists = data["gold_lists"]
    y_true, _ = build_multihot(gold_lists, [[] for _ in gold_lists], classes)
    trials = []

    for topk, threshold in itertools.product(topks, thresholds):
        reconstructed = [
            reconstruct_prediction(record, topk, threshold, data["cache_topk"], always_best)
            for record in data["records"]
        ]
        pred_lists = [result["predicted"] for result in reconstructed]
        _, y_pred = build_multihot(gold_lists, pred_lists, classes)
        trials.append({
            "topk": topk,
            "threshold": threshold,
            "fallback_predictions": sum(result["fallback"] for result in reconstructed),
            "empty_predictions": sum(not pred for pred in pred_lists),
            "metrics": set_metrics(y_true, y_pred),
        })
    return trials


def ranking_for_trial(data, trial, always_best=True):
    """Compute shared ranking metrics for one reconstructed operating point."""
    reconstructed = [
        reconstruct_prediction(record, trial["topk"], trial["threshold"], data["cache_topk"], always_best)
        for record in data["records"]
    ]
    ranked_lists = [result["ranked"][:10] for result in reconstructed]
    return ranking_metrics(data["gold_lists"], ranked_lists)
