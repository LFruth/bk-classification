#!/usr/bin/env python3
"""Cache full-precision Kev choice and verification scores for offline tuning."""

import argparse
import json
import os
from pathlib import Path

from eval_decision_model import SCOPE, base_keys
from kev_classifier import KEVClassifier
from kev_tuning import (
    CACHE_FORMAT_VERSION,
    build_text,
    load_bk,
    parse_text_columns,
    read_cache,
    read_csv_rows,
    read_json,
    validate_record,
    variant_for_columns,
    write_json,
)

DEFAULT_TEXT_COLUMNS = "titles,descriptions,subjects"


def manifest_for(rows, csv_path, model, model_label, text_columns, variant, cache_topk):
    """Build the metadata manifest describing one raw cache."""
    return {
        "format_version": CACHE_FORMAT_VERSION,
        "model": model,
        "model_label": model_label,
        "variant": variant,
        "text_columns": list(text_columns),
        "source_csv": str(csv_path),
        "cache_topk": cache_topk,
        "rows": len(rows),
        "scope": SCOPE,
        "always_best": True,
    }


def _check_resume_manifest(expected, actual):
    """Reject resuming a cache whose model, input, or source metadata changed."""
    keys = (
        "format_version", "model", "model_label", "variant", "text_columns",
        "source_csv", "cache_topk", "rows", "scope", "always_best",
    )
    for key in keys:
        if expected.get(key) != actual.get(key):
            raise ValueError(f"resume manifest mismatch for {key}")


def _record_from_result(row_index, row, result, cache_topk, classes):
    """Convert one classifier result into the versioned raw-cache schema."""
    choice = [
        {"key": entry["key"], "score": entry["score"]}
        for entry in result["all_scores"]
    ]
    verify_by_key = result["verify"]
    verify = [
        {"key": entry["key"], "score": verify_by_key[entry["key"]]}
        for entry in choice[:cache_topk]
        if entry["key"] in verify_by_key
    ]
    record = {"row": row_index, "id": str(row["id"]), "choice": choice, "verify": verify}
    validate_record(record, classes, cache_topk)
    return record


def cache_rows(csv_path, output_path, manifest_path, model, model_label, text_columns,
               cache_topk=10, kev_url="http://127.0.0.1:8008", classifier=None, bk=None,
               resume=False, force=False, progress_every=100):
    """Cache one CSV, optionally resuming valid partial output without duplicate rows."""
    if resume and force:
        raise ValueError("resume and force are mutually exclusive")
    if progress_every < 1:
        raise ValueError("progress_every must be positive")
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    if not model or not model_label:
        raise ValueError("model and model_label are required")
    rows = read_csv_rows(csv_path)
    text_columns = list(text_columns)
    if not text_columns:
        raise ValueError("at least one text column is required")
    variant = variant_for_columns(text_columns)
    if bk is None:
        bk = load_bk()
    classes = base_keys(bk)
    class_set = set(classes)
    if not isinstance(cache_topk, int) or isinstance(cache_topk, bool) or not 1 <= cache_topk <= len(classes):
        raise ValueError("cache topk must be between 1 and the number of base classes")
    manifest = manifest_for(
        rows, csv_path, model, model_label, text_columns, variant, cache_topk
    )

    cached = {}
    if resume:
        if not output_path.exists() or not manifest_path.exists():
            raise ValueError("resume requires both an existing cache and manifest")
        _check_resume_manifest(manifest, read_json(manifest_path))
        existing = read_cache(output_path) if output_path.stat().st_size else []
        for record in existing:
            row_index = record.get("row")
            if not isinstance(row_index, int) or row_index < 0 or row_index >= len(rows):
                raise ValueError("resume cache contains an invalid row index")
            if row_index in cached:
                raise ValueError(f"resume cache contains duplicate row {row_index}")
            if str(record.get("id")) != str(rows[row_index]["id"]):
                raise ValueError(f"resume cache ID mismatch at row {row_index}")
            validate_record(record, class_set, cache_topk)
            cached[row_index] = record
    elif (output_path.exists() or manifest_path.exists()) and not force:
        raise FileExistsError("cache output already exists; use --resume or --force")

    if force and manifest_path.exists():
        manifest_path.unlink()
    if classifier is None:
        classifier = KEVClassifier(
            base_url=kev_url, model=model, threshold=0.0, always_best=False
        )
    mode = "a" if resume else "w"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = len(cached)
    with open(output_path, mode, encoding="utf-8", newline="") as out:
        for row_index, row in enumerate(rows):
            if row_index in cached:
                continue
            result = classifier.classify_level_verified(
                build_text(row, text_columns), level_keys=classes, k=cache_topk, scope=SCOPE
            )
            record = _record_from_result(row_index, row, result, cache_topk, class_set)
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            written += 1
            if written % progress_every == 0 or written == len(rows):
                out.flush()
                print(f"cached {written}/{len(rows)}")
    write_json(manifest_path, manifest)
    return manifest


def parse_args():
    """Parse live cache-generation arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="labelled source CSV")
    parser.add_argument("output_file", type=Path, help="raw prediction JSONL output")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="manifest JSON path (default: output suffix .manifest.json)")
    parser.add_argument("--model", required=True, help="exact Kev model name sent to the server")
    parser.add_argument("--model-label", required=True, help="short output label, e.g. kev9b or kev27b")
    parser.add_argument("--text-columns", default=DEFAULT_TEXT_COLUMNS,
                        help="comma-separated input columns (default: titles,descriptions,subjects)")
    parser.add_argument("--topk", type=int, default=10, help="maximum candidates to cache (default: 10)")
    parser.add_argument("--kev-url", default=os.environ.get("KEV_URL", "http://127.0.0.1:8008"))
    parser.add_argument("--progress-every", type=int, default=100)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="resume a matching partial cache")
    group.add_argument("--force", action="store_true", help="replace an existing cache and manifest")
    return parser.parse_args()


def main():
    """Generate one raw cache from a reachable Kev server."""
    args = parse_args()
    manifest_path = args.manifest or args.output_file.with_suffix(".manifest.json")
    try:
        columns = parse_text_columns(args.text_columns)
        if args.progress_every < 1:
            raise ValueError("progress-every must be positive")
        manifest = cache_rows(
            args.csv_file, args.output_file, manifest_path, args.model, args.model_label,
            columns, cache_topk=args.topk, kev_url=args.kev_url,
            resume=args.resume, force=args.force, progress_every=args.progress_every,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    print(f"Wrote {args.output_file}")
    print(f"Wrote {manifest_path}")
    print(f"Model {manifest['model']} ({manifest['model_label']}), variant {manifest['variant']}, "
          f"rows {manifest['rows']}, cache topk {manifest['cache_topk']}")


if __name__ == "__main__":
    main()
