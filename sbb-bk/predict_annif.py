#!/usr/bin/env python3
"""Batch-predict BK Hauptklassen with the Annif `bk-main` project for a dataset CSV.

Builds each document text from the CSV columns given via --text-columns
(default: titles only) and writes one JSON line per document:
    {"id": "...", "ranked": [{"notation": "50", "score": 0.42}, ...]}
with the full ranked list of Hauptklassen (all 48 classes by default), so that
shared ranking metrics (P@k, hit@k, recall@k, MRR) can be computed downstream.

Run inside the Annif container (default paths /annif-projects/...) or locally with
annif installed, passing --projects-config/--datadir. Use the annif version the
model was trained with (1.1.0), e.g.:
    docker run --rm -v "<annif dir>:/annif-projects" \
        -v "<annif dir>/bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" \
        quay.io/natlibfi/annif:1.1.0 python /annif-projects/predict_annif.py \
        data/registry_eval.csv data/annif_preds_registry_eval.jsonl
"""

import argparse
import csv
import json
import os
import time


def notation_of(subject):
    # return the Hauptklasse key ("50") for a vocabulary subject; fall back to the URI suffix
    notation = (subject.notation or "").strip()
    if notation:
        return notation.split(".")[0]
    return subject.uri.rstrip("/").rsplit("/", 1)[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_file", help="input dataset CSV with a titles column")
    ap.add_argument("out_file", help="output JSONL file with ranked predictions")
    ap.add_argument("--limit", type=int, default=48, help="max suggestions per document")
    ap.add_argument("--threshold", type=float, default=0.00, help="min score for a suggestion")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--text-columns", default="titles",
                    help="comma-separated CSV columns concatenated as the document text "
                         "(default: titles; e.g. titles,descriptions,subjects)")
    ap.add_argument("--projects-config",
                    default=os.environ.get("ANNIF_PROJECTS_CONFIG", "/annif-projects/projects.cfg"))
    ap.add_argument("--datadir", default=os.environ.get("ANNIF_DATADIR", "/annif-projects/data"))
    args = ap.parse_args()

    from annif.registry import AnnifRegistry

    registry = AnnifRegistry(projects_config_path=args.projects_config,
                             datadir=args.datadir, init_projects=True)
    project = registry.get_project("bk-main")
    subjects = project.vocab.subjects

    text_cols = [c.strip() for c in args.text_columns.split(",")]

    def doc_text(row):
        # join the selected CSV columns into one newline-free document text
        parts = [(row.get(c) or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
                 for c in text_cols]
        return " ".join(p for p in parts if p)

    with open(args.csv_file, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"Loaded {len(rows)} rows from {args.csv_file}")

    started = time.time()
    with open(args.out_file, "w", encoding="utf-8", newline="") as out:
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start:start + args.batch_size]
            batch = project.suggest([doc_text(r) for r in batch_rows])
            filtered = batch.filter(limit=args.limit, threshold=args.threshold)
            for row, result in zip(batch_rows, filtered):
                ranked = sorted(result, key=lambda s: s.score, reverse=True)
                out.write(json.dumps({
                    "id": row["id"],
                    "ranked": [{"notation": notation_of(subjects[s.subject_id]),
                                "score": round(s.score, 6)} for s in ranked],
                }) + "\n")
            done = min(start + args.batch_size, len(rows))
            print(f"  predicted {done}/{len(rows)} ({time.time() - started:.0f}s)")
    print(f"Wrote {args.out_file}")


if __name__ == "__main__":
    main()
