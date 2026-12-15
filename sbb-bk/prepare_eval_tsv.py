#!/usr/bin/env python3
"""Convert evaluation CSVs to Annif TSV corpus format.

Reads a dataset CSV (test.csv / registry_eval.csv) and writes an Annif document
TSV where each line is: <text>\t<gold uri>[\t<gold uri> ...]

- The document text is built from the CSV columns given via --text-columns
  (default: titles only; e.g. titles,descriptions,subjects for the full setup).
- The gold subjects are taken from `bk_column`, which contains BK Hauptklasse
  notations (e.g. "50.00" or "44.00 | 54.00"). Each notation is mapped to the
  main-class URI used by the model vocabulary (bk_hauptklassen.tsv), e.g.
  "50.00" -> https://uri.gbv.de/terminology/bk/50
"""

import argparse
import csv
import sys
from pathlib import Path

VOCAB_URI_PREFIX = "https://uri.gbv.de/terminology/bk/"


def load_vocab_uris(vocab_path):
    """Collect all URIs from the Annif TSV vocabulary file."""
    uris = set()
    with open(vocab_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            uris.add(line.split("\t")[0].strip("<>"))
    return uris


def notation_to_uri(notation):
    """Map a BK notation such as '50.00' to its Hauptklasse URI."""
    main_class = notation.strip().split(".")[0]
    return f"{VOCAB_URI_PREFIX}{main_class}"


def convert(csv_path, tsv_path, vocab_uris, text_cols):
    """Read the CSV and write the Annif TSV file; returns (written, skipped) counts."""
    written = skipped = 0
    with open(csv_path, encoding="utf-8", newline="") as fh, \
            open(tsv_path, "w", encoding="utf-8", newline="") as out:
        reader = csv.DictReader(fh)
        for row in reader:
            gold_notations = [p.strip() for p in row["bk_column"].split("|") if p.strip()]
            if not gold_notations:
                skipped += 1
                continue
            uris = [notation_to_uri(n) for n in gold_notations]
            unknown = [u for u in uris if u not in vocab_uris]
            if unknown:
                sys.exit(f"ERROR: gold value(s) {unknown} not in vocabulary ({row['id']})")
            title = " ".join(
                (row.get(c) or "").replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
                for c in text_cols
                if (row.get(c) or "").strip()
            )
            out.write(title + "\t" + "\t".join(uris) + "\n")
            written += 1
    return written, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv_file", help="input CSV (e.g. data/test.csv)")
    ap.add_argument("tsv_file", help="output Annif TSV (e.g. data/test_tds.tsv)")
    ap.add_argument("--vocab", default="annif/bk-hauptklassen-omikuji/bk_hauptklassen.tsv",
                    help="model vocabulary TSV used to validate gold URIs")
    ap.add_argument("--text-columns", default="titles,descriptions,subjects",
                    help="comma-separated CSV columns concatenated as the document text "
                         "(default: titles; e.g. titles,descriptions,subjects)")
    args = ap.parse_args()

    vocab_uris = load_vocab_uris(args.vocab)
    text_cols = [c.strip() for c in args.text_columns.split(",")]
    written, skipped = convert(args.csv_file, args.tsv_file, vocab_uris, text_cols)
    print(f"{args.csv_file} -> {args.tsv_file}: {written} documents written, {skipped} skipped (no gold)")


if __name__ == "__main__":
    main()
