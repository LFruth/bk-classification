"""Corpus statistics for the BK dataset, printed as LaTeX tables.

Reads the prepared dataset (data preparation/data/dataset.csv) plus the
skipped-rows report (dataset_skipped.csv) and prints booktabs LaTeX table
environments to stdout: corpus composition, text statistics, label statistics,
per-class distribution (top-level BK groups), data-quality numbers and
description/subject coverage.

Usage:
    python 04_corpus_stats.py
    python 04_corpus_stats.py --input data/dataset_boosted20.csv.gz
"""

import argparse
import csv
import gzip
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from bk_parser import Basisklassifikation

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "dataset.csv"
DEFAULT_SKIP = BASE_DIR / "data" / "dataset_skipped.csv"


# Parses CLI overrides for the dataset and skipped-rows paths.
def parse_args():
    p = argparse.ArgumentParser(description="Print corpus statistics as LaTeX tables.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Dataset CSV (plain or .gz)")
    p.add_argument("--skip-input", type=Path, default=DEFAULT_SKIP, help="Skipped-rows CSV from 01_create_dataset.py")
    return p.parse_args()


# Opens a possibly gzipped CSV into a DataFrame with plain string columns.
def load_dataset(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", newline="") as f:
        return pd.read_csv(f, dtype=str, keep_default_na=False)


# Splits a pipe-separated label field into a list of notations.
def split_labels(value):
    return [p.strip() for p in (value or "").split("|") if p.strip()]


# Resolves a base class to its top-level group by walking the broader chain.
def resolve_top(vocab, base):
    current = base
    while True:
        item = vocab.items.get(current)
        if item is None:
            return None
        broader = item.get("broader") or []
        if not broader:
            return current
        current = broader[0]


# Escapes LaTeX special characters in text and numbers.
def tex_escape(text):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(text))


# Formats an integer with thousands separators.
def fmt(n):
    return tex_escape(f"{n:,}")


# Formats a fraction as a LaTeX percentage with one decimal.
def pct(fraction):
    return f"{100 * fraction:.1f}\\%"


# Builds a complete booktabs table environment from header and rows.
def latex_table(caption, label, header, rows, colspec):
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    lines += [" & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# Corpus composition: totals, per-source counts, languages and abstract availability.
def overview_rows(df):
    n = len(df)
    rows = [("Records", fmt(n), "--")]
    for source, count in df["source"].value_counts().items():
        rows.append((f"\\quad {tex_escape(source)}", fmt(count), pct(count / n)))
    lang = df["lang"].str.strip()
    groups = {
        "English": (lang == "en").sum(),
        "German": (lang == "de").sum(),
        "Other language": ((lang != "") & ~lang.isin(["en", "de"])).sum(),
        "Untagged": (lang == "").sum(),
    }
    for name, count in groups.items():
        rows.append((f"\\quad {name}", fmt(count), pct(count / n)))
    has_desc = df["descriptions"].str.strip() != ""
    has_title = df["titles"].str.strip() != ""
    rows.append(("With abstract", fmt(has_desc.sum()), pct(has_desc.mean())))
    rows.append(("Title-only", fmt(((~has_desc) & has_title).sum()), pct(((~has_desc) & has_title).mean())))
    rows.append(("Without text", fmt((~has_desc & ~has_title).sum()), pct((~has_desc & ~has_title).mean())))
    return rows


# Availability of descriptions and subjects, individually and in combination.
def coverage_rows(df):
    has_desc = df["descriptions"].str.strip() != ""
    has_subj = df["subjects"].str.strip() != ""
    both = has_desc & has_subj
    rows = [
        ("With descriptions", fmt(has_desc.sum()), pct(has_desc.mean())),
        ("With subjects", fmt(has_subj.sum()), pct(has_subj.mean())),
        ("With descriptions and subjects", fmt(both.sum()), pct(both.mean())),
        ("With descriptions or subjects", fmt((has_desc | has_subj).sum()), pct((has_desc | has_subj).mean())),
        ("With neither descriptions nor subjects", fmt((~has_desc & ~has_subj).sum()), pct((~has_desc & ~has_subj).mean())),
    ]
    return rows


# Word-count statistics for titles and descriptions (mean, median, 90th percentile).
def text_rows(df):
    rows = []
    title_wc = df["titles"].str.split().str.len()
    desc_wc = df.loc[df["descriptions"].str.strip() != "", "descriptions"].str.split().str.len()
    subject_wc = df.loc[df["subjects"] != "", "subjects"].str.split().str.len()
    for name, series, present in [("Title", title_wc, title_wc > 0), ("Abstract", desc_wc, desc_wc.notna()), ("Subject", subject_wc, subject_wc.notna())]:
        series = series[present]
        rows.append((name, fmt(present.sum()), f"{series.mean():.1f}", f"{series.median():.0f}", f"{series.quantile(0.9):.0f}"))
    return rows


# Label statistics: vocabulary size, cardinality, provenance and long tail.
def label_rows(df):
    n = len(df)
    bases = df["bk_column"].map(split_labels)
    notations = df["bk"].map(split_labels)
    counts = Counter(b for row in bases for b in row)
    cardinality = bases.map(len)
    native = df["bk"].str.strip() != ""
    rows = [
        ("BK notations (raw)", fmt(len({b for row in notations for b in row})), "--"),
        ("Base classes used", fmt(len(counts)), "--"),
        ("Base classes with $<10$ records", fmt(sum(1 for c in counts.values() if c < 10)), "--"),
        ("Base classes with $<100$ records", fmt(sum(1 for c in counts.values() if c < 100)), "--"),
        ("Labels per record (mean)", f"{cardinality.mean():.2f}", "--"),
        ("Labels per record (median)", f"{cardinality.median():.0f}", "--"),
        ("Labels per record (max)", f"{cardinality.max():.0f}", "--"),
        ("Single-label records", fmt((cardinality == 1).sum()), pct((cardinality == 1).mean())),
        ("Multi-label records", fmt((cardinality > 1).sum()), pct((cardinality > 1).mean())),
        ("BK-native labels", fmt(native.sum()), pct(native.mean())),
        ("DDC-fallback labels", fmt((~native).sum()), pct((~native).mean())),
    ]
    return rows


# Record counts per top-level BK group, resolved from the base classes.
def class_rows(df, vocab):
    n = len(df)
    groups = Counter()
    for bases in df["bk_column"].map(split_labels):
        for group in {resolve_top(vocab, b) for b in bases}:
            if group is not None:
                groups[group] += 1
    rows = []
    for key, count in groups.most_common():
        label = vocab.get_label(key) or ""
        rows.append((tex_escape(key), tex_escape(label), fmt(count), pct(count / n)))
    return rows


# Record counts per BK base class with their top-level group.
def base_class_rows(df, vocab):
    n = len(df)
    counts = Counter(b for row in df["bk_column"].map(split_labels) for b in row)
    rows = []
    for key, count in counts.most_common():
        label = (vocab.get_label(key) or "").removesuffix(": Allgemeines")
        rows.append((tex_escape(key), tex_escape(label), tex_escape(resolve_top(vocab, key) or "--"), fmt(count), pct(count / n)))
    return rows


# Data-quality statistics: DDC coverage and skipped-row reasons.
def quality_rows(df, skip_path):
    n = len(df)
    has_ddc = df["ddc"].str.strip() != ""
    native = df["bk"].str.strip() != ""
    fallback = has_ddc & ~native
    rows = [
        ("Records with DDC", fmt(has_ddc.sum()), pct(has_ddc.mean())),
        ("DDC-fallback among DDC records", fmt(fallback.sum()), pct((fallback & has_ddc).mean() if has_ddc.mean() else 0.0)),
    ]
    reason_names = {
        "ddc_conflict": "Conflicting DDC (ambiguous mapping)",
        "ddc_unmapped": "DDC without BK mapping",
        "no_label": "No label available",
        "range_only": "Only top-level range labels",
    }
    skipped_total = 0
    counts = Counter()
    if skip_path.exists():
        with open(skip_path, encoding="utf-8", newline="") as f:
            counts = Counter(row["reason"] for row in csv.DictReader(f))
        skipped_total = sum(counts.values())
    for reason in ["ddc_conflict", "ddc_unmapped", "no_label", "range_only"]:
        rows.append((f"\\quad {reason_names[reason]}", fmt(counts.get(reason, 0)), "--"))
    rows.append(("Skipped rows (total)", fmt(skipped_total), pct(skipped_total / (n + skipped_total) if n + skipped_total else 0.0)))
    return rows


# Loads the dataset and prints all statistics as LaTeX tables.
def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    df = load_dataset(args.input)
    vocab = Basisklassifikation()
    print(f"% Corpus statistics for {args.input.name} ({len(df):,} records)\n")
    print("% --- Table 1: Corpus overview ---")
    print(latex_table(
        "Corpus composition (language tags from source metadata only).", "tab:corpus-overview",
        ["Category", "Records", "Share"], overview_rows(df), "lrr"))
    print("% --- Table 2: Text statistics ---")
    print(latex_table(
        "Text length statistics (words).", "tab:text-stats",
        ["Field", "Present", "Mean", "Median", "P90"], text_rows(df), "lrrrr"))
    print("% --- Table 3: Label statistics ---")
    print(latex_table(
        "Label statistics of the BK training set.", "tab:label-stats",
        ["Statistic", "Value", "Share"], label_rows(df), "lrr"))
    print("% --- Table 4: Class distribution (top level) ---")
    print(latex_table(
        "Records per top-level BK group (multi-label records count once per group).",
        "tab:class-distribution",
        ["Group", "Label", "Records", "Share"], class_rows(df, vocab), "llrr"))
    print("% --- Table 5: Base class distribution ---")
    print(latex_table(
        "Records per BK base class (main class), sorted by frequency.",
        "tab:base-class-distribution",
        ["Base class", "Label", "Group", "Records", "Share"], base_class_rows(df, vocab), "lllrr"))
    print("% --- Table 6: Data quality ---")
    print(latex_table(
        "DDC coverage and skipped rows.", "tab:data-quality",
        ["Statistic", "Value", "Share"], quality_rows(df, args.skip_input), "lrr"))
    print("% --- Table 7: Description and subject coverage ---")
    print(latex_table(
        "Records with descriptions and subjects.", "tab:coverage",
        ["Category", "Records", "Share"], coverage_rows(df), "lrr"))


if __name__ == "__main__":
    main()
