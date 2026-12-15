"""Create effective train/val/test splits for the BK classifier.

Reads a prepared dataset (dataset.csv or a .gz variant such as
dataset_boosted20.csv.gz) and writes train/val/test CSVs plus a distribution
report. The split is:

- group-aware: rows are grouped by record identity (id plus a normalized
  title fingerprint merged across ids), so duplicate records from different
  sources or augmented copies never straddle train and eval sets;
- multi-label stratified: labels (bk_column base classes) are distributed
  over the splits with iterative stratification (Sechidis et al. 2011) as
  implemented by scikit-multilearn's IterativeStratification, so rare classes
  appear in val/test whenever possible;
- reproducible: fixed seed, deterministic ordering.

Usage:
    python create_splits.py                       # dataset.csv, 80/10/10
    python create_splits.py --input data/dataset_boosted20.csv.gz --ratios 0.8 0.1 0.1
"""

import argparse
import csv
import gzip
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from skmultilearn.model_selection import IterativeStratification

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "data" / "dataset.csv"
OUT_DIR = BASE_DIR / "data" / "splits" / "default"
LABEL_COL = "bk_column"
ID_COL = "id"
SEED = 42
MIN_FINGERPRINT_LEN = 20  # titles shorter than this are no duplicate signal


# Parses CLI arguments for input file, split ratios and seed.
def parse_args():
    p = argparse.ArgumentParser(description="Create group-aware multi-label train/val/test splits.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Dataset CSV (plain or .gz)")
    p.add_argument("--outdir", type=Path, default=OUT_DIR, help="Output directory")
    p.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1],
                   metavar=("TRAIN", "VAL", "TEST"), help="Split ratios, must sum to 1")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-fingerprint", action="store_true",
                   help="Group only by id, skip title-fingerprint dedup across ids")
    return p.parse_args()


# Opens a possibly gzipped CSV as a DictReader.
def open_csv(path):
    if path.suffix == ".gz":
        return csv.DictReader(gzip.open(path, "rt", encoding="utf-8"))
    return csv.DictReader(open(path, encoding="utf-8-sig", newline=""))


# Returns a normalized title fingerprint used to detect duplicate records.
def fingerprint(row):
    title = (row.get("titles") or "").strip().lower()
    title = re.sub(r"[^a-z0-9]+", " ", title).strip()
    if len(title) < MIN_FINGERPRINT_LEN:
        return None
    return hashlib.md5(title.encode("utf-8")).hexdigest()


# Builds disjoint groups of rows that are the same record (union of id and title fingerprint).
def build_groups(rows, use_fingerprint=True):
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_key = defaultdict(list)
    for i, row in enumerate(rows):
        rid = (row.get(ID_COL) or "").strip()
        if rid:
            by_key[("id", rid)].append(i)
        if use_fingerprint:
            fp = fingerprint(row)
            if fp:
                by_key[("fp", fp)].append(i)
    for members in by_key.values():
        for j in members[1:]:
            union(members[0], j)

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    return list(groups.values())


# Multi-label iterative stratification (Sechidis et al. 2011) via scikit-multilearn:
# each group goes to the split with the largest remaining per-label demand, rare
# label combinations first, so rare classes keep their share in every split.
def iterative_stratification(group_labels, ratios, rng, random_state):
    labels = sorted({lab for labels_of_group in group_labels for lab in labels_of_group})
    index = {lab: i for i, lab in enumerate(labels)}
    y = np.zeros((len(group_labels), len(labels)), dtype=int)
    for g, labels_of_group in enumerate(group_labels):
        for lab in labels_of_group:
            y[g, index[lab]] = 1
    X = np.arange(len(group_labels)).reshape(-1, 1)  # placeholder features; splits depend on y only
    # scikit-multilearn 0.2.0 draws its randomness from numpy's global RNG (its own
    # random_state argument is a no-op), so reproducibility comes from seeding here.
    np.random.seed(random_state)
    splitter = IterativeStratification(
        n_splits=len(ratios),
        order=1,
        sample_distribution_per_fold=list(ratios),
    )
    split_groups = [[int(g) for g in test_idx] for _, test_idx in splitter.split(X, y)]
    for group in split_groups:
        rng.shuffle(group)
    return split_groups


# Writes one split file and returns the written row count.
def write_split(path, header, rows, indices):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in indices:
            writer.writerow([rows[i].get(c, "") for c in header])
    return len(indices)


# Prints per-label row distribution across splits.
def report_distribution(names, group_labels, split_groups, groups):
    all_labels = sorted({lab for labels in group_labels for lab in labels})
    print(f"\n{'label':<10}{'total':>9}" + "".join(f"{n:>12}" for n in names))
    for lab in all_labels:
        total = sum(len(groups[g]) for g, labels in enumerate(group_labels) if lab in labels)
        counts = [sum(len(groups[g]) for g in split_groups[s] if lab in group_labels[g])
                  for s in range(len(split_groups))]
        print(f"{lab:<10}{total:>9}" + "".join(f"{c:>12}" for c in counts))
    sizes = [sum(len(groups[g]) for g in split_groups[s]) for s in range(len(split_groups))]
    n_rows = sum(len(g) for g in groups)
    print(f"{'ROWS':<10}{n_rows:>9}" + "".join(f"{c:>12}" for c in sizes))


def main():
    args = parse_args()
    if abs(sum(args.ratios) - 1.0) > 1e-6:
        sys.exit(f"Ratios must sum to 1 (got {sum(args.ratios)})")

    rows = list(open_csv(args.input))
    print(f"Loaded {len(rows):,} rows from {args.input}")

    groups = build_groups(rows, use_fingerprint=not args.no_fingerprint)
    print(f"{len(groups):,} record groups ({len(rows) - len(groups):,} rows grouped as duplicates)")

    # labels per group = union of the members' bk_column parts
    group_labels = []
    for members in groups:
        labels = []
        for i in members:
            for part in (rows[i].get(LABEL_COL) or "").split("|"):
                part = part.strip()
                if part and part not in labels:
                    labels.append(part)
        group_labels.append(labels)

    rng = np.random.default_rng(args.seed)
    split_groups = iterative_stratification(group_labels, args.ratios, rng, args.seed)

    names = ["train", "val", "test"]
    header = list(rows[0].keys())
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem.removesuffix(".csv")
    for s, name in enumerate(names):
        indices = [i for g in split_groups[s] for i in groups[g]]
        path = args.outdir / f"{name}.csv"
        n = write_split(path, header, rows, indices)
        print(f"Wrote {n:,} rows -> {path}")

    report_distribution(names, group_labels, split_groups, groups)


if __name__ == "__main__":
    main()
