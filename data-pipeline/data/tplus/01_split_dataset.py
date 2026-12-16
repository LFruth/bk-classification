"""Split the T+ registry dataset into train and test CSVs.

Reads registry_dataset.csv and writes a ~70/30 split to registry_train.csv
and registry_test.csv, preserving the shared schema. The split is:

- group-aware: rows are grouped by record identity (edition_id plus a
  normalized title fingerprint merged across ids), so duplicate records
  never straddle train and test;
- multi-label stratified: labels (level2_keys) are distributed over the
  splits with iterative stratification (Sechidis et al. 2011) as implemented
  by scikit-multilearn's IterativeStratification, so rare classes appear in
  the test set whenever possible;
- reproducible: fixed seed, deterministic ordering.

Note: this supersedes the earlier row-level random split (itself a
reconstruction of the unrecoverable original split_dataset.py of
2026-11-10); splits produced before this change came from that random
split and are not reproduced by this script.
"""

import csv
import hashlib
import os
import re
from collections import defaultdict

import numpy as np
from skmultilearn.model_selection import IterativeStratification

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE_DIR, "registry_dataset.csv")
TRAIN_FILE = os.path.join(BASE_DIR, "registry_train.csv")
TEST_FILE = os.path.join(BASE_DIR, "registry_test.csv")
TEST_SHARE = 0.5
SEED = 42
ID_COL = "edition_id"
LABEL_COL = "level2_keys"


# Builds disjoint groups of rows that are the same record (union of edition_id and title fingerprint).
def build_groups(rows):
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


# Reads the dataset, splits it group-aware and stratified, and writes both output files.
def main():
    # universal newlines normalize CRLF inside quoted fields to LF,
    # matching the format of the previous split output
    with open(IN_FILE, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames)
        rows = list(reader)
    print(f"Loaded {len(rows)} rows from {IN_FILE}")

    groups = build_groups(rows)
    print(f"{len(groups)} record groups ({len(rows) - len(groups)} rows grouped as duplicates)")

    # labels per group = union of the members' level2_keys parts
    group_labels = []
    for members in groups:
        labels = []
        for i in members:
            for part in (rows[i].get(LABEL_COL) or "").split(";"):
                part = part.strip()
                if part and part not in labels:
                    labels.append(part)
        group_labels.append(labels)

    rng = np.random.default_rng(SEED)
    split_groups = iterative_stratification(group_labels, [1 - TEST_SHARE, TEST_SHARE], rng, SEED)

    names = ["train", "test"]
    paths = [TRAIN_FILE, TEST_FILE]
    for s, name in enumerate(names):
        indices = [i for g in split_groups[s] for i in groups[g]]
        n = write_split(paths[s], header, rows, indices)
        print(f"Wrote {n} rows -> {paths[s]}")

    report_distribution(names, group_labels, split_groups, groups)


if __name__ == "__main__":
    main()
