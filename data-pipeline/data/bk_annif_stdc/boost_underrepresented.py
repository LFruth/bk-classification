"""Boost below-median BK base classes with title-only records from bk_annif_stdc.

bk_annif_stdc has no abstracts, so its records are not used as regular
training text; instead selected base classes are topped up with +N title-only
records sampled with a seeded reservoir (Algorithm R). With --split, the
target classes and the median class size are derived from that split file
(e.g. a training split) and the boost rows are merged into a copy of it,
leaving the other splits untouched; without --split the full dataset.csv is
used as before. Only classes below the median class size, plus the new class
49.00, are boosted.

Records may carry several base classes: a record is a candidate for every
class it resolves to and is written once with its full base list in bk_column.
Each boosted class is sampled with up to N records containing it; because rows
keep all their base classes, a class can appear in more than N rows when
co-labeled records were sampled for other classes.

Duplicate detection works on a sorted-token fingerprint of the title (case-,
order- and punctuation-insensitive). Titles already present in the base files
(the split files or dataset.csv) are loaded before sampling, so a boost
candidate can never duplicate an existing record from any split.

Outputs:
- boost_rows_...csv: sampled rows in the base file's schema (audit file)
- <merged file>: the base file + the boost rows appended, plus an optional
  .csv.gz copy (--gzip); without --split this is dataset_boosted<N>.csv, with
  --split it is <split-stem>_boosted<N>.csv next to the split file.
- with --nested-boost M: an M-per-class random subsample of the N sample,
  sharing the ids of the main sample so doses stay traceable.

Boost rows are written with the CURRENT column order of the base file (columns
a boost row does not carry, e.g. 'lang', are written empty), so a schema
change cannot shift columns positionally; the merged file is re-read and
verified afterwards - a boost row without label or title aborts the run.
"""

import argparse
import csv
import gzip
import random
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent
MODEL_DIR = DATA_DIR.parent
REPO_ROOT = MODEL_DIR.parent
sys.path.insert(0, str(BASE_DIR.parent.parent / "bk_mapping"))
sys.path.insert(0, str(MODEL_DIR))

from bk_parser import Basisklassifikation, resolve_base

TRAIN_FILE = BASE_DIR / "train.tsv"
TRAININGSET_FILE = DATA_DIR / "dataset.csv"

FIELDS = ["id", "source", "ddc", "bk", "titles", "descriptions", "subjects", "bk_column"]
SOURCE_NAME = "annif_stdc"
NEW_CLASS = "49.00"
URI_RE = re.compile(r"bk/(\d+\.\d+)>")
CLASS_RE = re.compile(r"\d+\.\d+")


def parse_args():
    """Parse the boost size, optional split file, nested subsample size and seed."""
    p = argparse.ArgumentParser(
        description="Boost below-median BK base classes with title-only annif records.")
    p.add_argument("--per-class", type=int, default=500, help="Boost rows sampled per boosted class")
    p.add_argument("--split", type=Path, default=DATA_DIR / "splits" / "b500" / "train.csv",
                   help="Split file (e.g. train.csv) to derive targets and median from and to merge "
                        "the boost rows into; default: dataset.csv")
    p.add_argument("--nested-boost", type=int, default=0,
                   help="Also write an M-per-class random subsample of the main sample (0 = off)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gzip", action="store_true",
                   help="Also write a .csv.gz copy of the merged file")
    return p.parse_args()


def normalize_title(title):
    """Collapse whitespace and lowercase a title."""
    return " ".join(title.split()).lower()


def title_key(title):
    """Return an order- and punctuation-insensitive fingerprint of a title for duplicate detection."""
    tokens = sorted(re.sub(r"[^a-z0-9]+", " ", normalize_title(title)).split())
    return " ".join(tokens)


def make_base_resolver(vocab):
    """Return a memoized notation -> base class resolver."""
    cache = {}

    def resolve(notation):
        if notation not in cache:
            cache[notation] = resolve_base(vocab, notation)
        return cache[notation]

    return resolve


def load_class_counts(paths):
    """Return per-class row counts of the first file and classes only found in the later files."""
    counts = Counter()
    with open(paths[0], encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for part in (row.get("bk_column") or "").split("|"):
                part = part.strip()
                if part:
                    counts[part] += 1
    extra = set()
    for path in paths[1:]:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                for part in (row.get("bk_column") or "").split("|"):
                    part = part.strip()
                    if part and part not in counts:
                        extra.add(part)
    return counts, extra


def load_title_keys(paths):
    """Collect title fingerprints from the given files so sampling can skip known titles."""
    keys = set()
    for path in paths:
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                title = (row.get("titles") or "").strip()
                if title:
                    keys.add(title_key(title))
    return keys


def dataset_header(path):
    """Return the column names of the base file; boost rows are written in this order."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def check_schema(fieldnames):
    """Abort when the base file lacks a boost field - appending would silently shift columns."""
    missing = [c for c in FIELDS if c not in fieldnames]
    if missing:
        sys.exit(f"The base file lacks the boost column(s) {missing} - boost rows would misalign, aborting")


def sample_boost_records(targets, per_class, seed, known_keys):
    """Reservoir-sample up to per_class records per boosted class among records containing it.

    Streams train.tsv once; a record with several base classes is a candidate
    for every one of them. Per class the reservoir holds per_class records and
    each later candidate replaces a uniformly drawn slot with probability
    per_class / n (n = unique-title candidates seen for the class, Algorithm R).
    Candidates whose title fingerprint is already known from the base files
    are skipped.
    """
    vocab = Basisklassifikation()
    resolve = make_base_resolver(vocab)
    rng = random.Random(seed)
    reservoirs = {c: [] for c in targets}
    pools = Counter()
    seen = set(known_keys)
    unresolved = Counter()
    skipped = 0
    with open(TRAIN_FILE, encoding="utf-8-sig") as f:
        for line in f:
            title, _, labels = line.rstrip("\n").partition("\t")
            notations = URI_RE.findall(labels)
            if not notations or not title.strip():
                skipped += 1
                continue
            bases = []
            for notation in notations:
                base = resolve(notation)
                if base is None:
                    unresolved[notation] += 1
                elif base not in bases:
                    bases.append(base)
            if not bases:
                continue
            key = title_key(title)
            if key in seen:
                continue
            seen.add(key)
            record = (title, notations, bases)
            for cls in bases:
                if cls not in reservoirs:
                    continue
                pools[cls] += 1
                reservoir = reservoirs[cls]
                n = pools[cls]
                if n <= per_class:
                    reservoir.append(record)
                else:
                    j = rng.randrange(n)
                    if j < per_class:
                        reservoir[j] = record
    return reservoirs, pools, unresolved, skipped


def build_rows(reservoirs):
    """Build deduplicated boost rows, fingerprint-keyed, in the base file's schema.

    A record sampled for several classes is written once, carrying all its
    base classes in bk_column.
    """
    unique = {}
    for res in reservoirs.values():
        for title, notations, bases in res:
            unique[title_key(title)] = (title, notations, bases)
    rows = []
    for key in sorted(unique):
        title, notations, bases = unique[key]
        rows.append({
            "id": "",
            "source": SOURCE_NAME,
            "ddc": "",
            "bk": " | ".join(notations),
            "titles": title,
            "descriptions": "",
            "subjects": "",
            "bk_column": " | ".join(bases),
        })
    for i, row in enumerate(rows, 1):
        row["id"] = f"annif-stdc-{i:06d}"
    return rows


def nested_subsample_rows(rows, reservoirs, m, seed):
    """Pick an m-per-class random subsample, keeping the ids of the main sample."""
    rng = random.Random(seed)
    selected = set()
    for res in reservoirs.values():
        chosen = rng.sample(res, min(m, len(res)))
        selected.update(title_key(title) for title, _, _ in chosen)
    return [row for row in rows if title_key(row["titles"]) in selected]


def write_boost_file(rows, out_path, fieldnames):
    """Write the sampled boost rows to the given CSV using the base file's schema."""
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_merged_trainingset(rows, source_path, out_path, fieldnames):
    """Copy the base file and append the boost rows aligned to its column order."""
    copied = 0
    with open(source_path, encoding="utf-8-sig", newline="") as fin, open(
        out_path, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        writer.writerow(next(reader))
        for row in reader:
            writer.writerow(row)
            copied += 1
        writer.writerows([[row.get(c, "") for c in fieldnames] for row in rows])
    return copied


def verify_merged_boost_rows(merged_path, expected_rows, min_dose):
    """Re-read the merged file and abort if boost rows lost labels or text, carry
    malformed classes or fall below a class's minimum dose; return the number of
    boost rows containing each class (co-label spillover included)."""
    count = 0
    dose = Counter()
    with open(merged_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("source") or "").strip() != SOURCE_NAME:
                continue
            count += 1
            if not (row.get("bk_column") or "").strip() or not (row.get("titles") or "").strip():
                sys.exit(f"Boost row {row.get('id')!r} has an empty bk_column or titles in "
                         f"{merged_path.name} - column misalignment, do not use this output")
            classes = [p.strip() for p in row["bk_column"].split("|") if p.strip()]
            malformed = [c for c in classes if not CLASS_RE.fullmatch(c)]
            if malformed:
                sys.exit(f"Boost row {row.get('id')!r} carries malformed class(es) {malformed} "
                         f"in {merged_path.name} - column misalignment, do not use this output")
            dose.update(classes)
    if count != expected_rows:
        sys.exit(f"Expected {expected_rows:,} boost rows in {merged_path.name}, found {count:,}")
    short = {c: (dose.get(c, 0), exp) for c, exp in min_dose.items() if dose.get(c, 0) < exp}
    if short:
        sys.exit(f"Per-class dose below minimum (found, minimum) in {merged_path.name}: {short} "
                 f"- do not use this output")
    return dose


def write_gzip_file(csv_path):
    """Compress a written CSV to <name>.gz so it survives size-limited transfers."""
    gz_path = Path(str(csv_path) + ".gz")
    with open(csv_path, "rb") as fin, gzip.open(gz_path, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout)
    return gz_path


def main():
    """Boost the below-median classes of the base file with title-only records and write the outputs."""
    args = parse_args()
    if args.split:
        if not args.split.exists():
            sys.exit(f"Split file not found: {args.split}")
        siblings = [args.split.with_name(name) for name in ("val.csv", "test.csv")
                    if args.split.with_name(name).exists()]
        base_paths = [args.split] + siblings
        base_paths.append(DATA_DIR / "tplus" / "registry_eval.csv")
        out_dir = args.split.parent
        stem = args.split.stem
    else:
        base_paths = [TRAININGSET_FILE]
        out_dir = DATA_DIR
        stem = "dataset"

    fieldnames = dataset_header(base_paths[0])
    check_schema(fieldnames)
    counts, eval_only = load_class_counts(base_paths)
    median = statistics.median(counts.values()) if counts else 0
    targets = {c for c, n in counts.items() if n < median}
    targets.add(NEW_CLASS)
    skipped_classes = sorted(c for c, n in counts.items() if n >= median)
    print(f"Median class size in {base_paths[0].name}: {median:g}")
    print(f"Boosting {len(targets)} below-median classes (incl. {NEW_CLASS}), "
          f"skipping {len(skipped_classes)} classes at/above the median")
    print("Boosted classes (rows in the base file): "
          + ", ".join(f"{c}({counts.get(c, 0)})" for c in sorted(targets)))
    if eval_only:
        print(f"WARNING: classes absent from {base_paths[0].name} but present in the "
              f"other splits: {sorted(eval_only)}")
    known = load_title_keys(base_paths)
    print(f"Loaded {len(known):,} known title fingerprints from {len(base_paths)} file(s)")
    reservoirs, pools, unresolved, skipped = sample_boost_records(
        targets, args.per_class, args.seed, known)
    rows = build_rows(reservoirs)
    if args.split:
        boost_path = out_dir / f"boost_rows_{stem}_{args.per_class}.csv"
    else:
        boost_path = BASE_DIR / f"boost_rows_{args.per_class}.csv"
    merged_path = out_dir / f"{stem}_boosted{args.per_class}.csv"
    write_boost_file(rows, boost_path, fieldnames)
    copied = write_merged_trainingset(rows, base_paths[0], merged_path, fieldnames)
    dose = {c: min(args.per_class, pools.get(c, 0)) for c in targets}
    contains = verify_merged_boost_rows(merged_path, len(rows), dose)
    if args.gzip:
        gz_path = write_gzip_file(merged_path)
        print(f"Compressed to {gz_path.name} ({gz_path.stat().st_size:,} bytes).")
    multi = sum(1 for row in rows if "|" in row["bk_column"])
    secondary = sum(1 for row in rows
                    if any(c.strip() not in targets
                           for c in row["bk_column"].split("|") if c.strip()))
    print(f"Wrote {len(rows):,} boost rows to {boost_path.name} "
          f"({sum(dose.values()):,} class doses, {multi:,} rows with several base classes, "
          f"{secondary:,} rows with a non-boosted secondary class).")
    print(f"Rows containing a boosted class (co-label spillover included): "
          f"min={min(contains.get(c, 0) for c in dose):,}, "
          f"max={max(contains.get(c, 0) for c in dose):,}")
    print(f"Wrote {copied:,} original + {len(rows):,} boost rows to {merged_path.name}.")
    print(f"Skipped {skipped:,} rows without title or labels.")
    if pools:
        print(f"Sampling pools (unique candidates containing the class): "
              f"min={min(pools.values()):,}, max={max(pools.values()):,}")
    print(f"Unresolved notations: {dict(unresolved) if unresolved else 'none'}")
    if args.nested_boost:
        sub_rows = nested_subsample_rows(rows, reservoirs, args.nested_boost, args.seed)
        if args.split:
            sub_boost_path = out_dir / f"boost_rows_{stem}_{args.nested_boost}.csv"
        else:
            sub_boost_path = BASE_DIR / f"boost_rows_{args.nested_boost}.csv"
        sub_merged_path = out_dir / f"{stem}_boosted{args.nested_boost}.csv"
        write_boost_file(sub_rows, sub_boost_path, fieldnames)
        write_merged_trainingset(sub_rows, base_paths[0], sub_merged_path, fieldnames)
        sub_dose = {c: min(args.nested_boost, pools.get(c, 0)) for c in targets}
        verify_merged_boost_rows(sub_merged_path, len(sub_rows), sub_dose)
        if args.gzip:
            write_gzip_file(sub_merged_path)
        print(f"Wrote {len(sub_rows):,} nested boost rows to {sub_boost_path.name} "
              f"and {sub_merged_path.name} (ids preserved from the {args.per_class} sample).")


if __name__ == "__main__":
    main()
