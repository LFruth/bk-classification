"""Sample a class-balanced K10plus pretraining corpus from bk_annif_stdc.

Draws up to --per-class title-only records per BK base class from train.tsv
with a seeded reservoir (Algorithm R) and reserves --val-per-class per class
for a validation split, so the pretraining corpus is nearly class-balanced
while the fine-tuning stage supplies the target-domain signal. Reuses the
boost script's title fingerprint and base-class resolver: duplicate titles
are kept once, and titles already present in the --exclude files (the real
train/val/test splits) never enter the pretraining corpus.

Outputs a directory the trainer accepts directly via --splits-dir:
- train.csv: sampled pretraining rows (dataset schema)
- val.csv: small per-class validation sample
- test.csv: copy of val.csv (unused, but the trainer requires the file)
"""

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from boost_underrepresented import ( 
    DATA_DIR, SOURCE_NAME, URI_RE, load_title_keys, make_base_resolver, title_key,
)
from bk_parser import Basisklassifikation  

TRAIN_FILE = BASE_DIR / "train.tsv"

DEFAULT_FIELDS = ["id", "source", "lang", "ddc", "bk", "titles", "descriptions", "subjects", "bk_column"]


def parse_args():
    """Parse the per-class sample sizes, seed, output directory and exclusion files."""
    p = argparse.ArgumentParser(
        description="Sample a class-balanced K10plus pretraining corpus from train.tsv.")
    p.add_argument("--per-class", type=int, default=4000, help="Training rows sampled per class")
    p.add_argument("--val-per-class", type=int, default=50, help="Validation rows reserved per class")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=DATA_DIR / "splits" / "k10plus-pretrain",
                   help="Output directory for train.csv/val.csv/test.csv")
    p.add_argument("--exclude", nargs="*", type=Path, default=None,
                   help="CSVs whose titles are excluded from sampling "
                        "(default: the splits/default train/val/test CSVs)")
    return p.parse_args()


def read_header(path):
    """Return the column names of a CSV file."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def sample_pretrain_rows(per_class, val_per_class, seed, known_keys):
    """Stream train.tsv once and reservoir-sample per-class train and val records.

    One reservoir of per_class + val_per_class per class; after shuffling, only
    what exceeds the train quota goes to the validation split and the rest to
    training, and records drawn into the validation split are removed from every
    class's training reservoir so both splits stay disjoint per record.
    """
    resolve = make_base_resolver(Basisklassifikation())
    rng = random.Random(seed)
    capacity = per_class + val_per_class
    reservoirs = {}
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
                pools[cls] += 1
                reservoir = reservoirs.setdefault(cls, [])
                n = pools[cls]
                if n <= capacity:
                    reservoir.append(record)
                else:
                    j = rng.randrange(n)
                    if j < capacity:
                        reservoir[j] = record
    split_rng = random.Random(seed + 1)
    val_res, train_res = {}, {}
    for cls, res in reservoirs.items():
        split_rng.shuffle(res)
        val_size = min(val_per_class, max(0, len(res) - per_class))
        val_res[cls] = res[:val_size]
        train_res[cls] = res[val_size:]
    val_keys = {title_key(title) for res in val_res.values() for title, _, _ in res}
    train_res = {cls: [r for r in res if title_key(r[0]) not in val_keys]
                 for cls, res in train_res.items()}
    return train_res, val_res, pools, unresolved, skipped


def build_rows(reservoir, id_prefix):
    """Build deduplicated rows (fingerprint-keyed) in the dataset schema.

    A record sampled for several classes is written once, carrying all its
    base classes in bk_column.
    """
    unique = {}
    for title, notations, bases in reservoir:
        unique[title_key(title)] = (title, notations, bases)
    rows = []
    for key in sorted(unique):
        title, notations, bases = unique[key]
        rows.append({
            "id": "", "source": SOURCE_NAME, "lang": "", "ddc": "",
            "bk": " | ".join(notations), "titles": title,
            "descriptions": "", "subjects": "", "bk_column": " | ".join(bases),
        })
    for i, row in enumerate(rows, 1):
        row["id"] = f"{id_prefix}{i:06d}"
    return rows


def write_split(rows, path, header):
    """Write rows aligned to the given column order."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([[row.get(c, "") for c in header] for row in rows])


def main():
    """Sample the K10plus pretraining splits and write a trainer-ready directory."""
    args = parse_args()
    if args.exclude is None:
        args.exclude = [DATA_DIR / "splits" / "default" / name
                        for name in ("train.csv", "val.csv", "test.csv")]
        args.exclude.append(DATA_DIR / "tplus" / "registry_eval.csv")
    exclude_paths = []
    for path in args.exclude:
        if path.exists():
            exclude_paths.append(path)
        else:
            print(f"WARNING: exclude file not found, skipping: {path}")
    known = load_title_keys(exclude_paths) if exclude_paths else set()
    print(f"Excluded {len(known):,} known title fingerprints from {len(exclude_paths)} file(s)")
    header = read_header(exclude_paths[0]) if exclude_paths else DEFAULT_FIELDS
    train_res, val_res, pools, unresolved, skipped = sample_pretrain_rows(
        args.per_class, args.val_per_class, args.seed, known)
    train_rows = build_rows([r for res in train_res.values() for r in res], "k10-train-")
    val_rows = build_rows([r for res in val_res.values() for r in res], "k10-val-")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_split(train_rows, args.out_dir / "train.csv", header)
    write_split(val_rows, args.out_dir / "val.csv", header)
    write_split(val_rows, args.out_dir / "test.csv", header)
    presence = Counter(c for row in train_rows for c in row["bk_column"].split(" | "))
    print(f"Train: {len(train_rows):,} rows covering {len(presence)} classes "
          f"(per-class min={min(presence.values()):,}, max={max(presence.values()):,})"
          if presence else "Train: 0 rows")
    print(f"Val:   {len(val_rows):,} rows (test.csv is a copy, unused by the trainer)")
    print(f"Skipped {skipped:,} rows without title or labels")
    print(f"Unresolved notations: {dict(unresolved) if unresolved else 'none'}")
    print(f"Wrote train.csv, val.csv, test.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
