"""Create the BK training set from the combined dataset.

Keeps records with a Basisklassifikation label, resolves each BK notation to
its level-2 main class (BASE class), and writes the result with an additional
bk_column holding the base class(es). Records without a BK label fall back to
their DDC notation; ambiguous (conflicting) or unmapped DDCs are skipped and
reported in a separate analysis CSV. Top-level group ranges (e.g. '1-2') are
not used as labels; rows left without any label are reported as range_only.
"""

import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from bk_parser import Basisklassifikation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE_DIR, "data", "combined.csv")
OUT_FILE = os.path.join(BASE_DIR, "data", "dataset.csv")
SKIP_FILE = os.path.join(BASE_DIR, "data", "dataset_skipped.csv")
MAPPINGS_FILE = os.path.join(BASE_DIR, "bk_mapping", "ddc_bk_base_mappings.json")
CONFLICTS_FILE = os.path.join(BASE_DIR, "bk_mapping", "ddc_bk_base_conflicts.csv")


# Parses optional input/output overrides, e.g. to read a boilerplate-cleaned combined CSV.
def parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Create the BK training set CSV with the base-class column.")
    p.add_argument("--input", default=IN_FILE, help="Combined dataset CSV (default: data/combined.csv)")
    p.add_argument("--out", default=OUT_FILE, help="Output CSV (default: data/dataset.csv)")
    p.add_argument("--skip-out", default=SKIP_FILE, help="Skipped-rows CSV (default: data/dataset_skipped.csv)")
    return p.parse_args()


def load_ddc_lookup():
    """Load the 1-1 DDC -> BK base lookup plus the set of ambiguous (conflicting) DDC notations."""
    with open(MAPPINGS_FILE, encoding="utf-8") as f:
        mapping = json.load(f)
    with open(CONFLICTS_FILE, encoding="utf-8") as f:
        conflicts = {row["ddc_notation"] for row in csv.DictReader(f)}
    return mapping, conflicts


def resolve_base(vocab, key):
    """Return the level-2 main class a BK notation belongs to; top-level groups map to themselves."""
    if key not in vocab.items:
        if f"{key}.00" in vocab.items:
            key = f"{key}.00"
        else:
            return None
    current, prev = key, None
    while True:
        item = vocab.items.get(current)
        if item is None:
            return None
        nxt = item.get("broader") or []
        if not nxt:
            return prev if prev is not None else current
        prev, current = current, nxt[0]


def is_top_level_range(base):
    """Return True for range-like notations (e.g. '1-2') that carry no subject signal."""
    return bool(re.fullmatch(r"\d+-\d+", base)) or base == '0'


def normalize_ddc(part):
    """Normalize one DDC notation: strip whitespace/float artifacts and zero-pad to 3 digits."""
    part = part.strip()
    if re.fullmatch(r"\d+\.0+", part):
        part = part.split(".")[0]
    if part.isdigit():
        part = part.zfill(3)
    return part


def main():
    """Create the BK training set CSV with the base-class column."""
    args = parse_args()
    in_file, out_file, skip_file = args.input, args.out, args.skip_out
    vocab = Basisklassifikation()
    lookup, conflicts = load_ddc_lookup()
    kept = 0
    multi_label = 0
    skipped = {"ddc_conflict": 0, "ddc_unmapped": 0, "no_label": 0, "range_only": 0}
    unresolved = []
    with open(in_file, encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames + ["bk_column"]
        with open(out_file, "w", encoding="utf-8", newline="") as fout, open(
            skip_file, "w", encoding="utf-8", newline=""
        ) as fskip:
            writer = csv.writer(fout)
            writer.writerow(fieldnames)
            skip_writer = csv.writer(fskip)
            skip_writer.writerow(["reason", "id", "ddc", "bk"])
            for row in reader:
                bases = []
                bk = (row["bk"] or "").strip()
                if bk:
                    for part in bk.split("|"):
                        part = part.strip()
                        if not part:
                            continue
                        base = resolve_base(vocab, part)
                        if base is None:
                            unresolved.append(part)
                        elif base not in bases:
                            bases.append(base)
                if not bases and (row["ddc"] or "").strip():
                    notations = [normalize_ddc(p) for p in row["ddc"].split("|")]
                    notations = [p for p in notations if p]
                    if any(p in conflicts for p in notations):
                        skipped["ddc_conflict"] += 1
                        skip_writer.writerow(["ddc_conflict", row["id"], (row["ddc"] or "").strip(), (row["bk"] or "").strip()])
                        continue
                    for part in notations:
                        base = lookup.get(part)
                        if base is not None and base not in bases:
                            bases.append(base)
                filtered = [b for b in bases if not is_top_level_range(b)]
                if bases and not filtered:
                    skipped["range_only"] += 1
                    skip_writer.writerow(["range_only", row["id"], (row["ddc"] or "").strip(), (row["bk"] or "").strip()])
                    continue
                bases = filtered
                if not bases:
                    reason = "ddc_unmapped" if (row["ddc"] or "").strip() else "no_label"
                    skipped[reason] += 1
                    skip_writer.writerow([reason, row["id"], (row["ddc"] or "").strip(), (row["bk"] or "").strip()])
                    continue
                if len(bases) > 1:
                    multi_label += 1
                row["bk_column"] = " | ".join(bases)
                writer.writerow([row[c] for c in fieldnames])
                kept += 1
    print(f"Kept {kept:,} records with a base-class label.")
    print(f"{multi_label:,} of them carry multiple base-class labels.")
    print(f"Skipped {skipped['ddc_conflict']:,} rows with ambiguous DDC (see bk_mapping/ddc_bk_base_conflicts.csv).")
    print(f"Skipped {skipped['no_label']:,} rows without BK label or DDC.")
    print(f"Skipped {skipped['ddc_unmapped']:,} rows whose DDC has no mapping entry.")
    print(f"Skipped {skipped['range_only']:,} rows whose only label was a top-level range.")
    if unresolved:
        print(f"Unresolved BK notations: {len(unresolved)} -> {sorted(set(unresolved))}")


if __name__ == "__main__":
    main()
