"""Create the registry eval set from the registry test CSV.

Normalizes registry_test.csv to the shared trainingset schema (id, source,
ddc, bk, titles, descriptions, subjects) and resolves each BK notation to
its level-2 main class, exactly like create_trainingset.py does for the
training set. The result is written with an additional bk_column holding
the base class(es); rows without any resolvable label are skipped and
reported on the console.
"""

import csv
import os
import sys
from pathlib import Path

# data preparation root (create_dataset) and repo-root scripts (bk_parser)
_BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_BASE))
sys.path.insert(0, str(_BASE.parent / "scripts"))

from bk_mapping.bk_parser import Basisklassifikation, resolve_base, is_top_level_range

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE_DIR, "registry_test.csv")
OUT_FILE = os.path.join(BASE_DIR, "registry_eval.csv")
COLUMNS = ["id", "source", "ddc", "bk", "titles", "descriptions", "subjects", "bk_column"]


def main():
    """Create the registry eval CSV with the base-class column."""
    vocab = Basisklassifikation()
    kept = 0
    skipped = {"no_label": 0, "range_only": 0}
    unresolved = []
    with open(IN_FILE, encoding="utf-8-sig", newline="") as fin, open(
        OUT_FILE, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(COLUMNS)
        for row in reader:
            bk = [k.strip() for k in (row.get("bk_keys") or "").split(";") if k.strip()]
            bases = []
            for part in bk:
                base = resolve_base(vocab, part)
                if base is None:
                    unresolved.append(part)
                elif base not in bases:
                    bases.append(base)
            filtered = [b for b in bases if not is_top_level_range(b)]
            if bases and not filtered:
                skipped["range_only"] += 1
                continue
            bases = filtered
            if not bases:
                skipped["no_label"] += 1
                continue
            out = {
                "id": row["edition_id"],
                "source": "registry",
                "ddc": "",
                "bk": " | ".join(bk),
                "titles": row["title"],
                "descriptions": row["abstract"],
                "subjects": "",
                "bk_column": " | ".join(bases),
            }
            writer.writerow([out[c] for c in COLUMNS])
            kept += 1
    print(f"Kept {kept:,} records with a base-class label.")
    print(f"Skipped {skipped['no_label']:,} rows without a resolvable BK label.")
    print(f"Skipped {skipped['range_only']:,} rows whose only labels were top-level ranges.")
    if unresolved:
        print(f"Unresolved BK notations: {len(unresolved)} -> {sorted(set(unresolved))}")


if __name__ == "__main__":
    main()
