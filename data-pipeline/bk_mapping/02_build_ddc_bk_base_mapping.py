"""Build a DDC -> BK main class (BASE class) lookup from the curated mapping pairs.

Reads bk_mapping/bk_ddc_mappings.csv plus the community vote counts from
bk_mapping/mapping_votes.csv, resolves every BK notation to the level-2 main
class (Hauptklasse) it belongs to, excludes net-downvoted mappings, and writes:
- ddc_bk_base_mappings.csv / .json : unambiguous DDC classes -> BK BASE class (1-1 only)
- ddc_bk_base_conflicts.csv        : all BASE candidates per DDC class with
                                     multiple candidates (consumers skip these)
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

from bk_parser import Basisklassifikation

BASE_DIR = Path(__file__).resolve().parent
MAPPINGS_FILE = BASE_DIR / "bk_ddc_mappings.csv"
VOTES_FILE = BASE_DIR / "mapping_votes.csv"
OUT_CSV = BASE_DIR / "ddc_bk_base_mappings.csv"
OUT_JSON = BASE_DIR / "ddc_bk_base_mappings.json"
CONFLICTS_FILE = BASE_DIR / "ddc_bk_base_conflicts.csv"

def resolve_base(key, items):
    """Return the main class (level-2 BASE) a BK notation belongs to, or None."""
    if key not in items:
        # legacy notations: '54' -> main class '54.00'
        if f"{key}.00" not in items:
            return None
        key = f"{key}.00"
    current = key
    prev = None
    while True:
        item = items.get(current)
        if item is None:
            return None
        nxt = item.get("broader") or []
        if not nxt:
            # walk ended at the root group; the node below it is the BASE class
            return prev
        prev = current
        current = nxt[0]


def expand_ranges(ddc):
    """Expand range notations like '481-488' or '634.1-634.6' into single classes."""
    m = re.fullmatch(r"(\d+)(?:\.(\d+))?-(\d+)(?:\.(\d+))?", ddc)
    if not m:
        return [ddc]
    a_int, a_dec, b_int, b_dec = m.groups()
    if a_dec or b_dec:
        if a_dec is None or b_dec is None or len(a_dec) != len(b_dec):
            return [ddc]
        lo, hi = int(a_dec), int(b_dec)
        if hi < lo or hi - lo > 100:
            return [ddc]
        return [f"{a_int}.{str(i).zfill(len(a_dec))}" for i in range(lo, hi + 1)]
    lo, hi = int(a_int), int(b_int)
    if hi < lo or hi - lo > 100:
        return [ddc]
    pad = len(a_int) if a_int.startswith("0") else 0
    return [str(i).zfill(pad) for i in range(lo, hi + 1)]


def load_votes():
    """Load community votes keyed by mapping URI; empty dict if the file is missing."""
    if not VOTES_FILE.exists():
        print(f"Warning: {VOTES_FILE.name} not found, vote handling skipped")
        return {}
    with open(VOTES_FILE, encoding="utf-8") as f:
        return {row["mapping_uri"]: (int(row["votes_up"]), int(row["votes_down"])) for row in csv.DictReader(f)}


def format_candidate(base, entry):
    """Format one conflict candidate as 'notation (types xcount, votes)'."""
    types = "; ".join(t for t in entry["types"] if t) or "no type"
    votes = f", {entry['up']}/{entry['down']} votes" if entry["up"] or entry["down"] else ""
    return f"{base} ({types} x{entry['count']}{votes})"



def main():
    """Load the mappings, resolve them to main classes and write the lookup files."""
    vocab = Basisklassifikation()
    votes = load_votes()
    with open(MAPPINGS_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    candidates = defaultdict(dict)  # ddc -> {base: {"types", "creators", "uris", "count", "up", "down"}}
    counts = defaultdict(int)       # reason -> skipped row count
    unknown = defaultdict(int)      # unresolvable bk_notation -> row count
    excluded = []                   # (bk, ddc, uri, up, down) of net-downvoted mappings

    for row in rows:
        ddc = (row.get("ddc_notation") or "").strip()
        bk = (row.get("bk_notation") or "").strip()
        if not ddc:
            counts["rows without ddc_notation"] += 1
            continue
        if not bk:
            counts["rows without bk_notation"] += 1
            continue
        base = resolve_base(bk, vocab.items)
        if base is None:
            counts["rows with unresolvable bk_notation"] += 1
            unknown[bk] += 1
            continue
        up, down = votes.get(row.get("mapping_uri") or "", (0, 0))
        if up < down:
            excluded.append((bk, ddc, row.get("mapping_uri"), up, down))
            continue
        for target in expand_ranges(ddc):
            entry = candidates[target].setdefault(base, {"types": set(), "creators": set(), "uris": set(), "count": 0, "up": 0, "down": 0})
            entry["types"].add(row.get("type") or "")
            entry["creators"].add(row.get("creator") or "")
            entry["uris"].add(row.get("mapping_uri") or "")
            entry["count"] += 1
            entry["up"] += up
            entry["down"] += down

    # build lookup and conflict report
    ranked_map = {}
    for ddc, bases in candidates.items():
        ranked_map[ddc] = sorted(
            bases.items(),
            key=lambda kv: (-kv[1]["count"], -(kv[1]["up"] - kv[1]["down"]), kv[0]),
        )

    # 1-1 lookup: only DDC classes with a single BASE candidate; every DDC with
    # multiple candidates is excluded and documented in the conflicts file.
    lookup = {}
    conflict_ddcs = 0
    for ddc, ranked in ranked_map.items():
        if len(ranked) == 1:
            lookup[ddc] = ranked[0][0]
        else:
            conflict_ddcs += 1

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ddc_notation", "bk_base_notation", "bk_base_label", "mapping_types", "creators", "mapping_uris", "votes_up", "votes_down"])
        for ddc, ranked in sorted(ranked_map.items()):
            best, entry = ranked[0]
            w.writerow([ddc, best, vocab.get_label(best), "; ".join(t for t in entry["types"] if t), "; ".join(c for c in entry["creators"] if c), "; ".join(u for u in entry["uris"] if u), entry["up"], entry["down"]])

    with open(CONFLICTS_FILE, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ddc_notation", "bk_base_notation", "mapping_types", "row_count", "votes_up", "votes_down"])
        for ddc, ranked in sorted(ranked_map.items()):
            if len(ranked) > 1:
                for b, entry in ranked:
                    w.writerow([ddc, b, "; ".join(t for t in entry["types"] if t), entry["count"], entry["up"], entry["down"]])

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(lookup, f, indent=2, ensure_ascii=False, sort_keys=True)

    print(f"DDC classes mapped (unambiguous 1-1): {len(lookup)}")
    print(f"Rows skipped (no/unknown bk_notation): {counts['rows with unresolvable bk_notation']}")
    print(f"Rows excluded (net-downvoted mappings): {len(excluded)}")
    print(f"Conflicting DDC classes (excluded from the lookup, see conflicts file): {conflict_ddcs}")

    if excluded:
        print("\nExcluded net-downvoted mappings:")
        for bk, ddc, uri, up, down in excluded:
            print(f"  BK {bk} <-> DDC {ddc} ({up} up / {down} down) {uri}")
    if unknown:
        print("\nUnresolvable BK notations (rows dropped):")
        for bk, n in sorted(unknown.items()):
            print(f"  {bk}: {n} rows")
    print("\nConflicting DDC classes, documented in the conflicts file and excluded from the lookup:")
    for ddc, ranked in sorted(ranked_map.items()):
        if len(ranked) < 2:
            continue
        parts = [format_candidate(b, e) for b, e in ranked]
        print(f"  {ddc}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
