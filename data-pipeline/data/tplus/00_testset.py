import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "bk_mapping"))
from bk_parser import Basisklassifikation

EDITIONS_FILE = Path(__file__).resolve().parent / "edition.json"
OUTPUT_FILE = Path(__file__).resolve().parent / "registry_dataset.csv"


def load_editions():
    # load editions and index them by entity id
    with open(EDITIONS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    return {item["entityId"]: item for item in data["items"]}


def pick_lang(entries, lang="eng"):
    # return the value for the preferred language, falling back to the first entry
    if not entries:
        return ""
    for entry in entries:
        if entry.get("@lang") == lang:
            return entry.get("@value", "")
    return entries[0].get("@value", "")


def get_bk_keys(edition):
    # return the assigned BK keys of an edition
    return [entry["@reference"] for entry in edition["properties"].get("disciplines_bk", [])]


def chain_for_key(bk, key):
    # build the path from top level down to the key; unknown keys yield just themselves
    chain = []
    current = key
    seen = set()
    while current and current not in seen:
        seen.add(current)
        chain.append(current)
        item = bk.get_item(current)
        broader = item.get("broader") if item else None
        current = broader[0] if broader else None
    return list(reversed(chain))


def collect_levels(bk, keys):
    # map all BK keys of an edition onto the three hierarchy levels
    levels = [set(), set(), set()]
    for key in keys:
        chain = chain_for_key(bk, key)
        # level 1 is always the top-level ancestor; levels 2 and 3 hold the most specific keys
        levels[0].add(chain[0])
        if len(chain) == 2:
            levels[1].add(chain[1])
        elif len(chain) > 2:
            levels[1].add(chain[-2])
            levels[2].add(chain[-1])
    return [";".join(sorted(s)) for s in levels]


def build_rows(editions, bk):
    # build one CSV row per edition that has BK disciplines
    rows = []
    for edition in editions.values():
        keys = get_bk_keys(edition)
        if not keys:
            continue
        properties = edition["properties"]
        level1, level2, level3 = collect_levels(bk, keys)
        if not level2 and not level3:
            print(f"Skipping {edition['entityId']} with keys {keys}")
            continue
        rows.append({
            "edition_id": edition.get("uniqueId", edition["entityId"]),
            "title": pick_lang(properties.get("main_title", [])),
            "abstract": pick_lang(properties.get("abstract", [])),
            "bk_keys": ";".join(keys),
            "level1_keys": level1,
            "level2_keys": level2,
            "level3_keys": level3,
        })
    return rows


def main():
    editions = load_editions()
    bk = Basisklassifikation()
    rows = build_rows(editions, bk)
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
