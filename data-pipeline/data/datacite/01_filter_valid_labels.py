"""Filter the DataCite JSONL to records with a valid BK or DDC label.

Drops records whose ddc and bk fields contain no valid classification
notation, normalizes the remaining label values, and writes the result to a
new JSONL file.
"""

import json
import os
import re

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "filtered_bk_ddc.jsonl")
OUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "valid_bk_ddc.jsonl")
DDC_NOTATION = re.compile(r"^(\d{1,3}(?:\.\d)?)(?:\s|:|$)")
BK_NOTATION = re.compile(r"^((?:0|1-2|3-4|5|7-8|\d{2}(?:\.\d{2})?))(?:\s|:|$)")


def extract_notations(value, pattern):
    """Return the deduplicated valid notations found in one raw cell."""
    found = []
    for part in (value or "").split("|"):
        m = pattern.match(part.strip())
        if m:
            found.append(m.group(1))
    return list(dict.fromkeys(found))


def main():
    """Filter the JSONL to records with valid labels and write the result."""
    kept = dropped = 0
    with open(DATA_FILE, encoding="utf-8") as fin, \
         open(OUT_FILE, "w", encoding="utf-8", newline="") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ddc = extract_notations(rec.get("ddc", ""), DDC_NOTATION)
            bk = extract_notations(rec.get("bk", ""), BK_NOTATION)
            if not ddc and not bk:
                dropped += 1
                continue
            rec["ddc"] = " | ".join(ddc)
            rec["bk"] = " | ".join(bk)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"Kept {kept:,} records, dropped {dropped:,} records.")


if __name__ == "__main__":
    main()
