"""Filter the combined Weber dataset to rows with a valid BK or DDC label.

Drops rows whose ddc and bk columns contain no valid classification notation,
normalizes the remaining label values, and rewrites the CSV in place.
"""

import csv
import os
import re

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weber_combined.csv")
OUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weber_combined_filtered.csv")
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
    """Filter the combined CSV in place to rows with valid labels."""
    tmp_file = DATA_FILE + ".tmp"
    kept = dropped = 0
    with open(DATA_FILE, encoding="utf-8-sig", newline="") as fin:
        reader = csv.DictReader(fin)
        fieldnames = reader.fieldnames
        rows_out = open(OUT_FILE, "w", encoding="utf-8", newline="")
        writer = csv.writer(rows_out)
        writer.writerow(fieldnames)
        with rows_out:
            for row in reader:
                ddc = extract_notations(row["ddc"], DDC_NOTATION)
                bk = extract_notations(row["bk"], BK_NOTATION)
                if not ddc and not bk:
                    dropped += 1
                    continue
                row["ddc"] = " | ".join(ddc)
                row["bk"] = " | ".join(bk)
                writer.writerow([row[c] for c in fieldnames])
                kept += 1
    print(f"Kept {kept:,} rows, dropped {dropped:,} rows.")


if __name__ == "__main__":
    main()
