"""Combine the test and train CSVs into one deduplicated dataset.

Streams both input CSVs, keeps the label and text columns, drops rows whose
id was already seen, and writes the result as a single CSV file.
"""

import csv
import time
import os

INPUT_FILES = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "test.csv"), 
               os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.csv")]
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weber_combined.csv")
COLUMNS = ["id", "duplicate", "ddc", "bk", "titles", "descriptions", "payloadSubjects"]


def combine(input_files, output_file):
    """Stream all input CSVs into one deduplicated output CSV."""
    total_in = 0
    total_out = 0
    seen = set()
    with open(output_file, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(COLUMNS)
        for path in input_files:
            start_rows = total_out
            with open(path, encoding="utf-8-sig", newline="") as fin:
                reader = csv.DictReader(fin)
                if "id" not in (reader.fieldnames or []):
                    raise SystemExit(f"'id' column not found in {path}")
                for row in reader:
                    key = row.get("id") or ""
                    if key:
                        if key in seen:
                            continue
                        seen.add(key)
                    writer.writerow([row.get(col) or "" for col in COLUMNS])
                    total_out += 1
            print(f"  {path}: {total_out - start_rows:,} rows kept")
    return total_out


def main():
    """Run the combine step and print a summary."""
    start = time.time()
    total_out = combine(INPUT_FILES, OUTPUT_FILE)
    print(f"Done: {total_out:,} rows written to {OUTPUT_FILE} "
          f"in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
