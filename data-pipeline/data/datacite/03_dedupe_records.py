"""Deduplicate the filtered DataCite JSONL by normalized text content.

Collapses records whose titles and descriptions are identical after
lowercasing, digit removal, and whitespace collapsing, keeping the first
occurrence.
"""

import json
import os
import re

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "valid_bk_ddc.jsonl")
OUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deduped_bk_ddc.jsonl")
DIGITS_RE = re.compile(r"\d+")


def normalize(text):
    """Return the normalized text key: lowercased, digits stripped, whitespace collapsed."""
    return " ".join(DIGITS_RE.sub("", text.lower()).split())


def text_of(rec, field, key):
    """Return the whitespace-joined values of one repeated attribute field."""
    return " ".join(x.get(key, "") for x in (rec.get(field) or []) if isinstance(x, dict))


def main():
    """Deduplicate the filtered JSONL in place by normalized titles and descriptions."""
    seen = set()
    total = 0
    kept = 0
    with open(DATA_FILE, encoding="utf-8") as fin:
        with open(OUT_FILE, "w", encoding="utf-8", newline="") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total += 1
                key = (normalize(text_of(rec, "titles", "title")),
                       normalize(text_of(rec, "descriptions", "description")))
                if key in seen:
                    continue
                seen.add(key)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
    print(f"Kept {kept:,} of {total:,} records after deduplication.")


if __name__ == "__main__":
    main()
