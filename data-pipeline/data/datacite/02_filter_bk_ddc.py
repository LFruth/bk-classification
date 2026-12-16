"""Filter the pruned DataCite JSONL down to records with BK or DDC subjects.

Streams the filtered JSONL row by row, keeps records whose subjects contain a
Basisklassifikation (BK) or Dewey Decimal Classification (DDC) entry, detected
by scheme name (substring, case-insensitive) or scheme/value URI, drops the
heavy unused fields (creators, url, rightsList, state, version, timestamps),
and adds `ddc` and `bk` fields holding the respective subject value(s),
pipe-separated if several.
"""

import argparse
import json
import os
import re
import sys
import time

KEEP_FIELDS = ["doi", "publicationYear", "language", "types", "titles",
               "descriptions", "subjects", "publisher"]
BK_SCHEME_NAMES = {"bk", "bkl"}
DDC_VALUE_RE = re.compile(r"^\d{1,3}(\.\d+)?$")
BK_VALUE_RE = re.compile(r"^(0|1-2|3-4|5|7-8|\d{2}(\.\d{2})?)$")
# cheap text markers; a line without any of these cannot contain a BK/DDC subject
PREFILTER_MARKERS = (
    "ddc", "DDC", "dewey", "Dewey", "terminology/bk",
    '"bk"', '"BK"', '"BKL"', "asisklassifikation",
)


def parse_args():
    """Parse and return command line arguments."""
    p = argparse.ArgumentParser(
        description="Filter the DataCite JSONL to BK/DDC-subject records with ddc and bk fields.")
    p.add_argument("input", nargs="?", default="data/filtered.jsonl", help="Filtered DataCite JSONL")
    p.add_argument("--output", default="data/filtered_bk_ddc.jsonl", help="Output JSONL path")
    p.add_argument("--include-untagged", action="store_true",
                   help="Also treat untagged numeric subjects as DDC/BK notations "
                        "(disables the fast pre-filter; very few such records exist)")
    return p.parse_args()


def extract_subject_values(subjects, include_untagged=False):
    """Return (ddc_values, bk_values, has_ddc, has_bk) from one subjects list."""
    ddc, bk = [], []
    has_ddc = has_bk = False
    for entry in subjects:
        if not isinstance(entry, dict):
            continue
        scheme = str(entry.get("subjectScheme") or "").strip().lower()
        uri = (str(entry.get("schemeUri") or "") + " " + str(entry.get("valueUri") or "")).lower()
        value = str(entry.get("subject") or "").strip()
        is_ddc = ("ddc" in scheme or "dewey" in scheme
                  or "dewey" in uri or "ddc-sachgruppen" in uri)
        is_bk = (scheme in BK_SCHEME_NAMES or "basisklassifikation" in scheme
                 or "terminology/bk" in uri)
        if is_ddc:
            has_ddc = True
            if value:
                ddc.append(value)
        elif is_bk:
            has_bk = True
            if value:
                bk.append(value)
        elif include_untagged and value:
            if DDC_VALUE_RE.match(value):
                ddc.append(value)
            elif BK_VALUE_RE.match(value):
                bk.append(value)
    return ddc, bk, has_ddc, has_bk


def fmt_duration(seconds):
    """Format a duration in seconds as HH:MM:SS."""
    seconds = max(0, int(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    """Stream the JSONL, keep BK/DDC records, and write them with ddc and bk fields."""
    force_utf8_console()
    args = parse_args()
    stats = {"records": 0, "prefiltered": 0, "matched": 0, "with_ddc": 0, "with_bk": 0}
    start = time.time()
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "filtered_bk_ddc.jsonl"), "w", encoding="utf-8", newline="") as fout:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "filtered.jsonl"), encoding="utf-8", newline="") as fin:
                for line in fin:
                    stats["records"] += 1
                    if not args.include_untagged and not any(m in line for m in PREFILTER_MARKERS):
                        continue
                    stats["prefiltered"] += 1
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    ddc, bk, has_ddc, has_bk = extract_subject_values(
                        rec.get("subjects") or [], args.include_untagged)
                    if not (ddc or bk or has_ddc or has_bk):
                        continue
                    stats["matched"] += 1
                    if ddc or has_ddc:
                        stats["with_ddc"] += 1
                    if bk or has_bk:
                        stats["with_bk"] += 1
                    out = {k: rec[k] for k in KEEP_FIELDS if k in rec}
                    out["ddc"] = " | ".join(dict.fromkeys(ddc))
                    out["bk"] = " | ".join(dict.fromkeys(bk))
                    fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                    if stats["matched"] % 5000 == 0 or stats["records"] % 2000000 == 0:
                        elapsed = time.time() - start
                        rate = stats["records"] / elapsed if elapsed > 0 else 0.0
                        text = (f"{stats['records']:,} scanned | {stats['matched']:,} matched"
                                f" (ddc {stats['with_ddc']:,}, bk {stats['with_bk']:,})"
                                f" | {rate:,.0f} rec/s | elapsed {fmt_duration(elapsed)}")
                        print("\r" + text + " " * 6, end="", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted; keeping the partial output.")
    print()
    elapsed = time.time() - start
    size_mb = os.path.getsize(args.output) / (1024 * 1024) if os.path.isfile(args.output) else 0
    print(f"Scanned {stats['records']:,} records | prefiltered {stats['prefiltered']:,}"
          f" | matched {stats['matched']:,} (ddc {stats['with_ddc']:,}, bk {stats['with_bk']:,})")
    print(f"Wrote {args.output} ({size_mb:,.1f} MiB) in {fmt_duration(elapsed)}")


def force_utf8_console():
    """Make console printing robust to non-UTF8 code pages such as Windows cp1252."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


if __name__ == "__main__":
    main()
