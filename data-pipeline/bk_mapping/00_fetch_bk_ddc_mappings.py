"""Download all BK-DDC mappings from the coli-conc JSKOS API into a flat CSV.

Fetches mappings in both directions between the Basisklassifikation (BK, http://bartoc.org/en/node/18785)
and the Dewey Decimal Classification (DDC, http://bartoc.org/en/node/241), deduplicates them,
and writes one row per mapped concept pair plus the raw JSKOS objects as NDJSON for reference.
"""

import argparse
import csv
import json
import time

import requests

API_BASE = "https://coli-conc.gbv.de/api/mappings"
BK_SCHEME = "http://bartoc.org/en/node/18785"
DDC_SCHEME = "http://bartoc.org/en/node/241"


def parse_args():
    """Parse and return command line arguments."""
    p = argparse.ArgumentParser(description="Bulk-download BK-DDC mappings from the coli-conc JSKOS API.")
    p.add_argument("--out-csv", default="bk_ddc_mappings.csv", help="Output CSV path")
    p.add_argument("--out-ndjson", default="bk_ddc_mappings.ndjson", help="Raw JSKOS output path")
    p.add_argument("--page-size", type=int, default=1000, help="Mappings per request")
    p.add_argument("--timeout", type=int, default=60, help="Per-request timeout in seconds")
    p.add_argument("--max-retries", type=int, default=5, help="Retries per request")
    return p.parse_args()


def fetch_with_retry(session, params, args):
    """GET the mappings endpoint, retrying on network and server errors."""
    last_err = ""
    for attempt in range(1, args.max_retries + 1):
        try:
            resp = session.get(API_BASE, params=params, timeout=args.timeout)
            if resp.status_code == 200:
                return resp.json()
            last_err = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_err = str(exc)
        wait = min(60.0, 2.0 ** (attempt - 1))
        print(f"Retry {attempt}/{args.max_retries} in {wait:.0f}s ({last_err})", flush=True)
        time.sleep(wait)
    raise SystemExit(f"Giving up after {args.max_retries} retries: {last_err}")


def member_notation(member):
    """Return the first notation of a JSKOS concept member."""
    notations = member.get("notation") or []
    return str(notations[0]) if notations else ""


def side_scheme(member):
    """Classify a mapping member as BK or DDC by its concept URI."""
    uri = member.get("uri", "")
    if "terminology/bk" in uri:
        return "BK"
    if "dewey.info" in uri:
        return "DDC"
    return ""


def creator_names(mapping):
    """Join the creator labels of a mapping into one string."""
    names = []
    for c in mapping.get("creator") or []:
        label = c.get("prefLabel") or {}
        name = label.get("en") or next(iter(label.values()), "") or c.get("uri", "")
        names.append(name)
    return "|".join(names)


def pair_rows(mapping):
    """Yield one flat row per BK/DDC concept pair in a mapping."""
    frm = (mapping.get("from") or {}).get("memberSet") or []
    to = (mapping.get("to") or {}).get("memberSet") or []
    types = "|".join(str(t).rsplit("#", 1)[-1].rsplit("/", 1)[-1] for t in mapping.get("type") or [])
    creators = creator_names(mapping)
    uri = mapping.get("uri", "")
    for a in frm:
        for b in to:
            schemes = (side_scheme(a), side_scheme(b))
            if schemes == ("BK", "DDC"):
                bk, ddc = a, b
            elif schemes == ("DDC", "BK"):
                bk, ddc = b, a
            else:
                continue
            yield {
                "bk_notation": member_notation(bk),
                "ddc_notation": member_notation(ddc),
                "type": types,
                "creator": creators,
                "mapping_uri": uri,
            }


def main():
    """Fetch all BK-DDC mappings in both directions and write CSV plus NDJSON files."""
    args = parse_args()
    session = requests.Session()
    combos = [
        ("BK->DDC", {"fromScheme": BK_SCHEME, "toScheme": DDC_SCHEME}),
        ("DDC->BK", {"fromScheme": DDC_SCHEME, "toScheme": BK_SCHEME}),
    ]
    mappings = []
    raw_all = []
    seen = set()
    for label, base in combos:
        offset = 0
        while True:
            batch = fetch_with_retry(session, dict(base, limit=args.page_size, offset=offset), args)
            if not isinstance(batch, list):
                raise SystemExit(f"Unexpected API response at offset {offset}: {str(batch)[:200]}")
            fetched = len(batch)
            for m in batch:
                for row in pair_rows(m):
                    key = (row["bk_notation"], row["ddc_notation"], row["type"])
                    if key not in seen:
                        seen.add(key)
                        mappings.append(row)
            raw_all.extend(batch)
            print(f"{label}: {fetched} mappings at offset {offset} (total pairs: {len(mappings)})", flush=True)
            if fetched < args.page_size:
                break
            offset += args.page_size
            time.sleep(0.2)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["bk_notation", "ddc_notation", "type", "creator", "mapping_uri"])
        writer.writeheader()
        writer.writerows(mappings)
    with open(args.out_ndjson, "w", encoding="utf-8") as f:
        for m in raw_all:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    bk_set = {r["bk_notation"] for r in mappings}
    ddc_set = {r["ddc_notation"] for r in mappings}
    print(f"\nWrote {len(mappings)} mapping pairs to {args.out_csv}")
    print(f"Distinct BK classes: {len(bk_set)} | distinct DDC classes: {len(ddc_set)}")
    print("Sample rows:")
    for r in mappings[:5]:
        print(f"  BK {r['bk_notation']:<8} <-> DDC {r['ddc_notation']:<10} [{r['type']}]")


if __name__ == "__main__":
    main()
