"""Download all mapping vote annotations (assessing +1/-1) from the coli-conc API.

Fetches every annotation with motivation 'assessing' (community votes on mappings),
aggregates them per target mapping URI, and writes a CSV with up/down/net vote
counts per mapping.
"""

import argparse
import csv
import time
from collections import defaultdict

import requests

API_BASE = "https://coli-conc.gbv.de/api/annotations"


def parse_args():
    """Parse and return command line arguments."""
    p = argparse.ArgumentParser(description="Download mapping vote annotations from the coli-conc JSKOS API.")
    p.add_argument("--out-csv", default="mapping_votes.csv", help="Output CSV path")
    p.add_argument("--page-size", type=int, default=1000, help="Annotations per request")
    p.add_argument("--timeout", type=int, default=60, help="Per-request timeout in seconds")
    p.add_argument("--max-retries", type=int, default=5, help="Retries per request")
    return p.parse_args()


def fetch_with_retry(session, params, args):
    """GET the annotations endpoint, retrying on network and server errors."""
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


def main():
    """Fetch all vote annotations, aggregate them per mapping and write the votes CSV."""
    args = parse_args()
    session = requests.Session()
    votes = defaultdict(lambda: [0, 0])  # mapping uri -> [up, down]
    total = 0
    offset = 0
    while True:
        batch = fetch_with_retry(session, {"motivation": "assessing", "limit": args.page_size, "offset": offset}, args)
        if not isinstance(batch, list):
            raise SystemExit(f"Unexpected API response at offset {offset}: {str(batch)[:200]}")
        for annotation in batch:
            target = (annotation.get("target") or {}).get("id") or ""
            value = str(annotation.get("bodyValue") or "")
            if not target:
                continue
            if value == "+1":
                votes[target][0] += 1
            elif value == "-1":
                votes[target][1] += 1
        total += len(batch)
        print(f"{len(batch)} annotations at offset {offset} (total: {total})", flush=True)
        if len(batch) < args.page_size:
            break
        offset += args.page_size
        time.sleep(0.2)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mapping_uri", "votes_up", "votes_down", "votes_net"])
        for uri in sorted(votes):
            up, down = votes[uri]
            writer.writerow([uri, up, down, up - down])
    print(f"\nWrote {len(votes)} voted mappings to {args.out_csv}")


if __name__ == "__main__":
    main()
