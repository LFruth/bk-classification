"""Filter the DataCite Public Data File down to qualified Dataset/Collection records.

Streams the downloaded .tar archive (or an extracted folder of part_*.jsonl.gz
files) without full extraction, applies the same filters as download_datacite.py
(resource types + qualified subjects), and writes matched records to a UTF-8 CSV
with console progress tracking. Standard library only, Python 3.9+.
"""

import argparse
import csv
import glob
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

FIELDNAMES = [
    "doi", "publicationYear", "resourceTypeGeneral", "resourceType", "publisher",
    "titles", "descriptions", "subjects", "creators", "registered", "updated",
]


def parse_args():
    """Parse and return command line arguments."""
    p = argparse.ArgumentParser(
        description="Filter the DataCite Public Data File (.tar or extracted folder) to a CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", help="Downloaded public data file (.tar) or extracted folder")
    p.add_argument("--output", default="datacite_filtered.csv", help="Output CSV path")
    p.add_argument("--resource-types", default="Dataset,Collection",
                   help="Comma-separated resourceTypeGeneral values to keep")
    p.add_argument("--subject-filter", choices=["any", "scheme", "uri", "both"], default="any",
                   help="any=scheme OR uri, scheme=subjectScheme only, uri=schemeURI only, both=both present")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    p.add_argument("--max-parts", type=int, default=0,
                   help="Stop after N parts this run (0 = all); useful for test runs")
    p.add_argument("--state", default="", help="Resume state file (default: <output>.state)")
    p.add_argument("--fresh", action="store_true", help="Ignore any existing resume state")
    p.add_argument("--bom", action="store_true", help="Write UTF-8 with BOM so Excel opens it correctly")
    return p.parse_args()


def filters_hash(resource_types, subject_mode):
    """Hash the active filters so stale resume state is detected."""
    payload = "|".join((*sorted(resource_types), subject_mode)).encode("utf-8")
    return hashlib.md5(payload).hexdigest()[:8]


def subjects_qualified(subjects, mode):
    """Return True if the record's subjects satisfy the chosen qualification mode."""
    if not subjects:
        return False
    dicts = [s for s in subjects if isinstance(s, dict)]
    has_scheme = any(s.get("subjectScheme") for s in dicts)
    has_uri = any(s.get("schemeUri") for s in dicts)
    if mode == "scheme":
        return has_scheme
    if mode == "uri":
        return has_uri
    if mode == "both":
        return has_scheme and has_uri
    return has_scheme or has_uri


def record_attributes(rec):
    """Return the attributes dict of one public-file JSON record in any known shape."""
    if not isinstance(rec, dict):
        return {}
    if isinstance(rec.get("attributes"), dict):
        return rec["attributes"]
    data = rec.get("data")
    if isinstance(data, dict) and isinstance(data.get("attributes"), dict):
        return data["attributes"]
    return rec


def to_text(value):
    """Flatten a string, dict, or list of these into one pipe-separated string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("name") or value.get("title") or ""
    if isinstance(value, list):
        return " | ".join(t for t in (to_text(v) for v in value) if t)
    return str(value)


def row_from_attributes(attrs):
    """Map one DataCite DOI record's attributes to a flat CSV row."""
    types = attrs.get("types") or {}
    return {
        "doi": attrs.get("doi", ""),
        "publicationYear": attrs.get("publicationYear", ""),
        "resourceTypeGeneral": types.get("resourceTypeGeneral", ""),
        "resourceType": types.get("resourceType", ""),
        "publisher": to_text(attrs.get("publisher")),
        "titles": to_text([t.get("title") for t in attrs.get("titles") or []]),
        "descriptions": to_text([d.get("description") for d in attrs.get("descriptions") or []]),
        "subjects": json.dumps(attrs.get("subjects") or [], ensure_ascii=False),
        "creators": to_text([c.get("name") for c in attrs.get("creators") or []]),
        "registered": attrs.get("registered", ""),
        "updated": attrs.get("updated", ""),
    }


def filter_part(task):
    """Decompress one part, filter its records, and return (name, rows, scanned)."""
    name, data, resource_types, subject_mode = task
    rows = []
    scanned = 0
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
        for raw in gz:
            scanned += 1
            # cheap pre-filter: skip lines lacking a qualified-subject key before parsing
            if b'"subjectScheme"' not in raw and b'"schemeUri"' not in raw:
                continue
            try:
                attrs = record_attributes(json.loads(raw))
            except ValueError:
                continue
            if (attrs.get("types") or {}).get("resourceTypeGeneral") not in resource_types:
                continue
            if not subjects_qualified(attrs.get("subjects"), subject_mode):
                continue
            rows.append(row_from_attributes(attrs))
    return name, rows, scanned


def discover_folder_parts(root):
    """Return the sorted list of part file paths under an extracted folder."""
    paths = sorted(glob.glob(os.path.join(root, "**", "part_*.jsonl.gz"), recursive=True))
    if not paths:
        paths = sorted(glob.glob(os.path.join(root, "**", "*.jsonl.gz"), recursive=True))
    return paths


def iter_parts_tar(path, skip):
    """Yield (name, size, data) per tar member; data is None unless it is a part to process."""
    with tarfile.open(path, "r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            base = os.path.basename(member.name.replace("\\", "/"))
            is_part = base.startswith("part_") and base.endswith(".jsonl.gz")
            if is_part and member.name not in skip:
                f = tf.extractfile(member)
                yield member.name, member.size, (f.read() if f else b"")
            else:
                # the stream skips over unread member data on the next iteration
                yield member.name, member.size, None


def fmt_bytes(n):
    """Format a byte count with a human-readable binary unit."""
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def fmt_duration(seconds):
    """Format a duration in seconds as HH:MM:SS."""
    seconds = max(0, int(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def print_progress(parts_done, total_parts, bytes_done, total_bytes, scanned, matched, start):
    """Print a single-line in-place progress update."""
    elapsed = time.time() - start
    rate = bytes_done / elapsed if elapsed > 0 else 0.0
    pct = 100.0 * bytes_done / total_bytes if total_bytes else 0.0
    remaining = max(0, total_bytes - bytes_done)
    eta = remaining / rate if rate > 0 else 0
    parts_str = f"{parts_done:,}/{total_parts:,}" if total_parts else f"{parts_done:,}"
    line = (f"Part {parts_str} | {fmt_bytes(bytes_done)}/{fmt_bytes(total_bytes)} ({pct:5.1f}%)"
            f" | {fmt_bytes(rate)}/s | scanned {scanned:,} | matched {matched:,}"
            f" | ETA {fmt_duration(eta)} | elapsed {fmt_duration(elapsed)}")
    print("\r" + line + " " * 5, end="", flush=True)


def force_utf8_console():
    """Make console printing robust to non-UTF8 code pages such as Windows cp1252."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main():
    """Run the filter and write the CSV."""
    force_utf8_console()
    args = parse_args()
    resource_types = tuple(t.strip() for t in args.resource_types.split(",") if t.strip())
    if not resource_types:
        raise SystemExit("No resource types given for --resource-types")
    workers = max(1, args.workers)
    fhash = filters_hash(resource_types, args.subject_filter)
    state_path = args.state or (args.output + ".state")

    done = set()
    resumed = 0
    if not args.fresh and os.path.isfile(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if lines and lines[0].startswith("# filters="):
            if lines[0] == f"# filters={fhash}":
                done = set(lines[1:])
            else:
                print("Filters changed since the last run; ignoring existing resume state.")
        else:
            done = set(lines)
        resumed = len(done)

    if os.path.isdir(args.input):
        parts = discover_folder_parts(args.input)
        if not parts:
            raise SystemExit(f"No part_*.jsonl.gz files found under {args.input}")
        total_parts = len(parts)
        total_bytes = sum(os.path.getsize(p) for p in parts)

        def part_stream():
            """Yield (path, size, data) per part; data is None for skipped parts."""
            for path in parts:
                size = os.path.getsize(path)
                if path in done:
                    yield path, size, None
                else:
                    with open(path, "rb") as f:
                        yield path, size, f.read()
    elif os.path.isfile(args.input):
        total_parts = 0
        total_bytes = os.path.getsize(args.input)
        part_stream = lambda: iter_parts_tar(args.input, done)
    else:
        raise SystemExit(f"Input not found: {args.input}")

    print(f"Input: {args.input} ({fmt_bytes(total_bytes)})")
    print(f"Filters: resourceTypeGeneral in {','.join(resource_types)}; subjects: {args.subject_filter}")
    print(f"Output: {args.output} | workers: {workers} | state: {state_path}")
    if resumed:
        print(f"Resuming: {resumed:,} parts already completed.")

    scanned = 0
    matched = 0
    parts_done = 0
    parts_submitted = 0
    bytes_seen = 0
    interrupted = False
    start = time.time()
    encoding = "utf-8-sig" if args.bom else "utf-8"

    def consume(future):
        """Write one completed part's rows and update progress and state."""
        nonlocal scanned, matched, parts_done
        try:
            name, rows, n_scanned = future.result()
        except BrokenProcessPool:
            raise SystemExit("A worker process died (out of memory?). Re-run the same command to resume.")
        scanned += n_scanned
        matched += len(rows)
        parts_done += 1
        for row in rows:
            writer.writerow(row)
        outfile.flush()
        state_out.write(name + "\n")
        state_out.flush()
        print_progress(parts_done, total_parts, bytes_seen, total_bytes, scanned, matched, start)

    executor = ProcessPoolExecutor(max_workers=workers)
    outfile = None
    state_out = None
    try:
        # append only if resuming and the CSV from the previous run still exists
        append = resumed > 0 and os.path.isfile(args.output) and os.path.getsize(args.output) > 0
        outfile = open(args.output, "a" if append else "w", newline="", encoding=encoding)
        writer = csv.DictWriter(outfile, fieldnames=FIELDNAMES)
        if not append:
            writer.writeheader()
        state_out = open(state_path, "a" if resumed else "w", encoding="utf-8")
        if not resumed:
            state_out.write(f"# filters={fhash}\n")

        pending = deque()
        max_pending = workers * 3
        stream = part_stream()
        try:
            for name, size, data in stream:
                bytes_seen += size
                if data is None:
                    print_progress(parts_done, total_parts, bytes_seen, total_bytes,
                                   scanned, matched, start)
                    continue
                if args.max_parts and parts_submitted >= args.max_parts:
                    break
                while len(pending) >= max_pending:
                    consume(pending.popleft())
                pending.append(executor.submit(
                    filter_part, (name, data, resource_types, args.subject_filter)))
                parts_submitted += 1
            while pending:
                consume(pending.popleft())
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted; keeping the partial CSV and resume state.")
        except (tarfile.ReadError, EOFError) as exc:
            interrupted = True
            print(f"\nArchive ended unexpectedly ({exc}); the download may be incomplete.")
            print("Keeping the partial CSV and resume state; re-run the same command later to continue.")
        finally:
            stream.close()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        if outfile is not None:
            outfile.close()
        if state_out is not None:
            state_out.close()

    print()
    status = "Interrupted" if interrupted else "Done"
    print(f"{status}: scanned {scanned:,} records, matched {matched:,} -> {args.output}")
    print(f"Parts processed this run: {parts_done:,} | elapsed {fmt_duration(time.time() - start)}")
    if interrupted:
        print("Re-run the same command to resume where it stopped.")


if __name__ == "__main__":
    main()
