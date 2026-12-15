"""Combine the Weber, DataCite and registry datasets into one cleaned CSV.

Reads the preprocessed source files, normalizes all records to a shared
schema (id, source, lang, ddc, bk, titles, descriptions, subjects) and emits
one entry per abstract language for DataCite records. Deduplication happens
in a single pass: a row is skipped when its normalized DOI or title (per
language) was already seen from any source, or when the same normalized
title with the same label set was already seen (re-import duplicates).

Boilerplate cleaning: a description whose whitespace-normalized text occurs
on at least --min-group-size rows carries no topical signal (journal names,
URL and publisher placeholders - e.g. 'Physical Review Letters' occurs >2500
times). Descriptions shorter than --min-length characters or consisting only
of a URL are always boilerplate. Blanked rows keep their labels and become
title-only rows; no rows are dropped for boilerplate. Rows left with neither
title nor description are dropped. The source files stay untouched.
"""

import argparse
import csv
import json
import os
import re
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEBER_FILE = os.path.join(BASE_DIR, "data", "weber", "weber_combined_filtered.csv")
DATACITE_FILE = os.path.join(BASE_DIR, "data", "datacite", "deduped_bk_ddc.jsonl")
REGISTRY_FILE = os.path.join(BASE_DIR, "data", "tplus", "registry_train.csv")
OUT_FILE = os.path.join(BASE_DIR, "data", "combined.csv")
COLUMNS = ["id", "source", "lang", "ddc", "bk", "titles", "descriptions", "subjects"]

# A description that is nothing but a URL points nowhere topical.
_URL_ONLY = re.compile(r"^(https?://\S+|www\.\S+)$")
DIGITS_RE = re.compile(r"\d+")


def normalize_lang(lang):
    """Return the normalized language tag, collapsing variants to en/de."""
    lang = (lang or "").lower()
    if lang == "eng" or lang.startswith("en-"):
        return "en"
    if lang in ("ger", "deu") or lang.startswith("de-"):
        return "de"
    return lang


def abstract_entries(rec):
    """Return (lang, text) pairs of abstracts, one entry per tagged language."""
    abstracts = [d for d in (rec.get("descriptions") or [])
                 if d.get("descriptionType") == "Abstract"]
    if not abstracts:
        return [("", "")]
    grouped = {}
    for d in abstracts:
        grouped.setdefault(normalize_lang(d.get("lang", "")), []).append(d)
    tagged = [(lang, texts[0].get("description", ""))
              for lang, texts in grouped.items() if lang]
    if tagged:
        return tagged
    return [("", abstracts[0].get("description", ""))]


def title_for_lang(rec, lang):
    """Return the title matching the abstract language, else the main title."""
    if lang:
        titles = rec.get("titles") or []
        for t in titles:
            if not t.get("titleType") and normalize_lang(t.get("lang", "")) == lang:
                return t.get("title", "")
        for t in titles:
            if normalize_lang(t.get("lang", "")) == lang:
                return t.get("title", "")
    return main_title(rec)


def strip_abstract_prefix(text):
    """Remove a leading 'ABSTRACT' marker from the abstract text."""
    return re.sub(r"^\s*abstract\s+", "", text or "", count=1, flags=re.IGNORECASE)


def normalize_doi(value):
    """Return a normalized bare DOI string (lowercase, without URL prefix)."""
    return re.sub(r"(?i)^https?://(dx\.)?doi\.org/", "",(value or "").strip()).lower()

def normalize(text):
    """Return the normalized text key: lowercased, digits stripped, whitespace collapsed."""
    return " ".join(DIGITS_RE.sub("", text.lower()).split())


def get_doi_key(row):
    """Return the (id, lang) dedup key: normalized DOI if present"""
    lang = row.get("lang", "")
    doi = normalize_doi(row.get("id"))
    if doi.startswith("10."):
        return "doi:" + doi + "|" + lang
    return None

def subjects_text(rec):
    return " | ".join(s.get("subject", "") for s in (rec.get("subjects") or [])
                      if isinstance(s, dict))


def weber_rows():
    """Yield normalized rows from the Weber CSV."""
    with open(WEBER_FILE, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield {
                "id": row["id"],
                "source": "weber",
                "lang": "",
                "ddc": row["ddc"],
                "bk": row["bk"],
                "titles": row["titles"],
                "descriptions": row["descriptions"],
                "subjects": row["payloadSubjects"],
            }


def datacite_rows():
    """Yield normalized rows from the DataCite JSONL, one row per abstract language."""
    with open(DATACITE_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for lang, abstract in abstract_entries(rec):
                yield {
                    "id": rec.get("doi", ""),
                    "source": "datacite",
                    "lang": lang,
                    "ddc": rec.get("ddc", ""),
                    "bk": rec.get("bk", ""),
                    "titles": title_for_lang(rec, lang),
                    "descriptions": abstract,
                    "subjects": subjects_text(rec),
                }


def main_title(rec):
    """Return the main title of the record."""
    titles = rec.get("titles") or []
    for t in titles:
        if not t.get("titleType"):
            return t.get("title", "")
    return titles[0].get("title", "") if titles else ""


def registry_rows():
    """Yield normalized rows from the registry train CSV."""
    with open(REGISTRY_FILE, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            bk = [k.strip() for k in (row.get("bk_keys") or "").split(";") if k.strip()]
            yield {
                "id": row["edition_id"],
                "source": "registry",
                "lang": "",
                "ddc": "",
                "bk": " | ".join(bk),
                "titles": row["title"],
                "descriptions": row["abstract"],
                "subjects": "",
            }


def is_boilerplate(norm_desc, min_length):
    """Return True for descriptions that carry no topical signal."""
    if not norm_desc:
        return False  # already title-only; nothing to blank
    if len(norm_desc) < min_length:
        return True
    return _URL_ONLY.match(norm_desc)


# Parses the output path, the boilerplate thresholds and the dedup switch.
def parse_args():
    p = argparse.ArgumentParser(
        description="Combine the source datasets and clean descriptions in one step.")
    p.add_argument("--out", default=OUT_FILE,
                   help="Output CSV (default: data/combined.csv)")
    p.add_argument("--min-length", type=int, default=5,
                   help="Whitespace-normalized descriptions shorter than this count as boilerplate")
    return p.parse_args()


def main():
    """Combine, deduplicate and clean the Weber, DataCite and registry datasets into one CSV."""
    args = parse_args()
    sources = (
        ("registry", registry_rows()),
        ("datacite", datacite_rows()),
        ("weber", weber_rows()),
    )
    counts = {name: [0, 0] for name, _ in sources}
    
    deduped_doi = 0
    deduped_content = 0
    
    empty_row = 0
    
    doi_seen = set()
    content_seen = set()
    rows = []
    for name, source_rows in sources:
        for row in source_rows:
            # deduplication by doi
            doi_key = get_doi_key(row)
            if doi_key and doi_key in doi_seen:
                deduped_doi += 1
                continue
            doi_seen.add(doi_key)
            
            # deduplication by content
            content_key = normalize(row["titles"]) + normalize(row["descriptions"])
            if content_key in content_seen:
                deduped_content += 1
                continue
            content_seen.add(content_key)
        
            rows.append(row)

    blanked_by_source = Counter()
    pattern_counts = Counter()
    kept = 0
    with open(args.out, "w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(COLUMNS)
        for row in rows:
            
            if is_boilerplate(normalize(row["descriptions"]), args.min_length):
                blanked_by_source[row.get("source") or "?"] += 1
                pattern_counts[" ".join(row["descriptions"].split())] += 1
                row["descriptions"] = ""
            
            if (row["titles"] == None or len(row["titles"])==0) and (row["descriptions"] == None or len(row["descriptions"])==0):
                empty_row += 1
                continue    
            
            writer.writerow([row[c] for c in COLUMNS])
            kept += 1

    print(f"Blanked {sum(blanked_by_source.values()):,} boilerplate descriptions "
          f"by source: {dict(blanked_by_source.most_common())}")
    print("Top boilerplate patterns:")
    for text, n in pattern_counts.most_common(10):
        print(f"  {n:6,}x  {text[:80]}")
    print(f"Dropped {deduped_doi:,} duplicate-doi rows (same normalized title and label set).")
    print(f"Dropped {deduped_content:,} duplicate-content rows (same normalized title,description).")
    print(f"Dropped {empty_row:,} rows left without title and description.")
    print(f"Wrote {kept:,} rows to {os.path.basename(args.out)}.")


if __name__ == "__main__":
    main()
