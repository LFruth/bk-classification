import json
import re
from pathlib import Path

FILE = Path(__file__).resolve().parent / "bk_vocab.json"


class Basisklassifikation:
    """Loads the Basisklassifikation vocabulary JSON and provides hierarchical access to concepts."""


    def __init__(self, path=FILE):
        # load the vocabulary and index items by key; top level = items without broader
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.items = {item["key"]: item for item in data["items"]}
        self.top_level = [k for k, item in self.items.items() if not item.get("broader")]
        self._desc_cache = {}
        missing = {c for item in self.items.values() for c in item.get("narrower", [])} - set(self.items)
        if missing:
            print(f"Warning: {len(missing)} narrower keys not found in items: {sorted(missing)[:10]}")

    def get_item(self, key):
        # return the full item dict for a key
        return self.items.get(key)

    def get_label(self, key):
        # return the primary label for a key
        item = self.items.get(key)
        return item["primaryValue"] if item else None

    def _brief(self, key):
        # build a lightweight key/label dict
        return {"key": key, "label": self.get_label(key)}

    def get_top_level(self):
        # return all first-level concepts
        return [self._brief(k) for k in sorted(self.top_level)]

    def get_children(self, key):
        # return the direct children of a concept
        item = self.items.get(key)
        if item is None:
            return []
        return [self._brief(c) for c in item.get("narrower", [])]

    def get_description(self, key):
        # build a descriptive sentence: label plus cleaned labels of direct children
        if key in self._desc_cache:
            return self._desc_cache[key]
        item = self.items.get(key)
        if item is None:
            self._desc_cache[key] = None
            return None
        label = item["primaryValue"]
        parts = []
        for c in item.get("narrower", []):
            child = self.items.get(c)
            if child is None:
                continue
            head = child["primaryValue"].split(":")[0].strip()
            if head in ("Allgemeines", "Sonstiges") or head == label or head == label + " allgemein":
                continue
            if head not in parts:
                parts.append(head)
        desc = f"{label}: {', '.join(parts)}" if parts else label
        self._desc_cache[key] = desc
        return desc

def resolve_base(vocab, key):
    """Return the level-2 main class a BK notation belongs to; top-level groups map to themselves."""
    if key not in vocab.items:
        if f"{key}.00" in vocab.items:
            key = f"{key}.00"
        else:
            return None
    current, prev = key, None
    while True:
        item = vocab.items.get(current)
        if item is None:
            return None
        nxt = item.get("broader") or []
        if not nxt:
            return prev if prev is not None else current
        prev, current = current, nxt[0]

def is_top_level_range(base):
    """Return True for range-like notations (e.g. '1-2') that carry no subject signal."""
    return bool(re.fullmatch(r"\d+-\d+", base)) or base == '0'

if __name__ == "__main__":
    bk = Basisklassifikation()
    print("Top level:")
    for entry in bk.get_top_level():
        print(f"  {entry['key']}  {bk.get_label(entry['key'])} {bk.get_description(entry['key'])}")
        for child in bk.get_children(entry['key']):
            print(f"    {child['key']}  {child['label']}")
            
    
