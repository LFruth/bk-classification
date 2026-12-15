# Shared model-input builder for training, registry eval, inspection, prediction and
# the decision-model comparison - one place so training and every inference path
# construct identical input text.

import random
import re

# Pure-numeric tokens (DDC fragments like '540' or '620') carry no topical signal.
_NUMERIC_TOKEN = re.compile(r"^\d+(\.\d+)*$")

# Default fraction of training rows whose subjects are randomly blanked: registry
# records (the deployment target) have no subject terms, so the model must not
# depend on them.
DEFAULT_SUBJECT_DROPOUT = 0.3


# Returns a CSV field as a clean string; NaN/None become "".
def _field(row, key) -> str:
    value = row.get(key)
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


# Returns the subject terms joined with ' | ', without numeric DDC fragments and duplicates.
def clean_subjects(subjects) -> str:
    terms = [p.strip() for p in str(subjects or "").split("|")]
    terms = [t for t in terms if t and not _NUMERIC_TOKEN.match(t)]
    return " | ".join(dict.fromkeys(terms))


# Builds the model input text 'title | subjects | description' from raw field values.
def build_text_parts(title: str, description: str, subjects: str = "") -> str:
    parts = [
        str(title or "").strip(),
        clean_subjects(subjects or ""),
        str(description or "").strip(),
    ]
    return " | ".join(p for p in parts if p)


# Builds the model input text from a CSV row/Series. Subjects go before the description
# so truncation cuts only the description. With subject_dropout > 0 and a seeded rng
# (training only) the subject part is randomly blanked per row.
def build_text(row, use_subjects: bool = True, subject_dropout: float = 0.0,
               rng: random.Random | None = None) -> str:
    title = _field(row, "titles")
    description = _field(row, "descriptions")
    subjects = clean_subjects(_field(row, "subjects")) if use_subjects else ""
    if rng is not None and rng.random() < subject_dropout:
        subjects = ""
    parts = [title, subjects, description]
    return " | ".join(p for p in parts if p)
