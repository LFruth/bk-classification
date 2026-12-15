# Minimal inference demo for the BK multi-label classifier: loads a trained model
# (or the newest checkpoint-* while training is still running) and prints the
# predicted BK base classes with probabilities for a few hardcoded examples.
# Run:  python scripts/predict_bk.py [--model-dir models/bk-xlm-roberta] [--top-k 5]

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from classifier.scripts.bk_parser import Basisklassifikation
from classifier.scripts.text_input import build_text_parts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("predict_bk")

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = REPO_DIR / "models" / "19_bk-xlm-roberta"
MAX_LENGTH = 256  # keep in sync with training --max-length

# Example registry entries: (title, description)
EXAMPLES = [
    (
        "Gedichtkorpus Dickinson IV",
        'The poem "My life has stood a loaded gun" by Emily Dickinson serves as the corpus for an analysis '
        "of the difficulties of ambiguity that are assumed to be built in on purpose in this poem and of the "
        "linguistic analysis to determine plausible interpretations of the poem.",
    ),
    (
        "Historisches Korpus: Wissenschaft: Hygiene, Medizin",
        "Historisches Korpus: Wissenschaft: Hygiene, Medizin ist Teil des Deutschen Referenzkorpus DeReKo. "
        "Die Korpora geschriebener Gegenwartssprache des IDS bilden die weltweit größte linguistisch "
        "motivierte Sammlung elektronischer Korpora mit geschriebenen deutschsprachigen Texten aus der "
        "Gegenwart und der neueren Vergangenheit. Sie enthalten belletristische, wissenschaftliche und "
        "populärwissenschaftliche Texte, eine große Zahl von Zeitungstexten sowie eine breite Palette "
        "weiterer Textarten und werden kontinuierlich weiterentwickelt. Aktueller Stand: "
        "https://www.ids-mannheim.de/digspra/kl/projekte/korpora/archiv-1/ Abrufbar über KorAP: "
        "https://korap.ids-mannheim.de/ Abrufbar über Cosmas II: https://cosmas2.ids-mannheim.de/cosmas2-web/ "
        "Weitere Informationen: https://www.ids-mannheim.de/digspra/kl/projekte/korpora/",
    ),
    (
        "Lexikalisches und morphologisches Ndebele-Wörterbuch",
        "A dictionary for the Ndebele language, originally created by the CBOLD project. CBOLD (Comparative "
        "Bantu Online Dictionary) was started in 1994 by Larry Hyman and John Lowe to produce a lexicographic "
        "database to support and enhance the theoretical, descriptive, and historical linguistic study of the "
        "languages in the Bantu family. This dataset for Ndebele was converted from CSV to TEI Lex-0 by the "
        "Saxon Academy of Sciences and Humanities in Leipzig. 	Zweisprachiges Wörterbuch",
    ),
    (
        "Dickinson Electronic Archives",
        'Umfangreiches Textarchiv zu den Werken von Emily Dickinson und ihrer "Umgebung". Stark auf '
        'Kontextualisierung ausgerichtet: Mit Texten der "Dickinson Family", Texten zur Rezeption, Beiträgen '
        'aus der Forschung und dem Einsatz des Archivs in der Lehre. Die Recodierung und Präsentation der '
        'Texte ist vor allem auf den Text als physisches Objekt ausgerichtet, weniger auf den "logical '
        'lexical content". Als technischer Rahmen wird ein Content Management System zur Darstellung von '
        "TEI-XML benutzt. The site was relaunched in 2012. The first version is still available at "
        "http://archive.emilydickinson.org.    Moderne; Literaturwissenschaft; Kulturwissenschaft",
    ),
]


# Resolves the model directory; falls back to the newest checkpoint-* during training.
def resolve_model_dir(path: Path) -> Path:
    if (path / "config.json").exists():
        return path
    checkpoints = sorted(path.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[-1]))
    if not checkpoints:
        sys.exit(f"No config.json and no checkpoint-* under {path}")
    logger.info("Final model not saved yet - using latest checkpoint: %s", checkpoints[-1].name)
    return checkpoints[-1]


# Builds the model input text; must match build_text in the training script.
def build_text(title: str, description: str) -> str:
    return build_text_parts(title, description)


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict BK base classes for a few example texts")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Model or checkpoint directory")
    ap.add_argument("--top-k", type=int, default=5, help="How many ranked predictions to print")
    args = ap.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading model from %s on %s", model_dir, device)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device).eval()

    # Class set always comes from the trained model so it matches training exactly
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    # Per-class thresholds from training; fall back to 0.5 (checkpoints have none)
    thresholds = {key: 0.5 for key in id2label.values()}
    thresholds_file = model_dir / "thresholds.json"
    if thresholds_file.exists():
        with open(thresholds_file, encoding="utf-8") as f:
            thresholds.update(json.load(f))
        logger.info("Loaded per-class thresholds from %s", thresholds_file)
    else:
        logger.info("No thresholds.json found - using 0.5 for all classes")

    bk = Basisklassifikation()
    texts = [build_text(t, d) for t, d in EXAMPLES]

    with torch.no_grad():
        encoded = tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        probs = torch.sigmoid(model(**{k: v.to(device) for k, v in encoded.items()}).logits).cpu().numpy()

    for (title, _), row in zip(EXAMPLES, probs):
        ranked = sorted(((id2label[c], float(p)) for c, p in enumerate(row)), key=lambda x: -x[1])
        predicted = [k for k, p in ranked if p >= thresholds[k]]
        print(f"\nTitle: {title}")
        print(f"  Predicted: {', '.join(predicted) if predicted else '(none above threshold)'}")
        for key, p in ranked[: args.top_k]:
            print(f"    {key:<8} p={p:.3f}  {bk.get_label(key)}")


if __name__ == "__main__":
    main()
