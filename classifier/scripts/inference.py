# Minimal standalone inference for the BK multi-label classifier on the Hugging Face Hub:
# loads the model with its tuned per-class thresholds and prints the predicted BK base
# classes with probabilities for a few hardcoded examples.
# Run:  python classifier/scripts/inference.py [--model lfruth/bk-xlm-roberta-classifier] [--top-k 5]

import argparse
import json
import logging
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("predict_bk")

DEFAULT_MODEL = "lfruth/bk-xlm-roberta-classifier"
MAX_LENGTH = 512  # keep in sync with training --max-length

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
        "Saxon Academy of Sciences and Humanities in Leipzig. \tZweisprachiges Wörterbuch",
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


# Builds the model input text 'title | description'
def build_text(title: str, description: str) -> str:
    parts = [str(title or "").strip(), str(description or "").strip()]
    return " | ".join(p for p in parts if p)


# Loads the tuned per-class thresholds from the model's thresholds.json; {} falls back to 0.5.
def load_thresholds(model_id: str) -> dict[str, float]:
    local_file = Path(model_id) / "thresholds.json"
    try:
        path = local_file if local_file.exists() else Path(hf_hub_download(model_id, "thresholds.json"))
    except Exception:
        logger.info("No thresholds.json for %s - using 0.5 for all classes", model_id)
        return {}
    with open(path, encoding="utf-8") as f:
        thresholds = json.load(f)
    logger.info("Loaded per-class thresholds from %s", path)
    return thresholds


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict BK base classes for a few example texts")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local model directory")
    ap.add_argument("--top-k", type=int, default=5, help="How many ranked predictions to print")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading model %s on %s", args.model, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()

    # Class set always comes from the trained model so it matches training exactly
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    thresholds = {label: 0.5 for label in id2label.values()}
    thresholds.update(load_thresholds(args.model))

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
            print(f"    {key:<8} p={p:.3f}")


if __name__ == "__main__":
    main()
