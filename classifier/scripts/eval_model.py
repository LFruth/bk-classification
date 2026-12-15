# Standalone multi-label evaluation of a trained BK classifier on a labelled CSV
# (data/registry_eval.csv by default, or e.g. a test split). Loads a trained model
# directory (default models/bk-xlm-roberta) and writes the report next to the model
# as <eval-file-stem>_results.json.
# Uses the per-class thresholds from training (thresholds.json) when available.
# Run manually:  python scripts/eval_model.py
# Also runs automatically at the end of train_bk_classifier.py (unless --skip-registry-eval).

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer


REPO_DIR = Path(__file__).resolve().parent.parent.parent

sys.path.insert(0, str(REPO_DIR))
from scripts.bk_metrics import ranking_metrics, set_metrics
from classifier.scripts.bk_parser import Basisklassifikation
from classifier.scripts.text_input import build_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_model")

DEFAULT_MODEL_DIR = REPO_DIR / "models" / "bk-xlm-roberta"
DEFAULT_EVAL_FILE = REPO_DIR / "data-pipeline" / "data" / "tplus" / "registry_eval.csv"


# Parses CLI arguments for model dir, eval data and inference settings.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained BK multi-label classifier on the registry eval set")
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory of the trained model")
    p.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE, help="CSV with labelled eval rows")
    p.add_argument("--out", type=Path, default=None,
                   help="Output JSON path (default: <model-dir>/<eval-file-stem>_results.json)")
    p.add_argument("--max-length", type=int, default=512, help="Max token length, same as training")
    p.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    p.add_argument("--allow-cpu", action="store_true", help="Permit CPU inference (slow)")
    p.add_argument("--no-subjects", action="store_true",
                   help="Ignore the subjects column when building the input text")
    return p.parse_args()


# Maps a BK code to its base class (second level, e.g. 44.00) by walking up the broader chain.
def to_base_class(code, items):
    code = str(code).strip()
    if code not in items:
        return None
    if code.endswith(".00"):
        return code
    current = code
    for _ in range(10):
        broader = items.get(current, {}).get("broader") or []
        if not broader:
            return None
        current = broader[0]
        if current.endswith(".00"):
            return current
    return None


# Loads the eval CSV, maps all BK codes per row to base-class keys and builds multi-hot targets.
def load_eval_data(eval_file: Path, items: dict, label2id: dict, use_subjects: bool = True) -> tuple[pd.DataFrame, np.ndarray, int, list]:
    # Read bk_column as strings: whole-file dtype inference (chunked or not) parses
    # numeric-looking values as floats ("49.00" -> 49.0) and those rows get dropped
    df = pd.read_csv(eval_file, low_memory=False, dtype={"bk_column": str})
    df["text"] = df.apply(lambda row: build_text(row, use_subjects=use_subjects), axis=1)
    # fillna: pandas 3 keeps NaN through astype(str), so empty bk_column fields would
    # otherwise reach the mapper as floats and crash the generator below
    df["base_keys"] = df["bk_column"].fillna("").astype(str).str.split("|").apply(
        lambda parts: list(dict.fromkeys(k for k in (to_base_class(p, items) for p in parts) if k))
    )
    df["primary"] = df["base_keys"].str[0]
    df["primary_idx"] = df["primary"].map(label2id)

    valid = (df["base_keys"].str.len() > 0) & (df["text"] != "") & df["primary_idx"].notna()
    dropped = int((~valid).sum())
    dropped_labels = sorted({
        k for keys in df.loc[~valid, "base_keys"] for k in keys if k not in label2id
    })
    df = df[valid].reset_index(drop=True)

    # Multi-hot targets over the model's class set
    y_true = np.zeros((len(df), len(label2id)), dtype=np.int32)
    for i, keys in enumerate(df["base_keys"]):
        for k in keys:
            if k in label2id:
                y_true[i, label2id[k]] = 1

    logger.info("Loaded %d rows (%d multi-label, %d dropped)", len(df), int((df["base_keys"].str.len() > 1).sum()), dropped)
    return df, y_true, dropped, dropped_labels


# Runs batched inference and returns sigmoid probabilities.
def predict_probs(model, tokenizer, texts, device, batch_size, max_length):
    probs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            logits = model(**encoded).logits
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.zeros((0, model.config.num_labels))


# Runs the full registry eval for an in-memory model and saves the report next to the
# model, or to out_path when given.
def run_registry_eval(model, tokenizer, model_dir: Path, eval_file: Path,
                      thresholds: np.ndarray | None = None, batch_size: int = 32,
                      max_length: int = 256, use_subjects: bool = True,
                      out_path: Path | None = None, log_label: str = "Registry eval") -> dict:
    device = next(model.parameters()).device

    # Class set always comes from the trained model so it matches training exactly
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

    # Human-readable names for the report
    bk = Basisklassifikation()
    display = {key: f"{key} {bk.get_label(key) or ''}".strip() for key in id2label.values()}

    # Per-class thresholds passed by the caller; otherwise from training; fall back to 0.5
    if thresholds is None:
        thresholds = np.full(len(id2label), 0.5)
        thresholds_file = Path(model_dir) / "thresholds.json"
        if thresholds_file.exists():
            with open(thresholds_file, encoding="utf-8") as f:
                saved = json.load(f)
            for key, t in saved.items():
                if key in label2id:
                    thresholds[label2id[key]] = float(t)
            logger.info("Loaded per-class thresholds from %s", thresholds_file)
        else:
            logger.info("No thresholds.json found - using 0.5 for all classes")

    df, y_true, n_dropped, dropped_labels = load_eval_data(Path(eval_file), bk.items, label2id, use_subjects)
    if dropped_labels:
        logger.warning("Labels not in model head: %s", dropped_labels)

    probs = predict_probs(model, tokenizer, df["text"].tolist(), device, batch_size, max_length)
    preds = (probs >= thresholds[None, :]).astype(np.int32)

    # Ranking metrics against all head classes ordered by probability
    ranked_keys = [[id2label[c] for c in np.argsort(-probs[i])] for i in range(len(probs))]
    rank = ranking_metrics(df["base_keys"].tolist(), ranked_keys)

    report = classification_report(
        y_true, preds, target_names=[display[id2label[i]] for i in range(len(id2label))],
        output_dict=True, zero_division=0,
    )
    metrics = set_metrics(y_true, preds)
    # ranking keys never collide with the set-metric keys, so merge everything
    if rank:
        metrics.update(rank)
    logger.info(
        "%s: f1_micro=%.4f f1_macro=%.4f f1_macro_present=%.4f P@1=%.4f P@2=%.4f recall@5=%.4f recall@10=%.4f MRR=%.4f hamming=%.4f",
        log_label, metrics["f1_micro"], metrics["f1_macro"], metrics["f1_macro_present"],
        metrics.get("precision_at_1_primary", 0.0), metrics.get("precision_at_2_primary", 0.0),
        metrics.get("recall_at_5", 0.0), metrics.get("recall_at_10", 0.0),
        metrics.get("mrr", 0.0), metrics["hamming_loss"],
    )

    # Per-row output: thresholded label set plus the top-3 ranked suggestions
    predictions = []
    for i in range(len(df)):
        order = np.argsort(-probs[i])[:3]
        predictions.append({
            "id": str(df["id"].iloc[i]),
            "true": [id2label[c] for c in np.where(y_true[i] == 1)[0]],
            "predicted": [id2label[c] for c in np.where(preds[i] == 1)[0]],
            "top3": [{"key": id2label[c], "label": display[id2label[c]], "prob": float(probs[i, c])} for c in order],
        })

    results = {
        "model_dir": str(model_dir),
        "eval_file": str(eval_file),
        "n_rows_used": len(df),
        "n_rows_dropped": n_dropped,
        "dropped_labels": dropped_labels,
        "thresholds_used": {id2label[i]: round(float(t), 2) for i, t in enumerate(thresholds)},
        "metrics": metrics,
        "classification_report": report,
        "predictions": predictions,
    }
    if out_path is None:
        out_path = Path(model_dir) / f"{Path(eval_file).stem}_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info("Saved results to %s", out_path)
    return results


def main() -> None:
    args = parse_args()

    if not args.model_dir.exists():
        sys.exit(f"Model directory not found: {args.model_dir}")
    if not args.eval_file.exists():
        sys.exit(f"Eval file not found: {args.eval_file}")
    if not torch.cuda.is_available():
        if not args.allow_cpu:
            sys.exit("CUDA not available. Run on a GPU machine or pass --allow-cpu.")
        logger.warning("Running inference on CPU - this will be slow.")
    else:
        logger.info("CUDA device: %s", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(args.model_dir))
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    run_registry_eval(model, tokenizer, args.model_dir, args.eval_file,
                      batch_size=args.batch_size, max_length=args.max_length,
                      use_subjects=not args.no_subjects, out_path=args.out)


if __name__ == "__main__":
    main()
