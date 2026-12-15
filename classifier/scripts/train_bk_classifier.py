# Fine-tunes a HuggingFace encoder (default: xlm-roberta-base) for MULTI-LABEL
# classification of publications into Basisklassifikation (BK) base classes.
# Every row contributes ALL its BK codes (hierarchy-walked to base classes);
# single-label rows have exactly one positive in the multi-hot target.
# The predictable classes come from the BK vocabulary in data/bk_vocab.json via
# bk_parser.Basisklassification; training rows are read from data/trainingset.csv.
# Output: best checkpoint, label mapping, per-class thresholds and a test report
# with micro/macro-F1, Hamming loss and P@1/P@2 against the primary label.
# Eval reports (test split and registry eval) and the training summary are saved
# with the run id as filename prefix.

import argparse
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score, hamming_loss
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from classifier.scripts.bk_parser import Basisklassifikation
from classifier.scripts.eval_model import DEFAULT_EVAL_FILE, run_registry_eval
from classifier.scripts.text_input import DEFAULT_SUBJECT_DROPOUT, build_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_bk_classifier")

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS_DIR = REPO_DIR / "data-pipeline" / "data" / "splits" / "default"
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Cap for pos_weight to keep training stable for ultra-rare classes
POS_WEIGHT_CAP = 100.0

# Lower bound for tuned per-class thresholds: keeps data-starved classes from
# tuning their threshold to ~0 and over-predicting (micro-F1 collapse, cf. run 25)
DEFAULT_THRESHOLD_FLOOR = 0.1 


# Parses all CLI arguments with training-friendly defaults.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a BK multi-label classifier (HF encoder).")
    p.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR,
                   help="Directory containing train.csv, val.csv, test.csv")
    p.add_argument("--model-name", default="xlm-roberta-base", help="HF encoder checkpoint")
    p.add_argument("--run-id", type=str, required=True,
                   help="Run number; outputs go to models/<run>_bk-<model short name>")
    p.add_argument("--max-length", type=int, default=512, help="Max tokenizer sequence length")
    p.add_argument("--batch-size", type=int, default=16, help="Per-device train batch size")
    p.add_argument("--eval-batch-size", type=int, default=32, help="Per-device eval batch size")
    p.add_argument("--epochs", type=float, default=15.0, help="Number of training epochs")
    p.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=2, help="Early stopping patience (epochs)")
    p.add_argument("--min-class-count", type=int, default=0, help="Exclude rows whose primary class has fewer samples")
    p.add_argument("--exclude-empty-classes", action="store_true", help="Limit classes to those present in the data")
    p.add_argument("--no-subjects", action="store_true",
                   help="Do not use the subjects column in the input text")
    p.add_argument("--subject-dropout", type=float, default=0.5,
                   help="Fraction of training rows whose subjects are randomly blanked "
                        "(0 = keep subjects on every training row)")
    p.add_argument("--threshold-floor", type=float, default=DEFAULT_THRESHOLD_FLOOR,
                   help="Lower bound applied to the tuned per-class thresholds (0 = off)")
    p.add_argument("--slow-tokenizer", action="store_true",
                   help="Load the slow SentencePiece tokenizer instead of converting to fast "
                        "(needed for sentencepiece-only checkpoints like deberta-v3)")
    p.add_argument("--tokenizer-name", default=None,
                   help="Load the tokenizer from a local directory (pre-converted tokenizer.json) "
                        "instead of the model checkpoint; falls back to --model-name when unset")
    p.add_argument("--max-samples", type=int, default=0, help="Debug: cap dataset size (0 = all)")
    p.add_argument("--no-weighted-loss", action="store_true", help="Disable pos-weighted BCE loss (default: on)")
    p.add_argument("--loss", choices=["weighted_bce", "asl"], default="asl",
                   help="Training loss: pos-weighted BCE (default) or asymmetric focal loss")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto",
                   help="Mixed-precision mode; auto uses bf16 when the GPU supports it, "
                        "fp16 otherwise. Use fp32 for fragile checkpoints (mdeberta-v3)")
    p.add_argument("--asl-gamma-neg", type=float, default=2.0,
                   help="ASL focusing gamma for negatives (paper default 2, used with --loss asl)")
    p.add_argument("--asl-gamma-pos", type=float, default=0.0,
                   help="ASL focusing gamma for positives (paper default 0, used with --loss asl)")
    p.add_argument("--asl-margin", type=float, default=0.05,
                   help="ASL negative probability margin (paper default 0.05, used with --loss asl)")
    p.add_argument("--asl-class-weight", choices=["none", "inv_freq", "effective_number"], default="none",
                   help="Per-class weighting of the ASL positive term to rebalance rare classes "
                        "(inv_freq = balanced inverse frequency, effective_number = Cui et al. 2019)")
    p.add_argument("--asl-cb-beta", type=float, default=0.999,
                   help="Beta for --asl-class-weight effective_number (0.9 = mild, 0.999 = strong)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4, help="Dataloader workers")
    p.add_argument("--allow-cpu", action="store_true", help="Permit training without CUDA (slow)")
    p.add_argument("--registry-eval-file", type=Path, default=DEFAULT_EVAL_FILE,
                   help="CSV with labelled registry rows, evaluated after training (default: data/registry_eval.csv)")
    p.add_argument("--skip-registry-eval", action="store_true",
                   help="Skip the automatic registry eval run after training")
    p.add_argument("--skip-test-eval", action="store_true",
                   help="Skip the automatic test-set eval report after training")
    args = p.parse_args()
    # Output folder = models/<run>_bk-<model short name>, e.g. models/15_bk-xlm-roberta
    model_tag = args.model_name.split("/")[-1].removesuffix("-base")
    args.output_dir = MODELS_DIR / f"{args.run_id}_bk-{model_tag}"
    return args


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


# Loads one split CSV, builds the input text and maps all BK codes of a row to base-class keys.
def load_dataframe(csv_path: Path, items: dict, max_samples: int = 0,
                   use_subjects: bool = True, subject_dropout: float = 0.0,
                   rng: random.Random | None = None) -> pd.DataFrame:
    # Read bk_column as strings: whole-file dtype inference (chunked or not) parses
    # numeric-looking values as floats ("49.00" -> 49.0) and those rows get dropped
    df = pd.read_csv(csv_path, low_memory=False, dtype={"bk_column": str})
    df["text"] = df.apply(lambda row: build_text(row, use_subjects=use_subjects,
                                                 subject_dropout=subject_dropout, rng=rng), axis=1)
    # Keep every distinct base class of the row, in order of appearance; first one = primary.
    # fillna: pandas 3 keeps NaN through astype(str), so empty bk_column fields would
    # otherwise reach the mapper as floats and crash the generator below
    bk_raw = df["bk_column"].fillna("").astype(str)
    df["base_keys"] = bk_raw.str.split("|").apply(
        lambda parts: list(dict.fromkeys(k for k in (to_base_class(p, items) for p in parts) if k))
    )
    n_no_bk = int((df["base_keys"].str.len() == 0).sum())
    if n_no_bk:
        logger.warning("%s: dropping %d rows without mappable BK base classes", csv_path.name, n_no_bk)
    df = df[(df["base_keys"].str.len() > 0) & (df["text"] != "")].reset_index(drop=True)
    df["primary"] = df["base_keys"].str[0]

    if max_samples > 0:
        # Debug cap on the training split; random subsample so classes stay represented
        df = df.sample(n=min(max_samples, len(df)), random_state=42).reset_index(drop=True)

    n_multi = int((df["base_keys"].str.len() > 1).sum())
    logger.info("Loaded %d rows (%d multi-label) from %s", len(df), n_multi, csv_path)
    return df


# Collects all BK base classes (second level, e.g. 44.00) with label and description from the vocabulary.
def build_class_inventory(bk: Basisklassifikation) -> list:
    classes = []
    for group in bk.get_top_level():
        for child in bk.get_children(group["key"]):
            classes.append(
                {
                    "key": child["key"],
                    "label": child["label"],
                    "description": bk.get_description(child["key"]),
                }
            )
    return sorted(classes, key=lambda c: c["key"])


# Computes micro- and macro-F1 at threshold 0.5 for the Trainer.
def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    y_pred = (probs >= 0.5).astype(np.int32)
    return {
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# Extracts the per-step train loss and per-epoch eval metrics from the Trainer log history.
def collect_history(log_history: list) -> dict:
    train = [
        {"epoch": round(float(h["epoch"]), 3), "loss": round(float(h["loss"]), 6)}
        for h in log_history if "loss" in h
    ]
    evals = [
        {
            "epoch": round(float(h["epoch"]), 3),
            "eval_loss": round(float(h["eval_loss"]), 6),
            "eval_f1_micro": round(float(h["eval_f1_micro"]), 4),
            "eval_f1_macro": round(float(h["eval_f1_macro"]), 4),
        }
        for h in log_history if "eval_loss" in h
    ]
    return {"train": train, "eval": evals}


# Collator that pads inputs dynamically and casts the multi-hot labels to float32.
class MultiLabelCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        if "labels" in batch:
            batch["labels"] = batch["labels"].float()
        return batch


# Runs single-process batched inference in deterministic dataset order (independent of DDP samplers).
def predict_probs(model, ds: Dataset, collator, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
    probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k in ("input_ids", "attention_mask")}
            logits = model(**inputs).logits
            probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.zeros((0, 0), dtype=np.float32)


# Trainer that applies per-class pos_weight to the BCE loss (optional imbalance handling), or a
# fully custom loss function when one is provided (e.g. the asymmetric loss below).
class WeightedLossTrainer(Trainer):
    def __init__(self, pos_weight: torch.Tensor | None = None, loss_fn=None, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight = pos_weight
        self.loss_fn = loss_fn

    # Overrides the default loss with the custom loss (if set) or pos-weighted BCEWithLogitsLoss.
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        if not torch.isfinite(outputs.logits).all():
            # NaN/inf logits (poisoned batch or a numerical spike in fragile checkpoints)
            # must not reach loss/backward: nan_to_num zeroes the gradient at replaced
            # positions, so the batch contributes nothing while all DDP ranks stay in sync
            logger.warning("Non-finite logits in a training batch - sanitizing "
                           "(no gradient from the affected positions)")
            outputs.logits = torch.nan_to_num(outputs.logits, nan=0.0, posinf=30.0, neginf=-30.0)
        if self.loss_fn is not None:
            loss = self.loss_fn(outputs.logits, labels.float())
        elif self.pos_weight is not None:
            weight = self.pos_weight.to(outputs.logits.device) if self.pos_weight is not None else None
            loss = torch.nn.BCEWithLogitsLoss(pos_weight=weight)(outputs.logits, labels.float())
        else:
            loss = torch.nn.BCEWithLogitsLoss()(outputs.logits, labels.float())
        return (loss, outputs) if return_outputs else loss


# Per-class weights for the ASL positive term (class-frequency rebalancing on top of the
# pos/neg-focused ASL): inv_freq = sklearn-style balanced weights, effective_number =
# Cui et al. 2019 (CB loss) with beta controlling the strength. Positives only: weighting
# the negative term would amplify the over-suppression of rare-class negatives that the
# ASL margin already fights (Wu et al. 2020). Weights are mean-normalized and capped.
def compute_asl_class_weights(y_train: np.ndarray, mode: str, beta: float) -> np.ndarray:
    positives = np.maximum(y_train.sum(axis=0).astype(np.float64), 1.0)
    if mode == "inv_freq":
        weights = len(y_train) / (len(positives) * positives)
    elif mode == "effective_number":
        weights = (1.0 - beta) / (1.0 - np.power(beta, positives))
        weights = weights / weights.mean()
    else:
        raise ValueError(f"unknown ASL class-weight mode: {mode}")
    return np.minimum(weights, POS_WEIGHT_CAP).astype(np.float32)


# ASL from "Asymmetric Loss for Multi-Label Classification" (Ben-Baruch et al., 2021):
# positives get standard focal weighting, hard negatives are focused with gamma_neg, and
# negatives whose probability falls below the margin contribute nothing - built for the
# extreme negative dominance of multi-label data (paper defaults: gamma_neg=2, gamma_pos=0).
# An optional per-class weight rebalances the positive term for long-tailed class counts.
class AsymmetricLoss(torch.nn.Module):
    def __init__(self, gamma_neg: float = 2.0, gamma_pos: float = 0.0, margin: float = 0.05,
                 class_weight: torch.Tensor | None = None, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.margin = margin
        self.class_weight = class_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        weight = self.class_weight
        if weight is not None:
            weight = weight.to(device=logits.device, dtype=logits.dtype)
            pos_term = targets * weight * (1 - p).pow(self.gamma_pos) * torch.log(p.clamp(min=self.eps))
        else:
            pos_term = targets * (1 - p).pow(self.gamma_pos) * torch.log(p.clamp(min=self.eps))
        # Probability shifting: negatives below the margin contribute exactly zero
        p_shift = (p - self.margin).clamp(min=0)
        neg_term = (1 - targets) * p_shift.pow(self.gamma_neg) * torch.log((1 - p_shift).clamp(min=self.eps))
        return -(pos_term + neg_term).mean()


# Exact per-class F1-optimal thresholds (Lipton et al. 2014): the optimal threshold always
# sits at one of the observed class scores, so evaluate F1 for "predict the top-k rows" at
# every k (TP/FP/FN come from one cumulative sum) and keep the argmax per class.
def tune_thresholds(probs: np.ndarray, labels: np.ndarray, floor: float = 0.0) -> np.ndarray:
    thresholds = np.full(labels.shape[1], 0.5)
    for c in range(labels.shape[1]):
        y = labels[:, c].astype(bool)
        if not y.any():
            continue  # class absent from validation; keep the 0.5 default
        n_pos = float(y.sum())
        order = np.argsort(-probs[:, c], kind="stable")
        p_sorted = probs[order, c]
        tp = np.cumsum(y[order])  # tp when predicting the top-k rows
        k = np.arange(1, len(order) + 1)
        # only the end of each run of equal scores realizes a distinct thresholded set
        group_end = np.nonzero(np.diff(p_sorted))[0]
        ends = np.append(group_end, len(order) - 1)
        f1 = 2 * tp[ends] / np.maximum(ends + 1 + n_pos, 1e-12)
        best = int(np.argmax(f1))
        thresholds[c] = float(p_sorted[ends[best]])
    # Clamp after tuning: per-class F1 is flat near its optimum, so raising a too-low
    # threshold to the floor costs almost nothing while preventing over-prediction
    return np.maximum(thresholds, floor)


def main() -> None:
    args = parse_args()

    # Fail fast instead of writing into an existing run folder
    if args.output_dir.exists():
        sys.exit(f"Output directory already exists: {args.output_dir} - bump --run or delete the folder first")

    set_seed(args.seed)

    if not torch.cuda.is_available():
        if not args.allow_cpu:
            sys.exit("CUDA is not available. Run on a GPU machine or pass --allow-cpu for a smoke test.")
        logger.warning("Training on CPU - this will be very slow!")
    else:
        logger.info("CUDA device: %s", torch.cuda.get_device_name(0))

    bk = Basisklassifikation()
    split_names = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}
    use_subjects = not args.no_subjects
    # Subject dropout only on the train split; val/test/eval must stay deterministic
    df_train = load_dataframe(args.splits_dir / split_names["train"], bk.items, max_samples=args.max_samples,
                              use_subjects=use_subjects, subject_dropout=args.subject_dropout,
                              rng=random.Random(args.seed))
    df_val = load_dataframe(args.splits_dir / split_names["val"], bk.items, use_subjects=use_subjects)
    df_test = load_dataframe(args.splits_dir / split_names["test"], bk.items, use_subjects=use_subjects)
    class_inventory = build_class_inventory(bk)

    # Exclude rows whose primary class is ultra-rare in TRAIN (secondary labels stay in the multi-hot);
    # the same class set is removed from val/test so the label space stays consistent across splits
    counts = df_train["primary"].value_counts()
    rare = counts[counts < args.min_class_count]
    if len(rare):
        logger.info("Excluding %d rows of %d rare primary classes (< %d samples)",
                    int(rare.sum()), len(rare), args.min_class_count)
        keep = counts[counts >= args.min_class_count].index
        df_train = df_train[df_train["primary"].isin(keep)].reset_index(drop=True)
        df_val = df_val[df_val["primary"].isin(keep)].reset_index(drop=True)
        df_test = df_test[df_test["primary"].isin(keep)].reset_index(drop=True)

    # Predictable classes = all vocab base classes (default) or only those present in the data
    if args.exclude_empty_classes:
        present = set().union(*df_train["base_keys"])
        class_inventory = [c for c in class_inventory if c["key"] in present]
    logger.info("Predictable classes: %d (%d present in train)", len(class_inventory), df_train["primary"].nunique())
    logger.info("Top primary classes:\n%s", df_train["primary"].value_counts().head())

    label2id = {c["key"]: i for i, c in enumerate(class_inventory)}
    id2label = {i: c["key"] for i, c in enumerate(class_inventory)}

    # Multi-hot targets: one float vector of len(class_inventory) per row, per split
    def build_labels(df: pd.DataFrame) -> np.ndarray:
        Y = np.zeros((len(df), len(label2id)), dtype=np.float32)
        for i, keys in enumerate(df["base_keys"]):
            for k in keys:
                if k in label2id:
                    Y[i, label2id[k]] = 1.0
        return Y

    Y_train, Y_val, Y_test = build_labels(df_train), build_labels(df_val), build_labels(df_test)
    df_train["labels"] = list(Y_train)
    df_val["labels"] = list(Y_val)
    df_test["labels"] = list(Y_test)
    df_train["primary_idx"] = df_train["primary"].map(label2id)
    df_test["primary_idx"] = df_test["primary"].map(label2id)

    logger.info("Splits: train=%d val=%d test=%d", len(df_train), len(df_val), len(df_test))

    def make_dataset(df: pd.DataFrame) -> Dataset:
        return Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)

    train_ds, val_ds, test_ds = make_dataset(df_train), make_dataset(df_val), make_dataset(df_test)

    # use_fast=False avoids the native fast-tokenizer conversion, which crashes on
    # sentencepiece-only checkpoints (e.g. deberta-v3) in newer transformers versions
    # A pre-converted local tokenizer (tokenizer.json present) loads natively on any
    # transformers version and avoids the slow->fast conversion, which crashes on
    # sentencepiece-only checkpoints (e.g. deberta-v3) and ignores use_fast in v5
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name or args.model_name,
                                              use_fast=not args.slow_tokenizer)

    # Tokenize without padding; the collator pads dynamically per batch.
    def tokenize(batch):
        encoded = tokenizer(batch["text"], truncation=True, max_length=args.max_length)
        return {**encoded, "length": [len(ids) for ids in encoded["input_ids"]]}

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    test_ds = test_ds.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(class_inventory),
        id2label=id2label,
        label2id=label2id,
        problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
    )

    # A non-finite weight in the checkpoint (e.g. a bad safetensors PR conversion) poisons
    # training from step one - surface it here instead of losing days to NaN debugging
    n_bad = sum(int((~p.isfinite()).sum()) for p in model.parameters() if not p.isfinite().all())
    if n_bad:
        logger.warning("Loaded checkpoint contains %d non-finite parameter values - consider "
                       "re-downloading: rm -rf ~/.cache/huggingface/hub/models--%s*",
                       n_bad, args.model_name.replace("/", "--"))
    else:
        logger.info("Checkpoint weights checked: all finite")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    # --precision overrides the auto selection; fp32 disables both half-precision modes.
    # fp16 overflows with fragile checkpoints like mdeberta-v3: its layer_norm_eps of 1e-7
    # lets LayerNorm variances underflow, which explodes activations and logits
    use_bf16 = (args.precision == "bf16" or (args.precision == "auto" and use_bf16)) and args.precision != "fp32"
    use_fp16 = (args.precision == "fp16" or (args.precision == "auto" and use_fp16)) and args.precision != "fp32"

    # transformers 5.x dropped warmup_ratio; convert the ratio to warmup steps.
    # The trainer dataloader shards the data across DDP ranks, so the warmup must
    # divide by the world size - otherwise multi-GPU runs warm up ~4x too long
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * world_size))
    warmup_steps = int(steps_per_epoch * args.epochs * args.warmup_ratio)
    precision = "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32")
    logger.info("Precision: %s | world size: %d | steps/epoch: %d | warmup steps: %d",
                precision, world_size, steps_per_epoch, warmup_steps)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=100,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=torch.cuda.is_available(),
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        train_sampling_strategy="group_by_length",
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        report_to="none",
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=MultiLabelCollator(tokenizer),
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    use_weighted = args.loss == "weighted_bce" and not args.no_weighted_loss
    y_train = Y_train
    if args.loss == "asl":
        # ASL replaces the loss function entirely; per-class pos_weight is a BCE-only
        # mechanism, so it must NOT be applied on top of it.
        class_weight = None
        if args.asl_class_weight != "none":
            # Optional class-frequency rebalancing of the ASL positive term
            class_weight = torch.tensor(compute_asl_class_weights(
                y_train, args.asl_class_weight, args.asl_cb_beta))
            logger.info("Using ASL positive-term class weighting '%s' (min %.2f, max %.2f, beta %.3f)",
                        args.asl_class_weight, class_weight.min(), class_weight.max(), args.asl_cb_beta)
        trainer = WeightedLossTrainer(
            loss_fn=AsymmetricLoss(gamma_neg=args.asl_gamma_neg,
                                   gamma_pos=args.asl_gamma_pos,
                                   margin=args.asl_margin,
                                   class_weight=class_weight),
            **trainer_kwargs
        )
        logger.info("Using asymmetric focal loss (gamma_neg=%.2f, gamma_pos=%.2f, margin=%.2f)",
                    args.asl_gamma_neg, args.asl_gamma_pos, args.asl_margin)
    elif use_weighted:
        # pos_weight = negatives / positives per class (balanced), capped for stability
        positives = y_train.sum(axis=0)
        negatives = len(y_train) - positives
        pos_weight = np.minimum(negatives / np.maximum(positives, 1.0), POS_WEIGHT_CAP).astype(np.float32)
        logger.info("Using pos-weighted BCE loss (min %.2f, max %.2f, cap %.0f)",
                    pos_weight.min(), pos_weight.max(), POS_WEIGHT_CAP)
        trainer = WeightedLossTrainer(pos_weight=torch.tensor(pos_weight), **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    trainer.train()
    history = collect_history(trainer.state.log_history)

    # Post-training evaluation on the main process only, with deterministic dataset order
    # (trainer.predict would return length-grouped order under DDP and break row alignment).
    if not trainer.accelerator.is_main_process:
        return

    val_probs = predict_probs(trainer.model, val_ds, MultiLabelCollator(tokenizer), args.eval_batch_size)
    test_probs = predict_probs(trainer.model, test_ds, MultiLabelCollator(tokenizer), args.eval_batch_size)
    y_val = Y_val
    y_test = Y_test

    thresholds = tune_thresholds(val_probs, y_val, floor=args.threshold_floor)
    preds_05 = (test_probs >= 0.5).astype(np.int32)
    preds_tuned = (test_probs >= thresholds[None, :]).astype(np.int32)

    # P@1/P@2 of the primary label (first BK code) against the ranked predictions
    primary_idx = df_test["primary_idx"].to_numpy()
    top1 = np.argmax(test_probs, axis=1)
    top2 = np.argsort(-test_probs, axis=1)[:, :2]
    p_at_1 = float((top1 == primary_idx).mean())
    p_at_2 = float((primary_idx[:, None] == top2).any(axis=1).mean())

    target_names = [f"{c['key']} {c['label']}" for c in class_inventory]
    report = classification_report(
        y_test, preds_tuned, target_names=target_names, output_dict=True, zero_division=0
    )
    metrics_05 = {
        "f1_micro": f1_score(y_test, preds_05, average="micro", zero_division=0),
        "f1_macro": f1_score(y_test, preds_05, average="macro", zero_division=0),
    }
    metrics_tuned = {
        "f1_micro": f1_score(y_test, preds_tuned, average="micro", zero_division=0),
        "f1_macro": f1_score(y_test, preds_tuned, average="macro", zero_division=0),
    }
    logger.info(
        "Test @0.5: f1_micro=%.4f f1_macro=%.4f | tuned: f1_micro=%.4f f1_macro=%.4f | P@1=%.4f P@2=%.4f hamming=%.4f",
        metrics_05["f1_micro"], metrics_05["f1_macro"],
        metrics_tuned["f1_micro"], metrics_tuned["f1_macro"],
        p_at_1, p_at_2, hamming_loss(y_test, preds_tuned),
    )

    # Per-source test metrics so weakly contributing sources stay visible
    per_source = {}
    if "source" in df_test.columns:
        src_values = df_test["source"].fillna("unknown").astype(str).to_numpy()
        for src in sorted(set(src_values)):
            mask = src_values == src
            per_source[src] = {
                "n_rows": int(mask.sum()),
                "f1_micro_tuned": f1_score(y_test[mask], preds_tuned[mask], average="micro", zero_division=0),
                "f1_macro_tuned": f1_score(y_test[mask], preds_tuned[mask], average="macro", zero_division=0),
                "precision_at_1_primary": float((top1[mask] == primary_idx[mask]).mean()),
            }
        logger.info("Per-source test metrics (tuned thresholds):")
        for src, m in per_source.items():
            logger.info("  %-14s n=%-8d f1_micro=%.4f f1_macro=%.4f P@1=%.4f",
                        src, m["n_rows"], m["f1_micro_tuned"], m["f1_macro_tuned"],
                        m["precision_at_1_primary"])
    else:
        logger.warning("No 'source' column in the test split - per-source metrics skipped")

    if trainer.accelerator.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(args.output_dir))
        tokenizer.save_pretrained(str(args.output_dir))
        with open(args.output_dir / "thresholds.json", "w", encoding="utf-8") as f:
            json.dump({id2label[i]: round(float(t), 2) for i, t in enumerate(thresholds)}, f, indent=2)

        summary = {
            "run": args.run_id,
            "model_name": args.model_name,
            "tokenizer_name": args.tokenizer_name or args.model_name,
            "loss": args.loss,
            "problem_type": "multi_label_classification",
            "num_classes": len(class_inventory),
            "train_size": int(len(df_train)),
            "val_size": int(len(df_val)),
            "test_size": int(len(df_test)),
            "multi_label_rows": int((df_train["base_keys"].str.len() > 1).sum()),
            "max_length": args.max_length,
            "use_subjects": not args.no_subjects,
            "subject_dropout": args.subject_dropout,
            "threshold_floor": args.threshold_floor,
            "weighted_loss": use_weighted,
            "asl_class_weight": args.asl_class_weight,
            "asl_cb_beta": args.asl_cb_beta,
            "history": history,
            "label2id": label2id,
            "classes": [
                {**c, "train_samples": int(y_train[:, i].sum())} for i, c in enumerate(class_inventory)
            ],
            "thresholds": {id2label[i]: round(float(t), 2) for i, t in enumerate(thresholds)},
            "test_metrics": {
                "f1_micro_at_0.5": metrics_05["f1_micro"],
                "f1_macro_at_0.5": metrics_05["f1_macro"],
                "f1_micro_tuned": metrics_tuned["f1_micro"],
                "f1_macro_tuned": metrics_tuned["f1_macro"],
                "hamming_loss": float(hamming_loss(y_test, preds_tuned)),
                "exact_match": float(accuracy_score(y_test, preds_tuned)),
                "precision_at_1_primary": p_at_1,
                "precision_at_2_primary": p_at_2,
                "per_source": per_source,
            },
            "classification_report": report,
        }
        with open(args.output_dir / f"{args.run_id}_training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("Saved model, thresholds and report to %s", args.output_dir)

        # Full test-set eval report (same eval path as eval_model.py)
        if args.skip_test_eval:
            logger.info("Skipping test eval (--skip-test-eval)")
        else:
            run_registry_eval(trainer.model, tokenizer, args.output_dir,
                              args.splits_dir / "test.csv", thresholds=thresholds,
                              batch_size=args.eval_batch_size, max_length=args.max_length,
                              use_subjects=not args.no_subjects,
                              out_path=args.output_dir / f"{args.run_id}_test_results.json")

        # Registry eval on the trained model, report saved next to it
        if args.skip_registry_eval:
            logger.info("Skipping registry eval (--skip-registry-eval)")
        elif not args.registry_eval_file.exists():
            logger.warning("Registry eval file not found: %s - skipping registry eval", args.registry_eval_file)
        else:
            run_registry_eval(trainer.model, tokenizer, args.output_dir,
                              args.registry_eval_file, thresholds=thresholds,
                              batch_size=args.eval_batch_size, max_length=args.max_length,
                              use_subjects=not args.no_subjects,
                              out_path=args.output_dir / f"{args.run_id}_registry_eval_results.json")


if __name__ == "__main__":
    main()
