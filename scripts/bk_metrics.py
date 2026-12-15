# Shared metric definitions for BK label evaluation: multi-hot set metrics and
# ranking metrics (P@1/P@2 and primary-hit@k vs the primary gold label,
# set-based precision@k, recall@5/@10, MRR). Single source of
# truth so the random baseline and the registry eval are directly comparable.

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, jaccard_score, precision_score, recall_score


# Builds multi-hot gold and prediction matrices over the given ordered class list.
def build_multihot(gold_lists: list, pred_lists: list, classes: list):
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_true = np.zeros((len(gold_lists), len(classes)), dtype=np.int32)
    y_pred = np.zeros((len(gold_lists), len(classes)), dtype=np.int32)
    for i, (g, p) in enumerate(zip(gold_lists, pred_lists)):
        for k in g:
            y_true[i, cls_idx[k]] = 1
        for k in p:
            y_pred[i, cls_idx[k]] = 1
    return y_true, y_pred


# Computes scalar multi-label set metrics from multi-hot matrices. f1_macro_present
# averages only over classes with gold support, so small skewed eval subsets (e.g.
# the registry eval) are not flooded with structural zeros from absent classes.
def set_metrics(y_true, y_pred) -> dict:
    present = np.flatnonzero(y_true.sum(axis=0))
    return {
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro_present": float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)) if present.size else 0.0,
        "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "jaccard_samples": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
        "jaccard_macro": float(jaccard_score(y_true, y_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "exact_match": float(accuracy_score(y_true, y_pred)),
    }


# Computes ranking metrics from parallel per-row lists of gold keys and predicted
# keys in rank order; rows with an empty gold list are skipped. p_at_1/p_at_2 and
# primary_hit_at_k measure hits against the primary (first) gold label only
# (P@1: rank-1 equals it; primary_hit@k: it appears anywhere in the top-k) — strict
# ranking measures that ignore non-primary gold labels. precision_at_k counts every
# gold label found in the top-k divided by k, recall_at_k is the gold-set coverage
# of the top-k (ranked lists should contain at least k entries for these to be
# meaningful). MRR uses the first gold hit.
def ranking_metrics(gold_lists: list, ranked_lists: list) -> dict:
    p1 = p2 = hit5 = hit10 = rr = n = 0
    prec5 = prec10 = rec5 = rec10 = 0.0
    for gold, ranked in zip(gold_lists, ranked_lists):
        if not gold:
            continue
        n += 1
        gold_set = set(gold)
        if ranked and ranked[0] == gold[0]:
            p1 += 1
        if gold[0] in ranked[:2]:
            p2 += 1
        top5 = set(ranked[:5])
        top10 = set(ranked[:10])
        if gold[0] in top5:
            hit5 += 1
        if gold[0] in top10:
            hit10 += 1
        prec5 += len(gold_set & top5) / 5
        prec10 += len(gold_set & top10) / 10
        rec5 += len(gold_set & top5) / len(gold)
        rec10 += len(gold_set & top10) / len(gold)
        for rank, key in enumerate(ranked, start=1):
            if key in gold_set:
                rr += 1 / rank
                break
    if not n:
        return {}
    return {
        "p_at_1_primary": p1 / n,
        "p_at_2_primary": p2 / n,
        "primary_hit_at_5": hit5 / n,
        "primary_hit_at_10": hit10 / n,
        "precision_at_5": prec5 / n,
        "precision_at_10": prec10 / n,
        "recall_at_5": rec5 / n,
        "recall_at_10": rec10 / n,
        "mrr": rr / n,
    }
