# bk-classification

Code and data pipeline for automatic subject classification of scholarly
publications into the German **Basisklassifikation (BK)**, evaluated at the level
of its 48 main classes (*Hauptklassen*). This repository accompanies the
workshop paper (TODO: LINK!).

Four systems are compared on the same evaluation sets, scored with the same
shared metrics:

| Directory | System |
|---|---|
| `classifier/` | Fine-tuned XLM-RoBERTa encoder, multi-label over all 48 BK main classes |
| `kev-classifier/` | LLM decision model (Kev, System One API): rank-then-verify questions over the BK classes |
| `sbb-bk/` | Pretrained SBB model [`bk-hauptklassen-omikuji`](https://huggingface.co/SBB/bk-hauptklassen-omikuji) via Annif |
| `random-classifier/` | Random baseline (lower reference) |

## Repository layout

| Path | Purpose |
|---|---|
| `data-pipeline/` | Dataset construction: combines the Weber, DataCite and registry sources, maps DDC notations to BK main classes, creates group-aware multi-label stratified train/val/test splits |
| `classifier/` | Training and evaluation of the fine-tuned encoder (`docker compose`, GPU/DDP) |
| `kev-classifier/` | Rank-then-verify decision-model client and evaluation harness |
| `sbb-bk/` | Evaluation of the pretrained Annif baseline (details in `sbb-bk/README.md`) |
| `random-classifier/` | Random baseline |
| `scripts/` | `bk_metrics.py` (shared metric definitions) and `make_results_table.py` (renders the paper's LaTeX results table) |
| `results/` | Final evaluation result JSONs per system |

## How it fits together

1. `data-pipeline/` builds the dataset and writes group-aware, multi-label
   stratified splits to `data-pipeline/data/splits/default/` (train / val /
   test) plus the registry evaluation set.
2. Each system produces ranked BK predictions for the same eval sets
   (test split and registry eval; title-only and title + descriptions +
   subjects input variants where applicable).
3. All predictions are scored with the shared metrics from
   `scripts/bk_metrics.py`: multi-label set metrics (micro/macro F1, Jaccard,
   exact match) and ranking metrics (P@1/P@2 against the primary gold label,
   recall@k, MRR).
4. `scripts/make_results_table.py` turns the result JSONs in `results/` into
   the LaTeX table used in the paper.

## Setup

The Python dependencies for the data pipeline, metrics, and evaluation are in
`requirements.txt`. The encoder is trained and evaluated with Docker Compose
(`docker compose up train` / `eval`), which mounts the data and model
directories from the host. The Annif baseline runs in its own pinned
container or a local Python 3.11 environment — see `sbb-bk/README.md`.
