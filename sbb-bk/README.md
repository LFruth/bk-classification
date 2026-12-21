# Evaluating `bk-hauptklassen-omikuji` with Annif

Evaluates the pretrained SBB model
[`bk-hauptklassen-omikuji`](https://huggingface.co/SBB/bk-hauptklassen-omikuji) 
(BK *Hauptklassen*, 48 classes) on the two local evaluation sets, in two input
variants: **title only** and **title + descriptions + subjects**. The gold
standard is the `bk_column` column of the CSVs, which already contains the BK
Hauptklasse notation(s) per document (e.g. `50.00` or `44.00 | 54.00`).

## Prerequisits
Download the model from https://huggingface.co/SBB/bk-hauptklassen-omikuji and place it in the `model` folder.

## How it works

1. `prepare_eval_tsv.py` converts a dataset CSV into the Annif document format,
   one line per document: `<text><TAB><gold-uri>[<TAB><gold-uri>...]`
   - text = CSV columns given via `--text-columns` (default `titles`; use
     `titles,descriptions,subjects` for the full-text variant), joined by
     spaces and stripped of tabs/newlines
   - gold = `bk_column` notations mapped to Hauptklasse URI(s) by cutting the
     notation at the first dot: `50.00` -> `https://uri.gbv.de/terminology/bk/50`
   - gold values not present in the model vocabulary abort the conversion
2. Annif runs either in Docker (no local installation needed; steps below) or
   from a local Python venv (see next section). The version is pinned to
   **`quay.io/natlibfi/annif:1.1.0` / `annif==1.1.0`**, the version required by
   the model card. Do not use `latest` (1.4.x): it loads the pickled vectorizer
   with a newer scikit-learn and produces different, worse scores (verified:
   F1 0.266 vs 0.296 on registry_eval).

## Prerequisites

- Docker Desktop running, plus `docker pull quay.io/natlibfi/annif:1.1.0`
  (Docker path, used in the steps below), **or** a local Python install — see
  [Local Python (no Docker)](#local-python-no-docker).

## Local Python (no Docker)

Runs annif directly with Python — no Docker needed. Requires Python 3.11
(annif 1.1.0 supports 3.9–3.12; do **not** reuse the repo's main `.venv`,
which is Python 3.14):

```powershell
# one-time setup (from the annif folder)
py -3.11 -m venv .venv-annif
.venv-annif\Scripts\python.exe -m pip install "annif[omikuji]==1.1.0"

# expose the model where annif expects it (junction, no copy; Docker unaffected)
New-Item -ItemType Junction -Path data\projects\bk-main -Target bk-hauptklassen-omikuji
```

The vocabulary at `data/vocabs/bk-main/` is already present, so nothing else to
load. Then all annif commands work directly from the `annif` folder:

```powershell
.venv-annif\Scripts\annif.exe list-projects
.venv-annif\Scripts\annif.exe eval bk-main data/registry_eval_title-only.tsv --limit 2 --threshold 0.05
.venv-annif\Scripts\annif.exe eval bk-main data/test_title-descr-subjects.tsv --limit 2 --threshold 0.05
```

For the shared metrics, run `predict_annif.py` with explicit local paths:

```powershell
.venv-annif\Scripts\python.exe predict_annif.py data/test.csv data/annif_preds_test_tds.jsonl `
  --text-columns titles,descriptions,subjects --projects-config projects.cfg --datadir data
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_test_tds.jsonl data/test.csv --json data/eval_annif_test_tds.json
```

The venv pins scikit-learn 1.4.2 / numpy 1.26.4 (annif 1.1.0 dependencies),
matching the pickled vectorizer exactly — verified to reproduce the Docker
results bit-for-bit (registry_eval title-only: P@1 0.2900, MRR 0.4267, F1 micro
0.3083, identical to the Docker JSON).

## Files

| Path | Purpose |
|---|---|
| `projects.cfg` | Annif project config; `bk-main` = Hauptklassen model (used here), `bk` = full BK (no model in this folder) |
| `bk-hauptklassen-omikuji/` | Pretrained model (`omikuji-model/`, `vectorizer/`) + vocabulary `bk_hauptklassen.tsv` |
| `data/test.csv`, `data/registry_eval.csv` | Evaluation sets; gold Hauptklassen in `bk_column` |
| `prepare_eval_tsv.py` | CSV to Annif-TSV converter (`--text-columns` selects the input columns) |
| `predict_annif.py` | Batch-predicts ranked Hauptklassen for a dataset CSV (runs inside the container) |
| `eval_annif_shared.py` | Evaluates predictions with the shared metric definitions from `../scripts/bk_metrics.py` |
| `tune_annif.py` | Grid-searches inference limit/threshold on a labelled validation CSV |
| `regenerate_tuned_results.py` | Applies a tuned cutoff to evaluation predictions and writes compatible result JSON |
| `test_tune_annif.py` | Synthetic checks for cutoff, metric, and repeated-ID handling |
| `data/*_title-only.tsv`, `data/*_title-descr-subjects.tsv` | Generated Annif input files (title-only / full-text variants) |
| `data/annif_preds_*.jsonl` | Ranked predictions per document (created by `predict_annif.py`) |
| `data/eval_annif_*.json` | Full metric results (created by `eval_annif_shared.py --json`) |
| `data/vocabs/bk-main/` | Vocabulary loaded into Annif (created in step 2) |

## Steps (PowerShell, Docker path)

Equivalent local-Python commands are in the section above; the `-v` mount of
`bk-hauptklassen-omikuji` can also be dropped once the junction exists.

```powershell
$ANNIF_DIR = "C:\Users\ba3ev2\Local Folders\My Local Files\repos\T+ subject classification\annif"
$IMG = "quay.io/natlibfi/annif:1.1.0"
Set-Location $ANNIF_DIR

# 1. Convert CSVs to Annif TSV (title + gold Hauptklasse URIs)
python prepare_eval_tsv.py data/registry_eval.csv data/registry_eval_title-only.tsv
python prepare_eval_tsv.py data/test.csv data/test_title-only.tsv

# 1b. Full-text variant: title + descriptions + subjects as input
python prepare_eval_tsv.py data/registry_eval.csv data/registry_eval_title-descr-subjects.tsv `
  --text-columns titles,descriptions,subjects
python prepare_eval_tsv.py data/test.csv data/test_title-descr-subjects.tsv `
  --text-columns titles,descriptions,subjects

# 2. Load the vocabulary (one-time; writes data/vocabs/bk-main/)
docker run --rm -v "${ANNIF_DIR}:/annif-projects" $IMG `
  annif load-vocab --language de bk-main bk-hauptklassen-omikuji/bk_hauptklassen.tsv

# 3. Evaluate on registry_eval (231 docs)
docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG annif eval bk-main data/registry_eval_title-only.tsv --limit 2 --threshold 0.05

# 4. Evaluate on test.csv (13,215 docs)
docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG annif eval bk-main data/test_title-only.tsv --limit 2 --threshold 0.05
```

On Linux/macOS use the same commands with `"$ANNIF_DIR"` instead of
`"${ANNIF_DIR}"` and `/` instead of `\` in path joins.

Notes:

- The second `-v` mount places the pretrained model where Annif expects it
  (`data/projects/bk-main/`); nothing is copied.
- `data/projects/bk` must exist (an empty folder is enough): Annif tries to
  create a data dir for the unused `bk` project and cannot create it inside the
  Docker mount. It is pre-created in this repo; recreate it if you delete `data/`.
- `--limit 2 --threshold 0.05` is the setting used in the model card. Omit both
  flags to get the unfocused metrics (F1@5, NDCG@5, Precision@1/3/5); with the
  flags set, F1@5 equals F1 because at most 2 suggestions are returned.

## Shared-metrics evaluation (`bk_metrics`)

`annif eval` reports its own metrics. To evaluate with the **shared metric
definitions** from `../scripts/bk_metrics.py` (the same ones used for the random
baseline and the registry eval), generate ranked predictions first, then score
them locally:

```powershell
# 1. Ranked predictions for all 48 Hauptklassen (runs inside the container,
#    one model load for the whole dataset; writes JSONL)
docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG python predict_annif.py data/registry_eval.csv data/annif_preds_registry_eval.jsonl

docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG python predict_annif.py data/test.csv data/annif_preds_test.jsonl

# 1b. Full-text variant (title + descriptions + subjects)
docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG python predict_annif.py data/registry_eval.csv data/annif_preds_registry_eval_tds.jsonl `
  --text-columns titles,descriptions,subjects

docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG python predict_annif.py data/test.csv data/annif_preds_test_tds.jsonl `
  --text-columns titles,descriptions,subjects

# 2. Score with the shared metrics (needs numpy + scikit-learn, e.g. the repo venv);
#    --json writes all metrics with full precision
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_registry_eval.jsonl data/registry_eval.csv --json data/eval_annif_registry_eval.json
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_test.jsonl data/test.csv --json data/eval_annif_test.json

# Full-text variant
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_registry_eval_tds.jsonl data/registry_eval.csv --json data/eval_annif_registry_eval_tds.json
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_test_tds.jsonl data/test.csv --json data/eval_annif_test_tds.json

# Threshold operating point (e.g. to match a score-thresholded baseline); overrides --pred-k
..\.venv\Scripts\python.exe eval_annif_shared.py data/annif_preds_test_t.jsonl data/test.csv --pred-threshold 0.5 --json data/eval_annif_test_t_thr0.5.json
```

`eval_annif_shared.py` reports:

- **Ranking metrics** over the full ranked list: `p_at_1_primary` / `p_at_2_primary`
  (strict: rank-1/-2 must equal the *primary* gold label), `primary_hit_at_5/10`,
  set-based `precision_at_5/10`, `recall_at_5/10`, `mrr`.
- **Set metrics** for top-k predictions as multi-label output (default k = 1, 2, 3, 5,
  override with `--pred-k`): micro/macro F1 (plus `f1_macro_present`, which averages
  only over classes with gold support), precision/recall, Jaccard, Hamming loss,
  exact match.
- **Threshold operating point** instead of top-k: `--pred-threshold 0.5` predicts
  every class with score >= 0.5 (comparable with classifiers that threshold their
  scores, e.g. `eval_st_level1.py --threshold 0.5`). The JSON then stores the block
  under `threshold_<value>` and `ranking` metrics are unchanged (they use ranks,
  not the cutoff). Verified to reproduce `annif eval --threshold 0.05` exactly.

Gold keys are the Hauptklasse numbers from `bk_column` (`50.00` -> `50`); prediction
keys come from the model vocabulary, so both live in the same 48-class space.

## Validation parameter tuning

`tune_annif.py` selects the Annif inference `limit` and score `threshold` on a
labelled validation CSV without retraining the model. It uses the shared metrics
from `../scripts/bk_metrics.py` and selects the highest **macro-F1 over the full
model vocabulary** (`f1_macro`). Micro-F1, then lower limit and lower threshold,
break ties. `f1_macro_present` is also reported for datasets that do not contain
all classes.

Generate one full ranked prediction file first. Use the maximum limit and a zero
threshold here; the tuner applies every candidate cutoff to this file afterward.
For example, from the repository root with a Python environment containing
`annif[omikuji]==1.1.0` and its compatible NumPy/scikit-learn versions:

```powershell
$ANNIF_PYTHON = "C:\path\to\.venv-annif\Scripts\python.exe"

& $ANNIF_PYTHON sbb-bk/predict_annif.py `
  data-pipeline/data/splits/default/val.csv `
  sbb-bk/data/preds_val_tds.jsonl `
  --text-columns titles,descriptions,subjects `
  --projects-config sbb-bk/projects.cfg `
  --datadir sbb-bk/data `
  --limit 48 --threshold 0

& $ANNIF_PYTHON sbb-bk/tune_annif.py `
  sbb-bk/data/preds_val_tds.jsonl `
  data-pipeline/data/splits/default/val.csv `
  --vocab sbb-bk/data/projects/bk-main/bk_hauptklassen.tsv `
  --json sbb-bk/data/tuning_val_tds.json
```

The default grid is `limit = 1,2,3,5,10,48` and
`threshold = 0,0.01,0.05,0.1,0.2,0.5`; override these with `--limits` and
`--thresholds`. For each pair, predictions with `score >= threshold` are retained
and then truncated to the top `limit` ranks. The output JSON contains all trials,
full-list ranking metrics, and the selected configuration under `best`.

The validation CSV is optional as a positional argument and defaults to
`data-pipeline/data/splits/default/val.csv`. Use a different prediction file and
CSV to tune another input variant, such as title-only. Do not use `test.csv` for
this selection step. Repeated document IDs are matched to repeated JSONL records
in occurrence order, which is the order emitted by `predict_annif.py`.

For both input variants and the default grid, the 2026-12-21 runs on all 10,239
validation rows selected:

| Input | Limit | Threshold | Macro-F1 | Micro-F1 | Macro-F1 (present classes) | Empty predictions |
|---|---:|---:|---:|---:|---:|---:|
| Title only | 5 | 0.2 | 0.298017 | 0.519300 | 0.317885 | 1,524 |
| Title + descriptions + subjects | 3 | 0.2 | 0.332770 | 0.560447 | 0.354954 | 733 |

The complete 36-trial results are saved in `data/tuning_val_t.json` and
`data/tuning_val_tds.json`; the corresponding ranked predictions are in
`data/preds_val_t.jsonl` and `data/preds_val_tds.jsonl`.

### Regenerating evaluation results

`regenerate_tuned_results.py` reads the best pair from a tuning JSON and applies
it to an existing full-ranked prediction file. It preserves the full-list ranking
metrics and top-k blocks, and adds the selected operating point as
`set_metrics.tuned` plus its parameters under `tuned`. For example:

```powershell
& $ANNIF_PYTHON sbb-bk/regenerate_tuned_results.py `
  sbb-bk/data/tuning_val_t.json `
  sbb-bk/data/preds_test_t.jsonl `
  data-pipeline/data/splits/default/test.csv `
  sbb-bk/data/results_test_t.json `
  --copy-to results/sbb-bk/sbb-bk_results_test_t.json
```

Use `tuning_val_tds.json` and `preds_test_tds.jsonl` for full text, and the
`preds_registry_*.jsonl` files with `data-pipeline/data/tplus/registry_eval.csv`
for the registry evaluation. `scripts/make_results_table.py` prefers the tuned
block when present and falls back to top-1 for older result files.

Run the synthetic checks with:

```powershell
python sbb-bk/test_tune_annif.py
```

## Try the model on a single title

```powershell
docker run --rm -v "${ANNIF_DIR}:/annif-projects" `
  -v "${ANNIF_DIR}\bk-hauptklassen-omikuji:/annif-projects/data/projects/bk-main" `
  $IMG annif suggest bk-main "Maschinelle Übersetzung und die Zukunft der Sprachtechnologie"
```

The tables below retain the original top-k evaluation results for comparison.
The regenerated JSON files additionally contain the tuned operating points used
by `scripts/make_results_table.py`.

## Results (Annif 1.1.0)

### Input: title only (2026-12-03)

#### `annif eval`, with `--limit 2 --threshold 0.05` (model-card setting)

| Metric | registry_eval (231 docs) | test.csv (13,215 docs) |
|---|---|---|
| Precision (doc avg) | 0.2468 | 0.4048 |
| Recall (doc avg) | 0.3961 | 0.5958 |
| F1 (doc avg) | 0.2958 | 0.4659 |
| F1 (micro) | 0.3135 | 0.4744 |
| Precision@1 | 0.3160 | 0.5215 |
| NDCG | 0.3644 | 0.5660 |

### Without limit/threshold (model returns all suggestions above score 0)

| Metric | registry_eval | test.csv |
|---|---|---|
| F1@5 | 0.2094 | 0.2518 |
| NDCG@5 | 0.4425 | 0.6170 |
| Precision@1 | 0.3160 | 0.5216 |

Interpretation:

- `registry_eval` is much harder for the model: titles are short (often only
  place names, e.g. "Digitale Edition Krakow, ReMO") and the gold frequently
  lists two or more Hauptklassen.
- 988 of the 13,215 `test.csv` documents have an empty title; they receive no
  suggestions and count as misses in this title-only setup.
- The model card reports F1 0.6945 / NDCG 0.7475 on its own K10plus test split
  (same settings, German catalogue data). Both local sets are out-of-domain for
  the model and correspondingly harder.

### Shared metrics (`bk_metrics`, full ranked lists)

Ranking metrics (strict primary-label measures; `annif eval` numbers above are
lenient, i.e. any gold label counts):

| Metric | registry_eval | test.csv |
|---|---|---|
| P@1 (primary) | 0.2900 | 0.4880 |
| P@2 (primary) | 0.4026 | 0.6030 |
| primary-hit@5 | 0.5671 | 0.7025 |
| primary-hit@10 | 0.6537 | 0.7548 |
| precision@5 | 0.1307 | 0.1560 |
| precision@10 | 0.0749 | 0.0840 |
| recall@5 | 0.5649 | 0.7006 |
| recall@10 | 0.6558 | 0.7530 |
| MRR | 0.4267 | 0.6073 |

Set metrics (top-k predictions as multi-label output; F1 micro peaks at k=1 on
test.csv and at k=2 on registry_eval — run `eval_annif_shared.py` with
`--pred-k` for other cutoffs):

| Metric | registry_eval (top-1 / top-2) | test.csv (top-1 / top-2) |
|---|---|---|
| F1 micro | 0.3083 / 0.3110 | 0.5137 / 0.4479 |
| F1 macro | 0.0987 / 0.1059 | 0.4178 / 0.3376 |
| F1 macro (present classes) | 0.2786 / 0.2989 | 0.4178 / 0.3376 |
| Jaccard (samples) | 0.2771 / 0.2294 | 0.4845 / 0.3208 |
| Exact match | 0.2338 / 0.0519 | 0.4503 / 0.0285 |

### Input: title + descriptions + subjects (2026-12-05)

Same gold, same commands, but with `--text-columns titles,descriptions,subjects` when
preparing the TSVs / predicting.

#### `annif eval`, with `--limit 2 --threshold 0.05`

| Metric | registry_eval (231 docs) | test.csv (13,215 docs) |
|---|---|---|
| Precision (doc avg) | 0.4026 | 0.4803 |
| Recall (doc avg) | 0.6190 | 0.6960 |
| F1 (doc avg) | 0.4733 | 0.5495 |
| F1 (micro) | 0.4716 | 0.5301 |
| Precision@1 | 0.5758 | 0.6120 |
| NDCG | 0.6006 | 0.6625 |

#### Shared metrics (`bk_metrics`, full ranked lists)

| Metric | registry_eval | test.csv |
|---|---|---|
| P@1 (primary) | 0.5498 | 0.5760 |
| P@2 (primary) | 0.6407 | 0.7034 |
| primary-hit@5 | 0.7532 | 0.8093 |
| primary-hit@10 | 0.8009 | 0.8549 |
| precision@5 | 0.1671 | 0.1783 |
| precision@10 | 0.0896 | 0.0945 |
| recall@5 | 0.7446 | 0.8064 |
| recall@10 | 0.7965 | 0.8523 |
| MRR | 0.6546 | 0.7031 |

Set metrics (top-1 / top-2 predictions as multi-label output):

| Metric | registry_eval (top-1 / top-2) | test.csv (top-1 / top-2) |
|---|---|---|
| F1 micro | 0.5469 / 0.4577 | 0.5807 / 0.4932 |
| F1 macro | 0.1289 / 0.1224 | 0.4683 / 0.3749 |
| F1 macro (present classes) | 0.3639 / 0.3455 | 0.4683 / 0.3749 |
| Jaccard (samples) | 0.5303 / 0.3485 | 0.5726 / 0.3724 |
| Exact match | 0.4805 / 0.0606 | 0.5368 / 0.0304 |

### Title-only vs. title+descriptions+subjects (shared metrics, top-1)

| Metric | registry_eval (title -> full text) | test.csv (title -> full text) |
|---|---|---|
| P@1 (primary) | 0.2900 -> 0.5498 | 0.4880 -> 0.5760 |
| recall@5 | 0.5649 -> 0.7446 | 0.7006 -> 0.8064 |
| MRR | 0.4267 -> 0.6546 | 0.6073 -> 0.7031 |
| F1 micro | 0.3083 -> 0.5469 | 0.5137 -> 0.5807 |
| Exact match | 0.2338 -> 0.4805 | 0.4503 -> 0.5368 |

Interpretation:

- Adding descriptions and subject keywords helps a lot, especially on
  `registry_eval` where titles are very short: F1 micro nearly doubles
  (0.308 -> 0.547) and strict P@1 rises from 0.290 to 0.550.
- With full-text input no document is left without text — the previously empty
  predictions (999 on test.csv, 10 on registry) drop to 0, since documents with
  an empty title still have description or subject text.
- `registry_eval` still lags `test.csv` on macro metrics (f1_macro 0.13 vs 0.47
  at top-1): its class distribution is small and skewed, so `f1_macro_present`
  is the fairer macro view there (0.364 at top-1).
