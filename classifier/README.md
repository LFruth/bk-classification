# Base BK Classification

Fine-tunes a HuggingFace encoder (`xlm-roberta-base` by default) to classify publications into
Basisklassifikation (BK) base classes from title and description.

## Setup

Requires Python 3.10+ and an NVIDIA GPU (CUDA). Install CUDA-enabled PyTorch first
(adjust `cu124` to your CUDA version, see https://pytorch.org/get-started/locally/):

```
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Data

Place the data in `data/`:

* `trainingset.csv` - training rows with columns `titles`, `descriptions`, `bk_column`
* `registry_eval.csv` - held-out eval rows (same schema)
* `bk_vocab.json` - BK vocabulary; the predictable classes (base classes, e.g. `44.00` Medizin)
  and their labels are taken from here via `scripts/bk_parser.py`

Create the train/val/test splits once (stratified 80/10/10 on the primary BK base class):

```
python scripts/create_splits.py
```

Writes `data/splits/trainingset_{train,val,test}.csv`; every training run and sweep uses
these same splits. Use `--input data/trainingset_boosted300.csv.gz` to build splits from
an oversampled dataset variant instead.

When reading these CSVs with pandas, always pass `low_memory=False`: the chunked default
dtype inference parses numeric-looking `bk_column` values as floats (`"49.00"` -> `49.0`),
which no longer match the vocabulary and silently drop those rows.

## Training

```
python scripts/train_bk_classifier.py
```

Multi-label classification: every row contributes **all** its BK codes (deeper codes are
hierarchy-walked to their base class, e.g. `44.43` -> `44.00`), so multi-label rows train
several positives at once. The model head uses sigmoid + BCE (`multi_label_classification`),
so predictions are per-class probabilities - a ranked label list instead of a single guess.

The model input text is `titles | subjects | descriptions`, built by `scripts/text_input.py`
and shared by every entry point (training, registry eval, inspection, prediction, decision
model comparison). Subject terms are stripped of pure-numeric DDC fragments; during training
`--subject-dropout` (default 0.3) randomly blanks the subject part per row, because registry
records have no subjects and the model must not depend on them. `--no-subjects` removes the
subject part entirely (input format then matches runs before run 20).

Outputs land in `models/bk-xlm-roberta/`: the best checkpoint (by validation macro-F1),
the tokenizer, `thresholds.json` with one tuned decision threshold per class, and
`training_summary.json` with the test report:

* micro/macro-F1 at threshold 0.5 and with tuned thresholds
* Hamming loss and exact match ratio
* **P@1 / P@2 against the primary label** (first BK code) - directly comparable with
  single-label accuracy from earlier runs
* full per-class precision/recall/F1 report

Performance notes: length-grouped batching and TF32 are enabled by default. On an
A100-class GPU use larger batches for much faster training, e.g. `--batch-size 64 --lr 3e-5`.

| Flag | Default | Description |
|------|---------|-------------|
| `--model-name` | `xlm-roberta-base` | HF encoder checkpoint |
| `--max-length` | `256` | Max token sequence length |
| `--batch-size` | `8` | Train batch size per GPU |
| `--epochs` | `3` | Training epochs (early stopping applies) |
| `--lr` | `2e-5` | Peak learning rate |
| `--no-weighted-loss` | off | Disable pos-weighted BCE loss (weighted is the default) |
| `--loss` | `weighted_bce` | Training loss: `weighted_bce` (pos-weighted BCE) or `asl` (asymmetric focal loss, gamma_neg=2, gamma_pos=0, margin=0.05) |
| `--asl-class-weight` | `none` | Per-class weighting of the ASL **positive** term to rebalance rare classes: `inv_freq` (balanced inverse frequency) or `effective_number` (Cui et al. 2019) |
| `--asl-cb-beta` | `0.999` | Beta for `effective_number` (0.9 = mild, 0.999 = strong); weights are mean-normalized and capped at `POS_WEIGHT_CAP` |
| `--losses` | `weighted_bce,asl` | Losses swept per sweep run |
| `--exclude-empty-classes` | off | Only keep classes that occur in the data |
| `--min-class-count` | `20` | Exclude rows whose primary class has fewer samples |
| `--no-subjects` | off | Do not use the subjects column in the input text |
| `--subject-dropout` | `0.3` | Fraction of training rows whose subjects are randomly blanked (0 disables) |
| `--allow-cpu` | off | Permit CPU training (smoke tests only) |

### Class weighting under ASL (rare-class rebalancing)

ASL only handles the **positive/negative imbalance inside each row** (gamma_neg focusing +
probability margin): with 48 classes, every row has ~1-2 positives against ~46 negatives.
It does **not** rebalance head vs tail classes - a Medizin positive (~30k train samples)
counts exactly the same as a 12-sample-class positive. The literature treats this as a
separate axis that focal-style losses do not solve (Wu et al., ECCV 2020, Distribution-
Balanced Loss; Park et al., ICCVW 2023, RASL; Zhang et al., ICCV 2023, Multi-Focal Modifier),
and combines class-frequency weighting with resampling (Cui et al., CVPR 2019, Class-
Balanced loss; Huang et al., EMNLP 2021 for multi-label text).

`--asl-class-weight` adds that between-class rebalancing to the ASL positive term:

```
# run 6 recipe: no boost, weighting instead - tests whether loss-level rebalancing
# reproduces the boost's macro gain without adding title-only rows
python scripts/train_bk_classifier.py --run-id 6 --loss asl --asl-class-weight effective_number
```

* `effective_number` weights each class by `(1-beta)/(1-beta^n)` with `n` = train samples of
  the class (Cui et al. 2019); `--asl-cb-beta` controls the strength (0.9 mild, 0.99 medium,
  0.999 strong). Weights are normalized to mean 1 so the loss scale (and with it the
  effective learning rate) stays comparable.
* `inv_freq` uses sklearn-style balanced weights `N / (C * n)` - more aggressive, useful as
  an upper bound.
* Only the **positive** term is weighted: up-weighting rare-class negatives would amplify
  the over-suppression of rare classes that the ASL margin exists to prevent (Wu et al. 2020).
* Weighting and the annif boost are two mechanisms for the same imbalance (re-weighting vs
  re-sampling) - the literature reports they stack, but test one change at a time: compare
  `boost 200` (run 2) against `no boost + weighting` (run 6) before combining both.
* The setting is recorded in the training summary (`asl_class_weight`, `asl_cb_beta`) and
  picked up automatically by the run comparison notebook
  (`scripts/training_analysis.ipynb` - run 6 appears as a variant of run 1, same dose 0).

## Registry evaluation

After training, evaluate the trained model on a labelled CSV - the registry eval set by
default, or any other file with the same schema (e.g. a split):

```
python scripts/eval_model.py                                                  # registry eval set
python scripts/eval_model.py --eval-file data/splits/trainingset_test.csv     # test split
```

Loads the model from `models/bk-xlm-roberta` (override with `--model-dir`) and writes the
report next to it as `<eval-file-stem>_results.json` (`registry_eval_results.json` for the
default, `trainingset_test_results.json` for the test split; `--out` overrides), so runs on
different eval files do not overwrite each other. Metrics: micro/macro-F1, Hamming loss,
exact match, P@1/P@2 against the primary label, recall@5 (share of the row's gold labels
covered by the top-5 ranked suggestions) and MRR (mean reciprocal rank of the first gold
label) - the same ranking metrics as the random baseline - plus the per-class report and
per-row predictions (thresholded label set + top-3 ranked suggestions). Per-class thresholds
from training (`thresholds.json`) are applied automatically when present. Rows whose labels
are all outside the model's class set are dropped and reported. Useful flags: `--model-dir`,
`--eval-file`, `--batch-size`, `--max-length`, `--allow-cpu`, `--out`.

## Random baseline

A text-free lower reference for the trained classifier (`scripts/random_baseline.py`): it
samples label sets from the label-count and class-frequency distributions of the eval file
itself and always reports both a uniform and a frequency-weighted variant. It uses the same
metric definitions as `eval_model.py` (micro/macro-F1, Hamming loss, exact match,
P@1/P@2 against the primary label, recall@5, MRR), so the numbers are directly comparable.
Needs no GPU and runs in seconds:

```
python scripts/random_baseline.py --eval-file data/registry_eval.csv
```

Writes `models/random_baseline_results.json` (`--out` to override), with the metrics of
both variants under `strategies.uniform` and `strategies.weighted`.

## Inspecting registry predictions

Turns a `registry_eval_results.json` into a readable per-resource report:

```
python scripts/inspect_registry_eval.py
```

Joins the newest `models/*_registry_eval_results.json` with `data/registry_eval.csv` and
prints, for every resource, the model input text (title | description), the thresholded
prediction and the ground truth. Rows are split by description length into **with
description** (>= 80 chars) and **title-only/short** groups, and per-group metrics (P@1,
exact set match, micro/macro-F1, Hamming loss) show how much the description helps. A
structured markdown report is written next to the results file
(`<N>_registry_eval_inspection.md`). Useful flags: `--results`, `--group {all,with-desc,no-desc}`,
`--desc-min-len`, `--limit`, `--snippet-len`, `--out`.

## Decision model comparison

`decision-model-comparison/` compares the fine-tuned base-class classifier with the Kev
decision model (`jaredpalmer/kev-9b`, served by the compose `kev` service) on
`data/registry_eval.csv` - see its README for usage. It reports the same metric
definitions as the registry eval and the random baseline (shared `scripts/bk_metrics.py`):
P@1/P@2 against the primary label, recall@5, MRR, set-based F1 and Hamming loss.

## Data verification

The known failure mode is training on a truncated file: the boost rows are appended at the
end of the merged training file, so a cut-off transfer removes exactly the new data while
the original rows still load and train without any error. Check the file before every
training run:

```
python scripts/check_trainingset.py data/trainingset_boosted300.csv.gz --expect-rows 144443 --expect-boost 300
```

The checker streams plain or `.gz` CSVs and reports the row count, the source split and the
per-class counts of the boost source (`annif_stdc`). It exits non-zero on mismatch, and a
truncated `.gz` additionally fails with a CRC error while reading. Known-good expectations:

| File | `--expect-rows` | `--expect-boost` |
|------|-----------------|------------------|
| `trainingset.csv` | `130043` | - |
| `trainingset_boosted100.csv.gz` | `134843` | `100` |
| `trainingset_boosted300.csv.gz` | `144443` | `300` |

Without `--expect-rows` / `--expect-boost` the check only reports counts and always exits 0 -
it cannot know a file is short unless told what to expect.

## Hyperparameter sweep

```
python scripts/sweep_hyperparams.py
```

Trains a grid of (batch size, learning rate, loss) configs sequentially - default 16/32/64 x
2e-5/3e-5/5e-5 x weighted_bce, ranked by validation macro-F1 at the tuned per-class
thresholds (the same rule the final model uses; old runs are ranked by F1@0.5 instead).
Each config trains its own run in `models/sweep/<run>/` with its own `train.log`; the
sweep script spawns one (D)DP training per grid cell itself.

**Run it as a plain python process** - do NOT prefix it with `torchrun`: the sweep spawns
one torchrun per grid cell itself, and a torchrun prefix would execute the sweep once per
rank and the nested runs would collide on the same ports and output dirs. `--splits-dir`
points at rebuilt splits if you sweep a boosted/synaug dataset variant (the sweep always
reads `data/splits/trainingset_*.csv` otherwise).

On 2 A100-class GPUs expect roughly 15-25 min per config at the 40k subsample
(9-18 configs ≈ 3-7 h); use `--world-size 2` to reserve GPUs for other services.

## Docker (GPU)

Prerequisites: Docker Desktop with WSL2 backend and GPU support enabled (Windows) or
Docker Engine with NVIDIA Container Toolkit (Linux).

Build the image once:

```
docker build -t bk-classifier .
```

### Server workflow (end to end)

One-time setup, then every run - all outputs land on the host via the volume mounts:

```
git clone <this repo> && cd base-bk-classification
docker build -t bk-classifier .

# 1. place your data in data/ (trainingset.csv, registry_eval.csv, bk_vocab.json)

# 2. create the splits once (CPU, ~1 min)
docker compose run --rm train python scripts/create_splits.py

# 3. optional: verify the training file before burning GPU time
docker compose run --rm verify

# 4. train (defaults; your GPUs 4+5 are pinned in docker-compose.yml)
docker compose run --rm train

#    ... or with the speed profile (batch 64 per GPU, effective 128):
docker compose run --rm train torchrun --nproc_per_node=2 scripts/train_bk_classifier.py --batch-size 64 --lr 3e-5

# 5. evaluate on the registry set (or any labelled CSV, e.g. the test split)
docker compose run --rm eval
docker compose run --rm eval python scripts/eval_model.py --eval-file data/splits/trainingset_test.csv

# 6. optional: hyperparameter sweep (both losses by default; plain python - the sweep spawns torchrun itself)
docker compose run --rm train python scripts/sweep_hyperparams.py
```

Results on the host: `models/bk-xlm-roberta/` (best checkpoint, tokenizer, `thresholds.json`,
`training_summary.json`), `data/splits/` (the split CSVs), `models/sweep/sweep_results.csv`
(sweep comparison), eval reports next to the model (`<eval-file-stem>_results.json`).
Nothing is trapped in the container - everything is written to the mounted folders.

### Single GPU (recommended default)

```
docker run --rm --gpus all -e CUDA_VISIBLE_DEVICES=0 --shm-size 8g -v ${PWD}/data:/app/data -v ${PWD}/models:/app/models bk-classifier python scripts/train_bk_classifier.py
```

`CUDA_VISIBLE_DEVICES=0` pins training to the first GPU - without it, a multi-GPU
machine falls back to the slow legacy `DataParallel` path (which can crash with NCCL
errors). `--shm-size 8g` raises Docker's 64 MB `/dev/shm` default for the dataloaders.

### Multiple GPUs (DDP)

```
docker compose run --rm train
```

The compose `train` service auto-detects the GPU count (`nvidia-smi -L`) and launches
`torchrun --nproc_per_node=<N>` for proper distributed data-parallel training. Note that
`--batch-size` applies **per GPU** - the effective batch size is `batch-size x N`.

### Kev decision model evaluation

```
docker compose build          # also builds the Kev server image (once)
docker compose up -d kev      # Kev decision model server; first start downloads the weights
docker compose run --rm eval-decision-model
```

Runs `decision-model/eval_decision_model.py`: the Kev decision model (flat rank-then-verify
over the base classes) against the Kev server on GPU 5 (see that folder's README); outputs
are written into the mounted code folder.

Evaluate the trained model on the registry set:

```
docker run --rm --gpus all --shm-size 8g -v ${PWD}/data:/app/data -v ${PWD}/models:/app/models bk-classifier python scripts/eval_model.py
```

Or with docker compose:

```
docker compose run --rm eval
```

Extra CLI flags can be appended, e.g.
`docker compose run --rm train torchrun --nproc_per_node=2 scripts/train_bk_classifier.py --loss asl --epochs 5`.
The Hugging Face base-model download (~1.1 GB) is cached in the named volume `hf-cache`,
so it is only downloaded once.
