# Kev decision model evaluation

Evaluates the Kev decision model on labelled eval CSVs
(`data-pipeline/data/tplus/registry_eval.csv` by default). The Kev decision model -
`jaredpalmer/kev-9b`, served over HTTP (System One API) by the compose `kev` service
(`kev_classifier.py`) - classifies with a flat
rank-then-verify: one choice question ranks all BK base classes (`.00`), then the top-k
candidates (default 10, `--topk`) are each verified with a noul (yes/no) question -
independent per-label probabilities, all sent in one request, so the state is computed
once and only the short question rows are added. Labels are the candidates whose noul
probability reaches the threshold; if none does, the top choice option is kept
(`always_best`). Needs ~17 GB of GPU memory; the more accurate Kev-27B needs an 80 GB
GPU (switch models via `KEV_MODEL`, see Kev notes).

The gold classes are the base classes (`.00`) hierarchy-walked from each row's
`bk_column` codes (first code = primary). The metrics come from the shared
`scripts/bk_metrics.py` and are defined identically to the registry eval and the random
baseline: P@1/P@2 against the primary (first) gold label, precision/recall@5/@10, MRR
(mean reciprocal rank of the first gold label) and set-based micro/macro-F1 plus Hamming
loss, with per-class precision/recall/F1 tables.

## Run

Needs a running Kev server (see Kev notes) - locally, or as the compose `kev` service:

```
cd kev-classifier
# start a local CPU server first for testing (see Kev notes):
# uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8008

python eval_decision_model.py --sample 50
```

Multiple eval files in one run: each file is loaded, classified and reported separately,
e.g. the registry eval and the test split back to back (the row filters `--sample`,
`--limit`, `--seed` apply to each file):

```
python eval_decision_model.py --eval-file ../data-pipeline/data/tplus/registry_eval.csv ../data-pipeline/data/splits/default/test.csv
```

Any labelled CSV works via `--eval-file`.

## Run in Docker (GPU server)

From the repository root, two services are defined: the Kev server (own image, GPU 5)
and the evaluation (repo base image, GPU 4):

```
docker compose build                # builds the kev-server image
docker compose up -d kev            # start the Kev server; first run downloads ~17 GB of weights
docker compose run --rm eval-decision-model   # results land in this folder
```

The `eval-decision-model` service mounts `data/` and this folder (so the prediction CSVs,
markdown reports and results JSONs land on the host); model downloads are cached in the
shared `hf-cache` volume. Inside the compose network the Kev server is reachable as
`http://kev:8008` (`127.0.0.1` would be the container itself) - the service sets
`KEV_URL=http://kev:8008`, so overridden commands need no `--kev-url`; outside docker the
default is `http://127.0.0.1:8008`. Extra flags can be appended:

```
docker compose run --rm eval-decision-model python decision-model/eval_decision_model.py --sample 50
```

| Flag | Default | Description |
|------|---------|-------------|
| `--eval-file` | `data-pipeline/data/tplus/registry_eval.csv` | CSV(s) with labelled eval rows, each evaluated separately |
| `--kev-url` | `http://127.0.0.1:8008` | Kev server base URL |
| `--sample` | `0` | Random sample size (0 = all rows) |
| `--limit` | - | Take only the first N rows |
| `--seed` | `42` | Sampling seed |
| `--topk` | `10` | Top-ranked options verified with noul questions |
| `--threshold` | classifier default | Kev noul verification threshold |
| `--out` / `--out-json` | - | Report / results JSON path (single eval file only) |

## Validation tuning and tuned regeneration

The original evaluator uses full text and writes rounded top-10 prediction CSVs.
Those CSVs are not sufficient for exact offline tuning. The new workflow caches
full-precision choice and verification scores first, then performs all grid search
and result regeneration offline. The commands below run the client locally against
`KEV_URL`; the existing compose mounts do not include the new cache/tuning folders,
so container use requires equivalent mounts.

Run these commands from the repository root with a Python environment containing
the repository requirements and a reachable Kev server:

```powershell
$KEV_PYTHON = "python"
$KEV_URL = "http://127.0.0.1:8008"
```

### 1. Cache validation, test, and registry predictions

Example for Kev-9B title-only validation data:

```powershell
& $KEV_PYTHON kev-classifier/cache_predictions.py `
  data-pipeline/data/splits/default/val.csv `
  results/decision-model/cache/kev9b_val_t.jsonl `
  --manifest results/decision-model/cache/kev9b_val_t.manifest.json `
  --model jaredpalmer/kev-9b --model-label kev9b `
  --text-columns titles --topk 10 --kev-url $KEV_URL
```

Repeat for `data-pipeline/data/splits/default/test.csv` and
`data-pipeline/data/tplus/registry_eval.csv`. For full text, use
`--text-columns titles,descriptions,subjects` and replace the `_t` cache suffix
with `_tds`. Repeat the complete set for Kev-27B with
`--model jaredpalmer/kev-27b --model-label kev27b` and a suitable server.

The cache top-k must be 10 for the approved grid. The raw extraction disables
thresholding and fallback only while capturing scores; the manifest records the
normal `always_best=true` protocol for reconstruction. Use `--resume` after an
interruption, or `--force` only when intentionally replacing a cache. Raw caches
are ignored by Git because they are large; tuning JSON and final results remain
trackable. Do not run two different models against the same server URL
concurrently. Verify the server's loaded weights independently; the manifest
records the requested model name, not proof of the server's loaded checkpoint.

### 2. Tune offline

```powershell
& $KEV_PYTHON kev-classifier/tune_decision_model.py `
  results/decision-model/cache/kev9b_val_t.jsonl `
  results/decision-model/cache/kev9b_val_t.manifest.json `
  data-pipeline/data/splits/default/val.csv `
  --json results/decision-model/tuning/kev9b_t_val.json
```

The default grid is `topk = 1,2,3,5,10` and
`threshold = 0,0.01,0.05,0.1,0.2,0.5`. Override them with `--topks` and
`--thresholds`. Selection maximizes full-vocabulary macro-F1, then micro-F1,
with deterministic parameter tie-breaking. The output contains every trial,
fallback/empty counts, and the best ranking metrics.

### 3. Regenerate evaluation artifacts

```powershell
& $KEV_PYTHON kev-classifier/regenerate_tuned_results.py `
  results/decision-model/tuning/kev9b_t_val.json `
  results/decision-model/cache/kev9b_test_t.jsonl `
  results/decision-model/cache/kev9b_test_t.manifest.json `
  data-pipeline/data/splits/default/test.csv `
  results/decision-model/kev9b_test_t_rank_verify
```

This writes `_predictions.csv`, `_report.md`, and `_results.json` with the tuned
prefix. Repeat with the registry cache/CSV and with the `_tds` caches and tuning
files for full text. Existing full-text prefixes such as
`results/decision-model/kev9b_test_rank_verify` remain supported; explicit
`_tds` prefixes are also recognized by the results table.

The result JSON retains the legacy default top-10/0.5 metrics under `metrics`
and stores the selected operating point under `tuned`, including its metrics,
per-class report, validation source, and fallback counts. Legacy values are
recomputed from full-precision, row-aligned caches and can therefore differ
slightly from older rounded or ID-collapsed artifacts. Prediction CSVs and
Markdown reports describe the tuned operating point. Full-precision scores stay
in the raw cache; the human-readable prediction CSV retains the original
three-decimal display format.

### Tests

```powershell
python kev-classifier/test_kev_tuning.py
python kev-classifier/test_cache_predictions.py
python kev-classifier/test_tune_decision_model.py
python kev-classifier/test_regenerate_tuned_results.py
python scripts/test_make_results_table.py
```

The tests use synthetic data and mock classifiers. Live Kev-9B/Kev-27B artifacts
are generated only after the corresponding caches have been created successfully.
Kev-27B requires the hardware described below; Docker or a local server must be
available before starting the cache commands.

## Kev notes

* The `kev` image builds `jaredpalmer/kev` at the `kev-1.0` tag (Python 3.13 + uv); Kev
  is not on PyPI. `docker compose run --rm kev` runs it in the foreground with logs.
* Kev-27B needs an 80 GB GPU (51 GB bf16 weights); on the current 40-48 GB GPUs the
  `kev` service serves Kev-9B. The evaluation protocol is identical either way. The model
  is defined once via `KEV_MODEL` in `kev-server.Dockerfile`: switch by editing it there
  and rebuilding (`docker compose build kev` - cached layers make this fast), or override
  one-off without a rebuild: `docker compose run --rm -e KEV_MODEL=jaredpalmer/kev-27b kev`.
* Kev is an English-only model, while the BK option labels (and much of the state text)
  are German - its result partly reflects language fit. The requests therefore use
  English instructions with bilingual (German + English gloss) option labels
  (`kev_classifier.py`, `bk_glosses.json`). The glosses are the official English
  `prefLabel`s of the Basisklassifikation from the GBV terminology service
  (`uri.gbv.de/terminology/bk`, retrieved 2026-12); their `: general` suffix is stripped
  like the German `: Allgemeines`. The deeper remedy the Kev docs suggest is a short
  fine-tune on your own labelled data.
* Kev options are scored by a softmax over the choices, so the ranking answer is
  effectively the top option at a 0.5 threshold; the "multiple subjects" framing only
  spreads the probability mass used by the ranking metrics.

## Legacy evaluator outputs

The legacy evaluator is full-text only and does not add model/variant prefixes;
use the cache/tuning workflow above for multi-model or title-only runs.

Per eval file with stem `<stem>` (e.g. `registry_eval`, `test`):

* `<stem>_rank_verify_predictions.csv` - per-row gold classes, thresholded label set, top
  suggestion and noul probabilities for error analysis
* `<stem>_rank_verify_report.md` - markdown report: metrics table, per-class table and
  per-row predictions
* `<stem>_rank_verify_results.json` - run config, all set and ranking metrics and the
  per-class report

## Server troubleshooting

The first `kev` start downloads the Kev-9B weights (~17 GB) into the `hf-cache` volume.
The pytorch conda base image (used by the `train`/`eval` services) ships outdated
packages that bite at runtime, so `requirements.txt` pins the locally-proven stack:

* `brotli==1.2.1` - the base image's `brotli <=1.1.0` breaks httpx2's BrotliDecoder
  during HF Hub downloads (`TypeError: process() takes no keyword arguments`)
* `jinja2==3.1.6` / `huggingface_hub==2.4.0` / `transformers==5.22.1` - versions proven
  locally with the serving and inference stacks

The `HF_TOKEN` warning is harmless - the model is public and the token only affects rate
limits. If a pinned download still fails, copy the model from the local HF cache
(`~/.cache/huggingface/hub/models--<name>`) into the server's `hf-cache` volume.
