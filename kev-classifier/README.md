# Kev decision model evaluation

Evaluates the Kev decision model on labelled eval CSVs (`data/registry_eval.csv` by
default). The Kev decision model - `jaredpalmer/kev-9b`, served over HTTP (System One
API) by the compose `kev` service (`kev_classifier.py`) - classifies with a flat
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
cd base-bk-classification/decision-model
# start a local CPU server first for testing (see Kev notes):
# uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8008

python eval_decision_model.py --sample 50
```

Multiple eval files in one run: each file is loaded, classified and reported separately,
e.g. the registry eval and the test split back to back (the row filters `--sample`,
`--limit`, `--seed` apply to each file):

```
python eval_decision_model.py --eval-file ../data/registry_eval.csv ../data/test.csv
```

Any labelled CSV works via `--eval-file`.

## Run in Docker (GPU server)

Two services: the Kev server (own image, GPU 5) and the evaluation (repo base image, GPU 4):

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
| `--eval-file` | `../data/registry_eval.csv` | CSV(s) with labelled eval rows, each evaluated separately |
| `--kev-url` | `http://127.0.0.1:8008` | Kev server base URL |
| `--sample` | `0` | Random sample size (0 = all rows) |
| `--limit` | - | Take only the first N rows |
| `--seed` | `42` | Sampling seed |
| `--topk` | `10` | Top-ranked options verified with noul questions |
| `--threshold` | classifier default | Kev noul verification threshold |
| `--out` / `--out-json` | - | Report / results JSON path (single eval file only) |

## Threshold tuning with a running Kev server

`kev_threshold_tuner.py` provides `KEVThresholdTuner`. It assumes that Kev is
already running and reachable; it does not build or start Docker containers. On
the first run it sends each validation row once, caches full-precision choice and
noul scores, and then tunes the noul threshold offline at the fixed `topk=10`.
Later runs with the same cache and manifest do not contact the server.

From the repository root on the server:

```bash
python kev-classifier/kev_threshold_tuner.py \
  data-pipeline/data/splits/default/val.csv \
  results/decision-model/cache/kev9b_val_tds.jsonl \
  --model kev-latest --model-label kev9b \
  --kev-url http://127.0.0.1:8008 \
  --text-columns titles,descriptions,subjects \
  --json results/decision-model/tuning/kev9b_tds_thresholds.json
```

Use `--model-label kev27b` with a server loaded with Kev-27B. `--model` is the
name sent in requests and defaults to `kev-latest`, matching the existing eval
script; set it explicitly if your server expects a different request name. The
label is local metadata and prevents caches from different checkpoints being
mixed. The server must actually have the corresponding weights loaded.

For title-only tuning, use a separate cache/output name and:

```bash
--text-columns titles
```

The default threshold grid is `0,0.01,0.05,0.1,0.2,0.5`; override it with
`--thresholds`. Selection maximizes macro-F1 over the 48 base classes, then
micro-F1 and the lower threshold. The JSON contains every trial and the best
threshold. `always_best=True` is preserved by default; `--no-always-best`
disables the top-choice fallback. Use `--force` only when intentionally
regenerating an existing cache. Pass the resulting `best.threshold` to the
existing evaluator with `--threshold` for subsequent test or registry runs.

The cache's `.manifest.json` sidecar records the model, label, input columns,
top-k, fallback protocol, and source row count. Keep the JSONL and manifest
together. If Kev is only attached to the Compose network, run the client in that
same network or publish port 8008; the current Compose file does not expose it
on the host, so `127.0.0.1:8008` is not reachable by default.

For the server image alone, avoid building unrelated services with:

```bash
docker compose build kev
docker compose up -d kev
```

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

## Outputs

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
