# Runs a grid of (loss, batch size, learning rate) training configs sequentially and
# compares the results. Each config trains its own run in models/sweep/<run>/; a combined
# table is printed and saved as sweep_results.csv, ranked by validation macro-F1 at the
# tuned per-class thresholds (the deployed decision rule). Validation and test metrics
# come from each run's training_summary.json.
# The sweep must be started as a plain python process - it launches one (D)DP training
# per grid cell itself; never launch it under torchrun.

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO_DIR = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_DIR / "scripts" / "train_bk_classifier.py"
DEFAULT_OUTPUT_ROOT = REPO_DIR / "models" / "sweep"

VALID_LOSSES = ("weighted_bce", "asl")


# Parses CLI arguments for the sweep grid and inherited training settings.
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep batch size, learning rate and loss for the BK classifier")
    p.add_argument("--batches", default="16,32,64", help="Comma-separated per-GPU batch sizes")
    p.add_argument("--lrs", default="2e-5,3e-5,5e-5", help="Comma-separated learning rates")
    p.add_argument("--losses", default="weighted_bce,asl",
                   help="Comma-separated losses to sweep (weighted_bce, asl)")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Directory for all sweep runs")
    p.add_argument("--splits-dir", type=Path, default=None, help="Splits directory passed to training (default: training default)")
    p.add_argument("--epochs", type=float, default=4.0, help="Epoch budget per run (early stopping applies)")
    p.add_argument("--max-samples", type=int, default=40000, help="Subsample for fast sweeps (0 = full data)")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--world-size", type=int, default=0, help="GPUs per run (0 = auto from CUDA)")
    p.add_argument("--allow-cpu", action="store_true", help="Pass --allow-cpu to training runs")
    p.add_argument("--force", action="store_true", help="Rerun configs whose summary already exists")
    return p.parse_args()


# Builds the training command for one grid cell; uses torchrun for multi-GPU.
def build_command(args: argparse.Namespace, batch: int, lr: float, loss: str, run_dir: Path) -> list:
    world = args.world_size or torch.cuda.device_count()
    cmd = [sys.executable]
    if world > 1:
        cmd += ["-m", "torch.distributed.run", f"--nproc_per_node={world}"]
    cmd += [
        str(TRAIN_SCRIPT),
        "--batch-size", str(batch),
        "--lr", str(lr),
        "--loss", loss,
        "--output-dir", str(run_dir),
        "--epochs", str(args.epochs),
        "--max-samples", str(args.max_samples),
        "--max-length", str(args.max_length),
        "--patience", str(args.patience),
        "--num-workers", str(args.num_workers),
        "--seed", str(args.seed),
    ]
    if args.allow_cpu:
        cmd.append("--allow-cpu")
    if args.splits_dir is not None:
        cmd += ["--splits-dir", str(args.splits_dir)]
    # Sweeps optimize on split metrics; the registry eval must not add per-run overhead
    cmd.append("--skip-registry-eval")
    return cmd


# Extracts the best validation metric and its epoch from the newest checkpoint's trainer_state.json.
def read_val_history(run_dir: Path):
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for ckpt in reversed(checkpoints):
        state_file = ckpt / "trainer_state.json"
        if state_file.exists():
            with open(state_file, encoding="utf-8") as f:
                state = json.load(f)
            history = [
                (int(e["epoch"]), e["eval_f1_macro"])
                for e in state.get("log_history", [])
                if "eval_f1_macro" in e
            ]
            best_metric = state.get("best_metric")
            best_epoch = next((ep for ep, m in history if m == best_metric), None)
            return best_metric, best_epoch
    return None, None


# Collects validation and test metrics of a finished run.
def read_run_metrics(run_dir: Path) -> dict:
    best_metric, best_epoch = read_val_history(run_dir)
    row = {"val_f1_macro": best_metric, "best_epoch": best_epoch}
    summary_file = run_dir / "training_summary.json"
    if summary_file.exists():
        with open(summary_file, encoding="utf-8") as f:
            summary = json.load(f)
        val_metrics = summary.get("val_metrics", {})
        row["val_f1_macro_tuned"] = val_metrics.get("f1_macro_tuned")
        test_metrics = summary.get("test_metrics", {})
        row.update({
            "test_f1_micro_tuned": test_metrics.get("f1_micro_tuned"),
            "test_f1_macro_tuned": test_metrics.get("f1_macro_tuned"),
            "test_p_at_1": test_metrics.get("precision_at_1_primary"),
            "test_p_at_2": test_metrics.get("precision_at_2_primary"),
            "test_exact_match": test_metrics.get("exact_match"),
        })
    return row


def main() -> None:
    # Guard: this script spawns one torchrun per grid cell; never launch it under torchrun
    if any(os.environ.get(v) for v in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        sys.exit("sweep_hyperparams.py must run as a plain python process (it spawns its own "
                 "torchrun per grid cell), not under torchrun")
    args = parse_args()
    losses = [s.strip() for s in args.losses.split(",") if s.strip()]
    for loss in losses:
        if loss not in VALID_LOSSES:
            sys.exit(f"Unknown loss '{loss}' - choose from: {', '.join(VALID_LOSSES)}")
    batches = [int(b) for b in args.batches.split(",")]
    lrs = [float(v) for v in args.lrs.split(",")]
    combos = list(itertools.product(losses, batches, lrs))
    world = args.world_size or torch.cuda.device_count()
    print(f"Sweep: {len(combos)} configs | world_size={world} | max_samples={args.max_samples or 'all'}")

    results = []
    for i, (loss, batch, lr) in enumerate(combos, 1):
        run_name = f"{loss}-b{batch}-lr{lr:g}"
        run_dir = args.output_root / run_name
        summary_file = run_dir / "training_summary.json"
        duration = None

        if summary_file.exists() and not args.force:
            print(f"[{i}/{len(combos)}] {run_name}: summary exists, skipping (--force to rerun)")
            status = "cached"
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = build_command(args, batch, lr, loss, run_dir)
            log_file = run_dir / "train.log"
            print(f"[{i}/{len(combos)}] {run_name}: {' '.join(cmd[1:])}")
            start = time.time()
            with open(log_file, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            duration = time.time() - start
            if proc.returncode != 0:
                print(f"  FAILED (exit {proc.returncode}) - see {log_file}")
                tail = log_file.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-15:]
                print("\n".join("    " + line for line in tail))
            else:
                print(f"  done in {duration / 60:.1f} min")
            status = "ok" if summary_file.exists() else "failed"

        row = {
            "run": run_name,
            "loss": loss,
            "batch_size": batch,
            "lr": lr,
            "duration_min": None if duration is None else round(duration / 60, 1),
            "status": status,
            **read_run_metrics(run_dir),
        }
        results.append(row)

    df = pd.DataFrame(results)
    # Primary ranking: val macro-F1 with tuned thresholds (the deployed decision rule);
    # falls back to the @0.5 metric for summaries written before val_metrics existed
    df["rank_metric"] = df["val_f1_macro_tuned"].fillna(df["val_f1_macro"])
    df = df.sort_values("rank_metric", ascending=False, na_position="last")
    print()
    print(df.to_string(index=False))
    out_csv = args.output_root / "sweep_results.csv"
    args.output_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
