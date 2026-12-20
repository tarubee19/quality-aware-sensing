"""Orchestrates the full pipeline in order. Every stage is resumable (existing predictions are skipped).
python -m experiments.run_all [--dry_run] [--stages download,cache,validate,baselines,quality,motion,fusion,uncertainty,ablation,ecg,aggregate,figures]
NOTE: the full pipeline needs ~6-8 GPU-hours on an RTX 3050 6GB; run at most 2 GPU stages concurrently."""
import argparse, subprocess, sys
STAGES = {
    "download": ["-m", "src.data.download"],
    "cache": ["-m", "src.data.cache"],
    "validate": ["-m", "src.data.validate"],
    "baselines": ["-m", "experiments.run_baselines", "--config", "configs/baseline.yaml"],
    "quality": ["-m", "experiments.run_quality"],
    "motion": ["-m", "experiments.run_motion"],
    "fusion": ["-m", "experiments.run_fusion", "--config", "configs/fusion.yaml"],
    "uncertainty": ["-m", "experiments.run_uncertainty"],
    "ablation": ["-m", "experiments.run_ablation"],   # tau ablation summary; training: run_fusion --variants proposed_unc --tau {2.5,10} --out_dir results/ablation/tau{..}
    "combos": ["-m", "experiments.run_combos"],
    "neurokit": ["-m", "experiments.run_neurokit"],
    "ecg": ["-m", "experiments.run_ecg_error"],
    "aggregate": ["-m", "experiments.aggregate"],
    "figures": ["-m", "experiments.make_figures"],
    "inventory": ["-m", "experiments.inventory"],
}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stages", default=",".join(STAGES)); ap.add_argument("--dry_run", action="store_true"); a = ap.parse_args()
    for s in a.stages.split(","):
        cmd = [sys.executable] + STAGES[s]; print("==", s, " ".join(cmd), flush=True)
        if not a.dry_run and subprocess.call(cmd) != 0: sys.exit(f"stage {s} failed; fix and re-run (completed work is resumable)")
if __name__ == "__main__": main()
