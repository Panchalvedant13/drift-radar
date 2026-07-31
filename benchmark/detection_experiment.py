"""Detection quality experiment.

Drives DriftRadar directly (no HTTP) over simulated credit streams from
benchmark/generator.py. Two measurements:

1. False-positive rate on drift-free streams, comparing correction modes
   (none, bonferroni, bh). Reported two ways: per-evaluation FPR, the fraction
   of evaluation rounds in which at least one stream's test rejected, and the
   run alarm rate, the fraction of drift-free runs that ever reached ALARM.

2. Detection delay per drift type: batches after the change point until the
   drifted stream first enters ALARM (bh correction).

Fixed conditions: batch 250 rows, eval every batch, window 2000, min window
500, alpha 0.05, hysteresis alarm_consecutive=2, clear_consecutive=3.

The experiment is chunked so it can run inside short CI or sandbox time
limits. Full sequence:

  python benchmark/detection_experiment.py fpr --correction none --start 0 --end 30
  python benchmark/detection_experiment.py fpr --correction bonferroni --start 0 --end 30
  python benchmark/detection_experiment.py fpr --correction bh --start 0 --end 30
  python benchmark/detection_experiment.py drift --scenario mean_shift
  ... (variance_change, category_mix_shift, prediction_shift, gradual_drift)
  python benchmark/detection_experiment.py merge

Partial outputs land in benchmark/results/partial/, merge writes
benchmark/results/detection_quality.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generator import (  # noqa: E402
    DRIFT_SCENARIOS,
    CreditStream,
    GradualDriftStream,
    reference_payload,
)
from driftradar.config import Settings  # noqa: E402
from driftradar.radar import DriftRadar  # noqa: E402

BATCH = 250
WARMUP_BATCHES = 10      # fill windows before measurement starts
CLEAN_BATCHES = 60       # measured drift-free batches per FPR run
DRIFT_MAX_BATCHES = 40   # give up if not detected within this many post-change batches
FPR_RUNS = 30            # independent drift-free streams per correction mode
DRIFT_RUNS = 15          # independent runs per drift scenario

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PARTIAL_DIR = os.path.join(RESULTS_DIR, "partial")


def make_settings(correction: str) -> Settings:
    return Settings(
        window_size=2000,
        min_window=500,
        eval_interval=BATCH,
        alpha=0.05,
        correction=correction,
        alarm_consecutive=2,
        clear_consecutive=3,
        psi_warn=0.10,
        psi_alarm=0.25,
        log_level="ERROR",
    )


def new_radar(correction: str, seed: int) -> DriftRadar:
    radar = DriftRadar(make_settings(correction))
    radar.register_reference(**reference_payload(seed=seed, n=5000))
    return radar


def fpr_chunk(correction: str, start: int, end: int) -> None:
    """Run drift-free streams [start, end) for one correction mode."""
    per_run = []
    for run in range(start, end):
        radar = new_radar(correction, seed=1000 + run)
        stream = CreditStream(seed=2000 + run)
        for _ in range(WARMUP_BATCHES):
            radar.log_rows(stream.batch(BATCH))
        flagged_evals = 0
        alarmed = False
        for _ in range(CLEAN_BATCHES):
            radar.log_rows(stream.batch(BATCH))
            status = radar.status()
            if any(f.get("rejected") for f in status["features"].values()):
                flagged_evals += 1
            if status["overall"] == "ALARM":
                alarmed = True
        per_run.append({
            "run": run,
            "eval_rounds": CLEAN_BATCHES,
            "flagged_evals": flagged_evals,
            "alarmed": alarmed,
        })
        print(f"[fpr:{correction}] run {run}: flagged {flagged_evals}/{CLEAN_BATCHES} "
              f"alarmed={alarmed}", flush=True)
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    path = os.path.join(PARTIAL_DIR, f"fpr_{correction}_{start}_{end}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"correction": correction, "runs": per_run}, fh, indent=2)
    print(f"wrote {path}", flush=True)


def drift_target(name: str) -> str:
    return {
        "mean_shift": "income",
        "variance_change": "utilization",
        "category_mix_shift": "employment",
        "prediction_shift": "__prediction__",
        "gradual_drift": "age",
    }[name]


def drift_scenario(name: str, correction: str = "bh") -> None:
    delays: list[int] = []
    target = drift_target(name)
    misses = 0
    for run in range(DRIFT_RUNS):
        radar = new_radar(correction, seed=3000 + run)
        stream: CreditStream
        if name == "gradual_drift":
            stream = GradualDriftStream(seed=4000 + run)
        else:
            stream = CreditStream(seed=4000 + run)
        for _ in range(WARMUP_BATCHES):
            radar.log_rows(stream.batch(BATCH))
            if isinstance(stream, GradualDriftStream):
                stream.advance_batch()
        if isinstance(stream, GradualDriftStream):
            stream.start_drift()
        else:
            for key, value in DRIFT_SCENARIOS[name][1].items():
                setattr(stream, key, value)
        detected_at = None
        for batch_idx in range(1, DRIFT_MAX_BATCHES + 1):
            radar.log_rows(stream.batch(BATCH))
            if isinstance(stream, GradualDriftStream):
                stream.advance_batch()
            state = radar.status()["features"].get(target, {}).get("state")
            if state == "ALARM":
                detected_at = batch_idx
                break
        if detected_at is None:
            misses += 1
        else:
            delays.append(detected_at)
    result = {
        "scenario": name,
        "target_stream": target,
        "correction": correction,
        "runs": DRIFT_RUNS,
        "detected": len(delays),
        "missed": misses,
        "mean_delay_batches": round(sum(delays) / len(delays), 2) if delays else None,
        "min_delay_batches": min(delays) if delays else None,
        "max_delay_batches": max(delays) if delays else None,
        "batch_size_rows": BATCH,
        "description": (
            DRIFT_SCENARIOS[name][0] if name in DRIFT_SCENARIOS
            else "age mean creeps +0.35 per 250-row batch after the change point"
        ),
    }
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    path = os.path.join(PARTIAL_DIR, f"drift_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"[drift] {name}: detected {result['detected']}/{DRIFT_RUNS}, "
          f"mean delay {result['mean_delay_batches']} batches, wrote {path}", flush=True)


def merge() -> None:
    fpr: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(PARTIAL_DIR, "fpr_*.json"))):
        with open(path, encoding="utf-8") as fh:
            chunk = json.load(fh)
        agg = fpr.setdefault(chunk["correction"], {"runs": [], "seen": set()})
        for run in chunk["runs"]:
            if run["run"] not in agg["seen"]:
                agg["seen"].add(run["run"])
                agg["runs"].append(run)
    fpr_out = {}
    for correction, agg in fpr.items():
        runs = agg["runs"]
        total_evals = sum(r["eval_rounds"] for r in runs)
        flagged = sum(r["flagged_evals"] for r in runs)
        alarmed = sum(1 for r in runs if r["alarmed"])
        fpr_out[correction] = {
            "runs": len(runs),
            "clean_batches_per_run": CLEAN_BATCHES,
            "eval_rounds": total_evals,
            "eval_rounds_with_any_rejection": flagged,
            "fpr_per_evaluation": round(flagged / total_evals, 4),
            "runs_reaching_alarm": alarmed,
            "run_alarm_rate": round(alarmed / len(runs), 4),
        }
    drift_out = {}
    for path in sorted(glob.glob(os.path.join(PARTIAL_DIR, "drift_*.json"))):
        with open(path, encoding="utf-8") as fh:
            result = json.load(fh)
        drift_out[result["scenario"]] = {
            k: v for k, v in result.items() if k != "scenario"
        }
    results = {
        "meta": {
            "generated_by": "benchmark/detection_experiment.py",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": "2 vCPU, 4GB shared container",
            "batch_size_rows": BATCH,
            "window_size": 2000,
            "min_window": 500,
            "alpha": 0.05,
            "hysteresis": {"alarm_consecutive": 2, "clear_consecutive": 3},
            "note": "simulated credit-scoring stream, generator committed in "
                    "benchmark/generator.py, drifts injected at known rows",
        },
        "false_positive_rate": fpr_out,
        "detection_delay": drift_out,
    }
    out_path = os.path.join(RESULTS_DIR, "detection_quality.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    p_fpr = sub.add_parser("fpr")
    p_fpr.add_argument("--correction", required=True, choices=["none", "bonferroni", "bh"])
    p_fpr.add_argument("--start", type=int, default=0)
    p_fpr.add_argument("--end", type=int, default=FPR_RUNS)
    p_drift = sub.add_parser("drift")
    p_drift.add_argument("--scenario", required=True, choices=[
        "mean_shift", "variance_change", "category_mix_shift",
        "prediction_shift", "gradual_drift",
    ])
    sub.add_parser("merge")
    args = parser.parse_args()
    if args.task == "fpr":
        fpr_chunk(args.correction, args.start, args.end)
    elif args.task == "drift":
        drift_scenario(args.scenario)
    else:
        merge()


if __name__ == "__main__":
    main()
