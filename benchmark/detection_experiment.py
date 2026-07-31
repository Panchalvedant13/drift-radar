"""Detection quality experiment.

Drives DriftRadar directly (no HTTP) over simulated credit streams from
benchmark/generator.py. Two measurements:

1. False-positive rate on drift-free streams, comparing correction modes
   (none, bonferroni, bh). FPR here means: fraction of evaluation rounds on a
   drift-free stream in which at least one stream is flagged (test rejected),
   plus the fraction of runs that ever reach ALARM.

2. Detection delay per drift type: number of batches after the change point
   until the drifted stream first enters ALARM.

Batch size 250 rows, eval every batch, window 2000, min window 500,
alpha 0.05, hysteresis alarm_consecutive=2, clear_consecutive=3.
Run: venv/bin/python benchmark/detection_experiment.py
"""

from __future__ import annotations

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
    )


def new_radar(correction: str, seed: int) -> DriftRadar:
    radar = DriftRadar(make_settings(correction))
    radar.register_reference(**reference_payload(seed=seed, n=5000))
    return radar


def fpr_experiment() -> dict:
    out = {}
    for correction in ("none", "bonferroni", "bh"):
        eval_flagged = 0
        eval_total = 0
        runs_alarmed = 0
        for run in range(FPR_RUNS):
            radar = new_radar(correction, seed=1000 + run)
            stream = CreditStream(seed=2000 + run)
            for _ in range(WARMUP_BATCHES):
                radar.log_rows(stream.batch(BATCH))
            alarmed = False
            for _ in range(CLEAN_BATCHES):
                radar.log_rows(stream.batch(BATCH))
                status = radar.status()
                flagged = any(
                    f.get("rejected") for f in status["features"].values()
                )
                eval_total += 1
                if flagged:
                    eval_flagged += 1
                if status["overall"] == "ALARM":
                    alarmed = True
            if alarmed:
                runs_alarmed += 1
        out[correction] = {
            "runs": FPR_RUNS,
            "clean_batches_per_run": CLEAN_BATCHES,
            "eval_rounds": eval_total,
            "eval_rounds_with_any_rejection": eval_flagged,
            "fpr_per_evaluation": round(eval_flagged / eval_total, 4),
            "runs_reaching_alarm": runs_alarmed,
            "run_alarm_rate": round(runs_alarmed / FPR_RUNS, 4),
        }
        print(f"[fpr] correction={correction} "
              f"per-eval FPR={out[correction]['fpr_per_evaluation']} "
              f"run alarm rate={out[correction]['run_alarm_rate']}", flush=True)
    return out


def drift_target(name: str) -> str:
    return {
        "mean_shift": "income",
        "variance_change": "utilization",
        "category_mix_shift": "employment",
        "prediction_shift": "__prediction__",
        "gradual_drift": "age",
    }[name]


def run_drift_scenario(name: str, correction: str = "bh") -> dict:
    delays = []
    target = drift_target(name)
    misses = 0
    for run in range(DRIFT_RUNS):
        radar = new_radar(correction, seed=3000 + run)
        if name == "gradual_drift":
            stream = GradualDriftStream(seed=4000 + run)
        else:
            stream = CreditStream(seed=4000 + run)
        for _ in range(WARMUP_BATCHES):
            radar.log_rows(stream.batch(BATCH))
            if isinstance(stream, GradualDriftStream):
                stream.advance_batch()
        # change point
        if name == "gradual_drift":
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
        "target_stream": target,
        "runs": DRIFT_RUNS,
        "detected": len(delays),
        "missed": misses,
        "mean_delay_batches": round(sum(delays) / len(delays), 2) if delays else None,
        "min_delay_batches": min(delays) if delays else None,
        "max_delay_batches": max(delays) if delays else None,
        "batch_size_rows": BATCH,
        "description": (
            DRIFT_SCENARIOS[name][0] if name in DRIFT_SCENARIOS
            else "age mean creeps +0.35 per 250-row batch"
        ),
    }
    print(f"[drift] {name}: detected {result['detected']}/{DRIFT_RUNS}, "
          f"mean delay {result['mean_delay_batches']} batches", flush=True)
    return result


def main() -> None:
    started = time.time()
    results = {
        "meta": {
            "generated_by": "benchmark/detection_experiment.py",
            "environment": "2 vCPU, 4GB shared container",
            "batch_size_rows": BATCH,
            "window_size": 2000,
            "min_window": 500,
            "alpha": 0.05,
            "hysteresis": {"alarm_consecutive": 2, "clear_consecutive": 3},
            "note": "simulated credit-scoring stream, generator committed in "
                    "benchmark/generator.py, drifts injected at known rows",
        },
        "false_positive_rate": fpr_experiment(),
        "detection_delay": {},
    }
    for name in ["mean_shift", "variance_change", "category_mix_shift",
                 "prediction_shift", "gradual_drift"]:
        results["detection_delay"][name] = run_drift_scenario(name)
    results["meta"]["wall_clock_seconds"] = round(time.time() - started, 1)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "detection_quality.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out_path} in {results['meta']['wall_clock_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
