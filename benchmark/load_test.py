"""Ingestion throughput and latency benchmark against the running sidecar.

Starts nothing itself: expects uvicorn serving driftradar on --url. An asyncio
client fires POST /log batches (100 rows each) at a fixed concurrency level
and records per-request wall latency. Reports p50/p95/p99 and sustained
rows/sec for the step, writing one partial file per step. `merge` combines
the steps into benchmark/results/load_test.json.

Run (per step, then merge):
  venv/bin/uvicorn --factory driftradar.service:create_app --port 8000 &
  venv/bin/python benchmark/load_test.py run --concurrency 4
  venv/bin/python benchmark/load_test.py run --concurrency 16
  venv/bin/python benchmark/load_test.py run --concurrency 64
  venv/bin/python benchmark/load_test.py merge
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import statistics
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generator import CreditStream, reference_payload  # noqa: E402

BATCH_ROWS = 100
DEFAULT_DURATION_S = 15.0
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PARTIAL_DIR = os.path.join(RESULTS_DIR, "partial_load")


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    idx = min(int(q * len(values)), len(values) - 1)
    return values[idx]


async def worker(client: httpx.AsyncClient, url: str, payloads: list[dict],
                 deadline: float, latencies: list[float], errors: list[str]) -> int:
    rows = 0
    i = 0
    while time.perf_counter() < deadline:
        payload = payloads[i % len(payloads)]
        i += 1
        t0 = time.perf_counter()
        try:
            resp = await client.post(url + "/log", json=payload)
            latency = time.perf_counter() - t0
            if resp.status_code == 200:
                latencies.append(latency)
                rows += BATCH_ROWS
            else:
                errors.append(str(resp.status_code))
        except httpx.HTTPError as exc:
            errors.append(type(exc).__name__)
    return rows


async def run_step(url: str, concurrency: int, duration: float) -> None:
    async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
        health = await client.get(url + "/health")
        health.raise_for_status()
        ref = await client.post(url + "/reference", json=reference_payload(seed=0, n=5000))
        assert ref.status_code == 201, ref.text

    stream = CreditStream(seed=99)
    payloads = [{"rows": stream.batch(BATCH_ROWS)} for _ in range(50)]

    latencies: list[float] = []
    errors: list[str] = []
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        # warmup
        for i in range(20):
            await client.post(url + "/log", json=payloads[i % len(payloads)])
        start = time.perf_counter()
        deadline = start + duration
        totals = await asyncio.gather(*[
            worker(client, url, payloads, deadline, latencies, errors)
            for _ in range(concurrency)
        ])
        elapsed = time.perf_counter() - start

    total_rows = sum(totals)
    step = {
        "concurrency": concurrency,
        "duration_s": round(elapsed, 2),
        "requests": len(latencies),
        "errors": len(errors),
        "rows_ingested": total_rows,
        "rows_per_sec": round(total_rows / elapsed, 1),
        "p50_ms": round(percentile(latencies, 0.50) * 1000, 2),
        "p95_ms": round(percentile(latencies, 0.95) * 1000, 2),
        "p99_ms": round(percentile(latencies, 0.99) * 1000, 2),
        "mean_ms": round(statistics.mean(latencies) * 1000, 2),
    }
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    path = os.path.join(PARTIAL_DIR, f"step_c{concurrency}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(step, fh, indent=2)
    print(json.dumps(step), flush=True)
    print(f"wrote {path}", flush=True)


def merge() -> None:
    steps = []
    for path in sorted(glob.glob(os.path.join(PARTIAL_DIR, "step_c*.json"))):
        with open(path, encoding="utf-8") as fh:
            steps.append(json.load(fh))
    steps.sort(key=lambda s: s["concurrency"])
    results = {
        "meta": {
            "generated_by": "benchmark/load_test.py",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": "2 vCPU, 4GB shared container",
            "server": "uvicorn, single worker, single process",
            "batch_rows": BATCH_ROWS,
            "payload": "8 features (5 numeric, 3 categorical) plus prediction per row",
            "note": "client and server share the same 2 vCPU container, so client "
                    "overhead is included in reported latencies",
        },
        "steps": steps,
    }
    out_path = os.path.join(RESULTS_DIR, "load_test.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--url", default="http://127.0.0.1:8000")
    p_run.add_argument("--concurrency", type=int, required=True)
    p_run.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    sub.add_parser("merge")
    args = parser.parse_args()
    if args.task == "run":
        asyncio.run(run_step(args.url, args.concurrency, args.duration))
    else:
        merge()


if __name__ == "__main__":
    main()
