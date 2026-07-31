"""Ingestion throughput and latency benchmark against the running sidecar.

Starts nothing itself: expects uvicorn serving driftradar on --url. An asyncio
client fires POST /log batches (100 rows each) at fixed concurrency levels and
records per-request wall latency. Reports p50/p95/p99 and sustained rows/sec
per step.

Run:
  venv/bin/uvicorn 'driftradar.service:create_app' --factory --port 8000 &
  venv/bin/python benchmark/load_test.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generator import CreditStream, reference_payload  # noqa: E402

BATCH_ROWS = 100
DURATION_S = 20.0
CONCURRENCY_STEPS = [4, 16, 64]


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
                errors.append(f"{resp.status_code}")
        except httpx.HTTPError as exc:
            errors.append(type(exc).__name__)
    return rows


async def run_step(url: str, concurrency: int, payloads: list[dict]) -> dict:
    latencies: list[float] = []
    errors: list[str] = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        start = time.perf_counter()
        deadline = start + DURATION_S
        totals = await asyncio.gather(*[
            worker(client, url, payloads, deadline, latencies, errors)
            for _ in range(concurrency)
        ])
        elapsed = time.perf_counter() - start
    total_rows = sum(totals)
    return {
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


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    async with httpx.AsyncClient(timeout=60.0) as client:
        health = await client.get(args.url + "/health")
        health.raise_for_status()
        ref = await client.post(args.url + "/reference", json=reference_payload(seed=0, n=5000))
        assert ref.status_code == 201, ref.text

    stream = CreditStream(seed=99)
    payloads = [{"rows": stream.batch(BATCH_ROWS)} for _ in range(50)]

    results = {
        "meta": {
            "generated_by": "benchmark/load_test.py",
            "environment": "2 vCPU, 4GB shared container",
            "server": "uvicorn, single worker",
            "batch_rows": BATCH_ROWS,
            "duration_per_step_s": DURATION_S,
            "payload": "8 features (5 numeric, 3 categorical) plus prediction per row",
        },
        "steps": [],
    }
    for concurrency in CONCURRENCY_STEPS:
        # short warmup
        await run_step_warmup(args.url, payloads)
        step = await run_step(args.url, concurrency, payloads)
        results["steps"].append(step)
        print(json.dumps(step), flush=True)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "load_test.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {out_path}", flush=True)


async def run_step_warmup(url: str, payloads: list[dict]) -> None:
    async with httpx.AsyncClient(timeout=30.0) as client:
        for i in range(10):
            await client.post(url + "/log", json=payloads[i % len(payloads)])


if __name__ == "__main__":
    asyncio.run(main())
