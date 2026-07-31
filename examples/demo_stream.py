"""End-to-end demo against a running sidecar.

Registers a reference, streams stable traffic, then injects an income mean
shift and polls /drift/status until the income stream alarms. Uses the same
simulated credit stream as the benchmarks (benchmark/generator.py).

Run:
  venv/bin/uvicorn --factory driftradar.service:create_app --port 8000 &
  venv/bin/python examples/demo_stream.py
"""

from __future__ import annotations

import os
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmark.generator import CreditStream, reference_payload  # noqa: E402

URL = os.environ.get("DRIFTRADAR_URL", "http://127.0.0.1:8000")
BATCH = 250


def main() -> None:
    client = httpx.Client(base_url=URL, timeout=30.0, trust_env=False)

    print("1. registering reference (5000 rows of training-time data)")
    resp = client.post("/reference", json=reference_payload(seed=0, n=5000))
    resp.raise_for_status()
    print(f"   monitored: {resp.json()}")

    print("2. streaming 10 stable batches of 250 rows")
    stable = CreditStream(seed=7)
    for _ in range(10):
        client.post("/log", json={"rows": stable.batch(BATCH)}).raise_for_status()
    status = client.get("/drift/status").json()
    print(f"   overall state after stable traffic: {status['overall']}")

    print("3. injecting drift: income log-mean 10.5 -> 10.8")
    drifted = CreditStream(seed=8, income_mu=10.8)
    for batch_idx in range(1, 31):
        client.post("/log", json={"rows": drifted.batch(BATCH)}).raise_for_status()
        status = client.get("/drift/status").json()
        income = status["features"].get("income", {})
        state = income.get("state", "?")
        p = income.get("p_value")
        p_txt = f"{p:.2e}" if isinstance(p, float) else "n/a"
        print(f"   batch {batch_idx:2d}: income state={state} p={p_txt} "
              f"overall={status['overall']}")
        if state == "ALARM":
            print(f"4. ALARM latched after {batch_idx} drifted batches "
                  f"({batch_idx * BATCH} rows). Check /metrics for the gauges.")
            break
        time.sleep(0.1)
    else:
        print("no alarm within 30 batches, something is wrong")
        sys.exit(1)


if __name__ == "__main__":
    main()
