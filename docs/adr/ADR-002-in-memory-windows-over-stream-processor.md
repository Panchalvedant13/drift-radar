# ADR-002: In-memory sliding windows with periodic snapshot over Kafka plus a stream processor

Status: accepted
Date: 2026-07-31

## Context

The sidecar must maintain per-feature sliding windows over recent production
rows and evaluate detectors on them. The obvious "scalable" design is a log
(Kafka) feeding a stream processor (Flink, Faust, or a consumer group)
with windowed state, and the sidecar merely publishing.

The deployment profile this project targets is: one radar per model service,
deployed as a sidecar or adjacent container, monitoring up to 100 feature
streams (Settings.max_features) with windows of a few thousand rows. At
window 2000 and 100 features, worst-case resident window state is on the
order of a few megabytes.

## Options

1. In-memory deques per feature inside the sidecar process, with periodic
   JSON snapshot to disk for restart survival.
2. Redis-backed windows (external state, sidecar stays stateless).
3. Kafka topic plus a stream-processing job maintaining windowed aggregates.

## Decision

Option 1, deliberately boring. collections.deque with maxlen gives O(1)
append and eviction; the categorical window keeps an incrementally updated
count table so reads are O(categories). A snapshot (driftradar/radar.py,
atomic write via os.replace) runs every snapshot_every_evals evaluations
when DRIFTRADAR_SNAPSHOT_PATH is set, and is restored on boot.

Reasons:

- The state fits in single-digit megabytes; a distributed log for that is
  operational overhead with no measured benefit.
- The sidecar already sits on the request path of exactly one model service;
  its failure domain is that service, not a shared cluster.
- Measured on 2 vCPU: 11,340 rows/sec sustained ingest at concurrency 4
  (benchmark/results/load_test.json), far above the traffic of the target
  deployment profile.
- Losing at most snapshot_every_evals evaluations of window state on a crash
  is acceptable for a monitor: it re-fills within min_window rows and says
  INSUFFICIENT_DATA rather than guessing (README, Failure Modes).

## Consequences

- A hard restart loses up to the last snapshot interval of window state and
  any un-snapshotted alert latches. Detection resumes after min_window fresh
  rows per stream.
- One process, one model service: no cross-replica aggregation. If the model
  service scales horizontally, each replica gets its own radar and alarms are
  per-replica.

Trigger to move to option 3: any of (a) more than roughly 500 monitored
streams or windows above 100k rows where snapshot writes become a latency
hazard, (b) a requirement to aggregate windows across many model replicas
into one decision, or (c) a requirement that no ingested row is ever lost
across restarts. At that point the detectors and correction layer port
unchanged; only the windowing moves into the stream processor.
