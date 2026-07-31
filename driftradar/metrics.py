"""Prometheus metric definitions and update helpers.

Per-feature gauges are labelled by feature name. The feature count is capped
by Settings.max_features at reference registration, which bounds label
cardinality by construction.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

ROWS_INGESTED = Counter(
    "driftradar_rows_ingested_total", "Rows ingested via /log", registry=REGISTRY
)
BATCHES_INGESTED = Counter(
    "driftradar_batches_ingested_total", "Batches ingested via /log", registry=REGISTRY
)
INGEST_ERRORS = Counter(
    "driftradar_ingest_errors_total", "Rejected /log requests", ["reason"], registry=REGISTRY
)
LOG_LATENCY = Histogram(
    "driftradar_log_latency_seconds",
    "Server-side /log handling latency",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    registry=REGISTRY,
)
EVALUATIONS = Counter(
    "driftradar_evaluations_total", "Detector evaluation rounds", registry=REGISTRY
)
ALARMS = Counter(
    "driftradar_alarm_transitions_total",
    "Transitions into ALARM", ["feature"], registry=REGISTRY,
)
FEATURE_PVALUE = Gauge(
    "driftradar_feature_p_value", "Latest per-feature test p-value",
    ["feature", "kind"], registry=REGISTRY,
)
FEATURE_PSI = Gauge(
    "driftradar_feature_psi", "Latest per-feature PSI",
    ["feature", "kind"], registry=REGISTRY,
)
FEATURE_STATE = Gauge(
    "driftradar_feature_state", "Alert state (0 OK, 1 WARN, 2 ALARM)",
    ["feature"], registry=REGISTRY,
)
WINDOW_ROWS = Gauge(
    "driftradar_window_rows", "Rows currently in the live window",
    ["feature"], registry=REGISTRY,
)


def publish_status(status: dict, machine_states: dict[str, int]) -> None:
    """Push the latest evaluation results into the gauges."""
    for name, value in machine_states.items():
        FEATURE_STATE.labels(feature=name).set(value)
    for name, res in status.get("features", {}).items():
        if "p_value" in res:
            FEATURE_PVALUE.labels(feature=name, kind=res.get("kind", "numeric")).set(
                res["p_value"]
            )
            FEATURE_PSI.labels(feature=name, kind=res.get("kind", "numeric")).set(
                res.get("psi") or 0.0
            )
        WINDOW_ROWS.labels(feature=name).set(res.get("window_rows", 0))
