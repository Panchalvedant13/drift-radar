import pytest

from driftradar.config import Settings
from driftradar.radar import DriftRadar, NoReferenceError, SchemaError
from tests.conftest import make_reference


def make_radar(settings, rng):
    radar = DriftRadar(settings)
    radar.register_reference(**make_reference(rng))
    return radar


def stream_rows(rng, n, income_mu=10.5, employment_p=None):
    employment_p = employment_p or [0.55, 0.25, 0.15, 0.05]
    rows = []
    for _ in range(n):
        rows.append({
            "features": {
                "income": float(rng.lognormal(income_mu, 0.6)),
                "utilization": float(rng.beta(2, 5)),
                "employment": str(rng.choice(
                    ["salaried", "self_employed", "contract", "unemployed"], p=employment_p
                )),
            },
            "prediction": float(rng.beta(2, 8)),
        })
    return rows


def test_log_before_reference_raises(settings):
    radar = DriftRadar(settings)
    with pytest.raises(NoReferenceError):
        radar.log_rows([{"features": {"income": 1.0}}])


def test_unknown_feature_rejected(settings, rng):
    radar = make_radar(settings, rng)
    with pytest.raises(SchemaError):
        radar.log_rows([{"features": {"not_a_feature": 1.0}}])


def test_reference_requires_min_window(settings):
    radar = DriftRadar(settings)
    with pytest.raises(SchemaError):
        radar.register_reference(numeric={"income": [1.0, 2.0]})


def test_too_many_features_rejected(rng):
    settings = Settings(max_features=1, min_window=10)
    radar = DriftRadar(settings)
    with pytest.raises(SchemaError):
        radar.register_reference(numeric={
            "a": rng.normal(0, 1, 50).tolist(),
            "b": rng.normal(0, 1, 50).tolist(),
        })


def test_stable_stream_stays_ok(settings, rng):
    radar = make_radar(settings, rng)
    for _ in range(4):
        radar.log_rows(stream_rows(rng, 200))
    assert radar.status()["overall"] in ("OK", "WARN")
    assert radar.status()["overall"] != "ALARM"


def test_mean_shift_alarms(settings, rng):
    radar = make_radar(settings, rng)
    radar.log_rows(stream_rows(rng, 400))
    transitions = []
    for _ in range(6):
        out = radar.log_rows(stream_rows(rng, 200, income_mu=11.2))
        transitions.extend(out["transitions"])
    status = radar.status()
    assert status["features"]["income"]["state"] == "ALARM"
    assert any(t["feature"] == "income" and t["to"] == "ALARM" for t in transitions)


def test_category_shift_alarms(settings, rng):
    radar = make_radar(settings, rng)
    radar.log_rows(stream_rows(rng, 400))
    for _ in range(6):
        radar.log_rows(stream_rows(rng, 200, employment_p=[0.20, 0.30, 0.30, 0.20]))
    assert radar.status()["features"]["employment"]["state"] == "ALARM"


def test_insufficient_data_reported(settings, rng):
    radar = make_radar(settings, rng)
    radar.log_rows(stream_rows(rng, 50))
    radar.evaluate()
    status = radar.status()
    assert status["features"]["income"]["state"] == "INSUFFICIENT_DATA"


def test_nan_values_skipped(settings, rng):
    radar = make_radar(settings, rng)
    radar.log_rows([{
        "features": {"income": float("nan"), "utilization": 0.5, "employment": "salaried"},
        "prediction": None,
    }])
    assert radar.status()["rows_seen"] == 1


def test_snapshot_restore_roundtrip(tmp_path, rng):
    settings = Settings(
        window_size=500, min_window=100, eval_interval=200,
        snapshot_path=str(tmp_path / "state.json"), snapshot_every_evals=1,
    )
    radar = make_radar(settings, rng)
    radar.log_rows(stream_rows(rng, 400, income_mu=11.5))
    radar.log_rows(stream_rows(rng, 200, income_mu=11.5))
    radar.snapshot()
    before = radar.status()

    radar2 = DriftRadar(settings)
    assert radar2.restore()
    after = radar2.status()
    assert after["rows_seen"] == before["rows_seen"]
    assert radar2.machine_states() == radar.machine_states()


def test_restore_missing_file_returns_false(tmp_path):
    settings = Settings(snapshot_path=str(tmp_path / "missing.json"))
    assert DriftRadar(settings).restore() is False


def test_machine_states_values(settings, rng):
    radar = make_radar(settings, rng)
    states = radar.machine_states()
    assert set(states.values()) <= {0, 1, 2}
    assert "income" in states and "__prediction__" in states


def test_reference_summary_shape(settings, rng):
    radar = DriftRadar(settings)
    summary = radar.register_reference(**make_reference(rng))
    assert summary["numeric_features"] == ["income", "utilization"]
    assert summary["categorical_features"] == ["employment"]
    assert summary["monitors_predictions"] is True


def test_reference_subsamples_large_inputs(rng):
    settings = Settings(max_reference_sample=300, min_window=100)
    radar = DriftRadar(settings)
    radar.register_reference(numeric={"x": rng.normal(0, 1, 5000).tolist()})
    assert len(radar._ref_numeric["x"]) == 300


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("DRIFTRADAR_ALPHA", "0.01")
    monkeypatch.setenv("DRIFTRADAR_CORRECTION", "bonferroni")
    s = Settings.load()
    assert s.alpha == 0.01
    assert s.correction == "bonferroni"


def test_config_rejects_bad_correction():
    with pytest.raises(ValueError):
        Settings(correction="fdr_magic")


def test_config_yaml_file(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("window_size: 123\nalpha: 0.1\n")
    monkeypatch.setenv("DRIFTRADAR_CONFIG", str(cfg))
    s = Settings.load()
    assert s.window_size == 123
    assert s.alpha == 0.1


def test_gradual_drift_eventually_alarms(rng):
    settings = Settings(window_size=1000, min_window=200, eval_interval=250)
    radar = DriftRadar(settings)
    radar.register_reference(numeric={"x": rng.normal(0, 1, 3000).tolist()})
    alarmed_at = None
    for step in range(40):
        mu = 0.05 * step  # slow creep
        rows = [{"features": {"x": float(v)}} for v in rng.normal(mu, 1, 250)]
        out = radar.log_rows(rows)
        if any(t["to"] == "ALARM" for t in out["transitions"]):
            alarmed_at = step
            break
    assert alarmed_at is not None, "gradual drift never alarmed"


def test_batch_with_bad_row_is_rejected_atomically(settings, rng):
    """A validation error anywhere in the batch must ingest nothing."""
    radar = make_radar(settings, rng)
    good = stream_rows(rng, 3)
    bad = [{"features": {"income": 100.0}}, {"features": {"nope": 1.0}}]
    with pytest.raises(SchemaError):
        radar.log_rows(good + bad)
    assert radar.status()["rows_seen"] == 0


def test_non_numeric_value_rejected_with_row_index(settings, rng):
    radar = make_radar(settings, rng)
    with pytest.raises(SchemaError, match="row 0"):
        radar.log_rows([{"features": {"income": "not-a-number"}}])
    assert radar.status()["rows_seen"] == 0
