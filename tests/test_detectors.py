import numpy as np
import pytest

from driftradar import detectors


def test_ks_detects_mean_shift(rng):
    ref = rng.normal(0, 1, 2000)
    shifted = rng.normal(1.0, 1, 1000)
    res = detectors.ks_numeric("f", ref, shifted)
    assert res.p_value < 1e-6


def test_ks_same_distribution_high_p(rng):
    ref = rng.normal(0, 1, 2000)
    same = rng.normal(0, 1, 1000)
    res = detectors.ks_numeric("f", ref, same)
    assert res.p_value > 0.01


def test_ks_rejects_tiny_samples():
    with pytest.raises(ValueError):
        detectors.ks_numeric("f", np.array([1.0]), np.array([2.0, 3.0]))


def test_chi2_detects_mix_shift():
    ref = {"a": 700, "b": 200, "c": 100}
    cur = {"a": 300, "b": 500, "c": 200}
    res = detectors.chi2_categorical("f", ref, cur)
    assert res.p_value < 1e-6
    assert res.psi is not None and res.psi > 0.1


def test_chi2_handles_category_missing_from_current():
    ref = {"a": 500, "b": 400, "c": 100}
    cur = {"a": 520, "b": 480}  # "c" absent in live window
    res = detectors.chi2_categorical("f", ref, cur)
    assert 0.0 <= res.p_value <= 1.0


def test_chi2_handles_new_category_in_current():
    ref = {"a": 500, "b": 500}
    cur = {"a": 480, "b": 470, "new_code": 50}
    res = detectors.chi2_categorical("f", ref, cur)
    assert res.p_value < 0.05


def test_chi2_empty_counts_raise():
    with pytest.raises(ValueError):
        detectors.chi2_categorical("f", {}, {"a": 1})


def test_psi_zero_for_identical():
    counts = {"a": 500, "b": 300, "c": 200}
    assert detectors.psi_categorical(counts, counts) == pytest.approx(0.0, abs=1e-9)


def test_psi_numeric_grows_with_shift(rng):
    ref = rng.normal(0, 1, 5000)
    small = detectors.psi_numeric(ref, rng.normal(0.1, 1, 2000))
    big = detectors.psi_numeric(ref, rng.normal(1.5, 1, 2000))
    assert big > small


def test_psi_numeric_constant_reference():
    ref = np.full(1000, 3.14)
    assert detectors.psi_numeric(ref, np.full(500, 3.14)) == 0.0
