import numpy as np

from driftradar.correction import benjamini_hochberg, bonferroni, no_correction


def test_bonferroni_threshold():
    p = [0.001, 0.02, 0.04, 0.9]
    # threshold 0.05/4 = 0.0125
    assert bonferroni(p, 0.05) == [True, False, False, False]


def test_bh_step_up_rejects_block():
    # classic example: BH rejects more than Bonferroni, fewer than naive
    p = [0.01, 0.011, 0.012, 0.9, 0.8, 0.7, 0.6, 0.5]
    naive = no_correction(p, 0.05)
    bh = benjamini_hochberg(p, 0.05)
    bonf = bonferroni(p, 0.05)
    assert sum(naive) == 3
    assert bh[:3] == [True, True, True]
    assert sum(bh) == 3
    assert sum(bonf) == 0


def test_bh_preserves_order():
    p = [0.9, 0.0001, 0.5]
    assert benjamini_hochberg(p, 0.05) == [False, True, False]


def test_bh_empty():
    assert benjamini_hochberg([], 0.05) == []
    assert bonferroni([], 0.05) == []


def test_bh_controls_fdr_under_null():
    """Monte Carlo: under the global null, BH family-wise rejection rate <= alpha."""
    rng = np.random.default_rng(7)
    alpha = 0.05
    trials = 2000
    any_rejection = 0
    for _ in range(trials):
        p = rng.uniform(0, 1, 20).tolist()
        if any(benjamini_hochberg(p, alpha)):
            any_rejection += 1
    # under the global null BH controls FWER at alpha; allow Monte Carlo slack
    assert any_rejection / trials < alpha + 0.02


def test_naive_inflates_under_null():
    rng = np.random.default_rng(7)
    trials = 2000
    any_rejection = 0
    for _ in range(trials):
        p = rng.uniform(0, 1, 20).tolist()
        if any(no_correction(p, 0.05)):
            any_rejection += 1
    # 1 - 0.95^20 is about 0.64
    assert any_rejection / trials > 0.5
