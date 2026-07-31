import numpy as np
import pytest

from driftradar.config import Settings


@pytest.fixture
def settings():
    return Settings(
        window_size=500,
        min_window=100,
        eval_interval=200,
        alarm_consecutive=2,
        clear_consecutive=3,
    )


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def make_reference(rng, n=1000):
    return {
        "numeric": {
            "income": rng.lognormal(10.5, 0.6, n).tolist(),
            "utilization": rng.beta(2, 5, n).tolist(),
        },
        "categorical": {
            "employment": rng.choice(
                ["salaried", "self_employed", "contract", "unemployed"],
                p=[0.55, 0.25, 0.15, 0.05], size=n,
            ).tolist(),
        },
        "predictions": rng.beta(2, 8, n).tolist(),
    }
