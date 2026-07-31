"""Synthetic credit-scoring stream generator for the detection experiment.

Everything here is simulated and labelled as such. The generator models a
consumer credit application stream with 5 numeric features, 3 categorical
features and a model score, then injects documented drifts at known rows so
detection latency and false-positive rate can be measured against ground
truth.

Baseline distributions (drift-free):
  income            lognormal(mu=10.5, sigma=0.6), yearly income in currency units
  age               normal(mu=42, sigma=12), clipped to [18, 90]
  debt_to_income    beta(2, 8)
  utilization       beta(2, 5), revolving credit utilization
  tenure_months     exponential(scale=36), months at current employer
  employment        {salaried 0.55, self_employed 0.25, contract 0.15, unemployed 0.05}
  region            {north 0.30, south 0.30, east 0.25, west 0.15}
  channel           {web 0.60, branch 0.25, broker 0.15}

The model score is a logistic function of standardized features plus noise,
mimicking a probability-of-default score in [0, 1].
"""

from __future__ import annotations

import math

import numpy as np

EMPLOYMENT = ["salaried", "self_employed", "contract", "unemployed"]
EMPLOYMENT_P = [0.55, 0.25, 0.15, 0.05]
REGION = ["north", "south", "east", "west"]
REGION_P = [0.30, 0.30, 0.25, 0.15]
CHANNEL = ["web", "branch", "broker"]
CHANNEL_P = [0.60, 0.25, 0.15]

NUMERIC_FEATURES = ["income", "age", "debt_to_income", "utilization", "tenure_months"]
CATEGORICAL_FEATURES = ["employment", "region", "channel"]


class CreditStream:
    """Drift-free by default; drift knobs are explicit constructor arguments."""

    def __init__(
        self,
        seed: int,
        income_mu: float = 10.5,
        utilization_a: float = 2.0,
        utilization_b: float = 5.0,
        age_mu: float = 42.0,
        employment_p: list[float] | None = None,
        score_shift: float = 0.0,
    ):
        self.rng = np.random.default_rng(seed)
        self.income_mu = income_mu
        self.utilization_a = utilization_a
        self.utilization_b = utilization_b
        self.age_mu = age_mu
        self.employment_p = employment_p or EMPLOYMENT_P
        self.score_shift = score_shift

    def row(self) -> dict:
        rng = self.rng
        income = float(rng.lognormal(self.income_mu, 0.6))
        age = float(np.clip(rng.normal(self.age_mu, 12), 18, 90))
        dti = float(rng.beta(2, 8))
        util = float(rng.beta(self.utilization_a, self.utilization_b))
        tenure = float(rng.exponential(36))
        employment = str(rng.choice(EMPLOYMENT, p=self.employment_p))
        region = str(rng.choice(REGION, p=REGION_P))
        channel = str(rng.choice(CHANNEL, p=CHANNEL_P))
        # probability-of-default style score: worse utilization and dti raise it
        z = (
            -1.2
            + 2.5 * dti
            + 1.8 * util
            - 0.4 * (math.log(max(income, 1.0)) - 10.5)
            - 0.01 * (age - 42)
            + (0.8 if employment == "unemployed" else 0.0)
            + float(rng.normal(0, 0.35))
            + self.score_shift
        )
        score = 1.0 / (1.0 + math.exp(-z))
        return {
            "features": {
                "income": income,
                "age": age,
                "debt_to_income": dti,
                "utilization": util,
                "tenure_months": tenure,
                "employment": employment,
                "region": region,
                "channel": channel,
            },
            "prediction": score,
        }

    def batch(self, n: int) -> list[dict]:
        return [self.row() for _ in range(n)]


def reference_payload(seed: int = 0, n: int = 5000) -> dict:
    """Training-time snapshot drawn from the drift-free distribution."""
    stream = CreditStream(seed=seed)
    rows = stream.batch(n)
    numeric = {f: [r["features"][f] for r in rows] for f in NUMERIC_FEATURES}
    categorical = {f: [r["features"][f] for r in rows] for f in CATEGORICAL_FEATURES}
    predictions = [r["prediction"] for r in rows]
    return {"numeric": numeric, "categorical": categorical, "predictions": predictions}


DRIFT_SCENARIOS = {
    # name: (description, kwargs applied to CreditStream after the change point)
    "mean_shift": (
        "income log-mean shifts from 10.5 to 10.8 (about 35 percent median income jump)",
        {"income_mu": 10.8},
    ),
    "variance_change": (
        "utilization beta(2,5) becomes beta(0.7,1.75): same mean 0.286, variance x2.4",
        {"utilization_a": 0.7, "utilization_b": 1.75},
    ),
    "category_mix_shift": (
        "employment mix moves from (55/25/15/5) to (35/30/20/15) percent",
        {"employment_p": [0.35, 0.30, 0.20, 0.15]},
    ),
    "prediction_shift": (
        "score logit shifts by +0.5, models an upstream scoring regression",
        {"score_shift": 0.5},
    ),
}


class GradualDriftStream(CreditStream):
    """age mean creeps by +0.35 per batch after the change point (gradual drift)."""

    def __init__(self, seed: int):
        super().__init__(seed=seed)
        self.drifting = False

    def start_drift(self) -> None:
        self.drifting = True

    def advance_batch(self) -> None:
        if self.drifting:
            self.age_mu += 0.35
