"""Configuration for driftradar.

Settings resolve in priority order: explicit kwargs, environment variables
prefixed DRIFTRADAR_, values from an optional YAML file pointed to by
DRIFTRADAR_CONFIG, then defaults.
"""

from __future__ import annotations

import os
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

ENV_PREFIX = "DRIFTRADAR_"


class Settings(BaseModel):
    """Runtime settings for the radar and sidecar service."""

    window_size: int = Field(default=2000, gt=0, description="Sliding window length per feature")
    min_window: int = Field(
        default=200, gt=0, description="Minimum rows in a window before tests run"
    )
    alpha: float = Field(default=0.05, gt=0, lt=1, description="Alert budget per evaluation")
    correction: str = Field(
        default="bh", description="Multiple testing correction: bh, bonferroni or none"
    )
    psi_warn: float = Field(default=0.10, ge=0, description="PSI level that raises WARN")
    psi_alarm: float = Field(default=0.25, ge=0, description="PSI level treated as severe")
    alarm_consecutive: int = Field(
        default=2, gt=0, description="Consecutive rejections before WARN escalates to ALARM"
    )
    clear_consecutive: int = Field(
        default=3, gt=0, description="Consecutive clean evaluations before state de-escalates"
    )
    confirm_window_fraction: float = Field(
        default=0.5, ge=0, le=1,
        description="Fraction of the window that must refresh with fresh rows between "
                    "entering WARN and escalating to ALARM (0 disables confirmation)",
    )
    eval_interval: int = Field(
        default=500, gt=0, description="Evaluate detectors every N ingested rows"
    )
    max_reference_sample: int = Field(
        default=5000, gt=0, description="Maximum stored reference values per numeric feature"
    )
    max_features: int = Field(
        default=100, gt=0, description="Hard cap on monitored features (cardinality guard)"
    )
    max_categories: int = Field(
        default=50, gt=0, description="Hard cap on categories per categorical feature"
    )
    snapshot_path: str = Field(
        default="", description="If set, radar state is snapshotted to this file"
    )
    snapshot_every_evals: int = Field(
        default=5, gt=0, description="Snapshot after every N evaluations when snapshot_path set"
    )
    log_level: str = Field(default="INFO")

    @field_validator("correction")
    @classmethod
    def _check_correction(cls, v: str) -> str:
        v = v.lower()
        if v not in {"bh", "bonferroni", "none"}:
            raise ValueError("correction must be one of: bh, bonferroni, none")
        return v

    @classmethod
    def load(cls, **overrides: Any) -> Settings:
        """Build settings from config file, environment and explicit overrides."""
        data: dict[str, Any] = {}
        cfg_path = os.environ.get(ENV_PREFIX + "CONFIG", "")
        if cfg_path:
            with open(cfg_path, encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"config file {cfg_path} must contain a mapping")
            data.update(loaded)
        for name in cls.model_fields:
            env_val = os.environ.get(ENV_PREFIX + name.upper())
            if env_val is not None:
                data[name] = env_val
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)
