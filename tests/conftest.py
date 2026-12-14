"""Shared fixtures for the volatility regime classifier test suite."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from volatility_regime_classifier import (
    VRCConfig,
    VolatilityRegimeClassifier,
    _generate_synthetic_vix_data,
)


@pytest.fixture
def default_config():
    return VRCConfig()


@pytest.fixture
def classifier(default_config):
    return VolatilityRegimeClassifier(default_config)


@pytest.fixture
def synthetic_df():
    return _generate_synthetic_vix_data(n=500, seed=42)


@pytest.fixture
def contango_df():
    """Normal contango: slope ~0.15-0.35, well above flat threshold of 0.05."""
    rng = np.random.default_rng(7)
    n = 30
    dates = pd.bdate_range("2023-01-03", periods=n)
    vix   = 16.0 + rng.uniform(-0.4, 0.4, n)
    vix9d = vix - rng.uniform(1.0, 2.0, n)
    vix3m = vix + rng.uniform(0.8, 1.5, n)
    vix6m = vix + rng.uniform(2.0, 3.5, n)
    return pd.DataFrame({
        "vix9d": np.round(vix9d, 2),
        "vix":   np.round(vix, 2),
        "vix3m": np.round(vix3m, 2),
        "vix6m": np.round(vix6m, 2),
        "signal": rng.normal(0, 1, n),
    }, index=dates)


@pytest.fixture
def backwardation_df():
    """VIX9D > VIX -- explicit inversion."""
    rng = np.random.default_rng(3)
    n = 20
    dates = pd.bdate_range("2023-01-03", periods=n)
    vix   = 25.0 + rng.uniform(-1, 1, n)
    vix9d = vix + rng.uniform(1, 4, n)
    vix3m = vix - rng.uniform(0.5, 2, n)
    vix6m = vix - rng.uniform(1, 3, n)
    return pd.DataFrame({
        "vix9d": np.round(vix9d, 2),
        "vix":   np.round(vix, 2),
        "vix3m": np.round(vix3m, 2),
        "vix6m": np.round(vix6m, 2),
        "signal": np.zeros(n),
    }, index=dates)


@pytest.fixture
def flat_df():
    """Flat structure: ts_slope near zero (< 0.05)."""
    rng = np.random.default_rng(11)
    n = 20
    dates = pd.bdate_range("2023-01-03", periods=n)
    vix   = 18.0 + rng.uniform(-0.5, 0.5, n)
    vix9d = vix - rng.uniform(0.0, 0.2, n)
    vix3m = vix + rng.uniform(0.0, 0.2, n)
    vix6m = vix + rng.uniform(0.0, 0.4, n)
    return pd.DataFrame({
        "vix9d": np.round(vix9d, 2),
        "vix":   np.round(vix, 2),
        "vix3m": np.round(vix3m, 2),
        "vix6m": np.round(vix6m, 2),
        "signal": np.zeros(n),
    }, index=dates)
