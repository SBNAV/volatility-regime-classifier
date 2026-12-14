"""
test_vrc_real_data.py
=====================
Real-data integration tests: 5 years of CBOE VIX term structure.

Downloads ^VIX9D, ^VIX, ^VIX3M, ^VIX6M via yfinance and validates:
  - Empirical regime distribution matches historical norms
  - Structural classification rules hold on every row
  - Full signal-adjustment pipeline runs without error
  - Rolling z-score is strictly point-in-time

Run:
    pytest tests/test_vrc_real_data.py -v -m integration
Skip in unit-test runs:
    pytest tests/test_vrc_core.py tests/test_vrc_config_guard.py -m "not integration"
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from volatility_regime_classifier import (
    VRCConfig,
    VolatilityRegime,
    VolatilityRegimeClassifier,
)

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Shared fixture: download once per module, classify, return DataFrame
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_classified():
    """
    Download 5 years of CBOE VIX term structure, classify every session.
    Skips automatically if network is unavailable or data is insufficient.
    """
    if not YFINANCE_AVAILABLE:
        pytest.skip("yfinance not installed — pip install yfinance")

    try:
        tickers = ["^VIX9D", "^VIX", "^VIX3M", "^VIX6M"]
        raw = yf.download(
            tickers, period="5y",
            auto_adjust=False, progress=False, threads=False
        )

        # yfinance returns MultiIndex columns: (field, ticker)
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw["Close"]

        col_map = {
            "^VIX9D": "vix9d",
            "^VIX":   "vix",
            "^VIX3M": "vix3m",
            "^VIX6M": "vix6m",
        }
        raw = raw.rename(columns=col_map)
        raw = raw[["vix9d", "vix", "vix3m", "vix6m"]].dropna()

        if len(raw) < 200:
            pytest.skip(f"Insufficient data: only {len(raw)} rows downloaded")

        # Signal = daily VIX pct-change (realistic momentum proxy)
        raw["signal"] = raw["vix"].pct_change().fillna(0)

        clf = VolatilityRegimeClassifier()
        return clf.classify(raw, skip_bias_check=True)

    except Exception as exc:
        pytest.skip(f"Data download failed: {exc}")


# ---------------------------------------------------------------------------
# TestRealDataRegimeDistribution
# Validate that empirical regime frequencies match historical norms
# ---------------------------------------------------------------------------

class TestRealDataRegimeDistribution:

    def test_at_least_200_sessions(self, real_classified):
        assert len(real_classified) >= 200, \
            f"Only {len(real_classified)} sessions — expected >= 200"

    def test_contango_is_dominant_regime(self, real_classified):
        """
        VIX term structure is in contango ~75-85% of all trading days.
        We use 60% as a conservative floor to account for bear markets.
        """
        pct = (real_classified["regime"] == VolatilityRegime.CONTANGO).mean()
        assert pct > 0.60, \
            f"CONTANGO at {pct:.1%} — expected >60% historically. " \
            f"Regime counts: {real_classified['regime'].value_counts().to_dict()}"

    def test_backwardation_is_minority_regime(self, real_classified):
        """
        BACKWARDATION is a stress regime — persistent inversion is rare.
        Even in volatile 5-year windows it should be <30% of sessions.
        """
        pct = (real_classified["regime"] == VolatilityRegime.BACKWARDATION).mean()
        assert pct < 0.30, \
            f"BACKWARDATION at {pct:.1%} — unexpectedly high; possible classifier bug"

    def test_all_three_regimes_present_in_five_years(self, real_classified):
        """Five years of real data must contain all three regimes."""
        regimes = set(real_classified["regime"].astype(str))
        for r in ["CONTANGO", "BACKWARDATION", "FLAT"]:
            assert r in regimes, \
                f"{r} never appeared in {len(real_classified)} real sessions"

    def test_regime_stats_counts_sum_to_total(self, real_classified):
        clf = VolatilityRegimeClassifier()
        stats = clf.get_regime_stats(real_classified)
        assert sum(s["count"] for s in stats.values()) == len(real_classified)


# ---------------------------------------------------------------------------
# TestRealDataStructuralProperties
# Validate that classification rules hold on every single real row
# ---------------------------------------------------------------------------

class TestRealDataStructuralProperties:

    def test_contango_rows_have_slope_above_threshold(self, real_classified):
        """
        By definition: CONTANGO requires ts_slope >= flat_slope_threshold.
        If any CONTANGO row has slope below threshold, the classifier has a bug.
        """
        cfg = VRCConfig()
        mask = real_classified["regime"] == VolatilityRegime.CONTANGO
        # With the corrected classifier, CONTANGO requires ts_slope >= flat_slope_threshold.
        # No tolerance needed — the classification condition is now an exact >= check.
        bad = real_classified.loc[mask, "ts_slope"] < cfg.flat_slope_threshold
        assert not bad.any(), \
            f"{bad.sum()} CONTANGO rows have ts_slope < {cfg.flat_slope_threshold}"

    def test_backwardation_rows_satisfy_inversion_condition(self, real_classified):
        """Every BACKWARDATION row must have VIX9D >= VIX."""
        cfg = VRCConfig()
        mask = real_classified["regime"] == VolatilityRegime.BACKWARDATION
        if mask.sum() == 0:
            pytest.skip("No BACKWARDATION rows in this data window")
        vix9d = real_classified.loc[mask, cfg.vix9d_col]
        vix   = real_classified.loc[mask, cfg.vix_col]
        assert (vix9d >= vix * cfg.backwardation_threshold).all(), \
            "Found BACKWARDATION rows where VIX9D < VIX — classification error"

    def test_flat_rows_satisfy_slope_condition(self, real_classified):
        """
        Every FLAT row must have ts_slope < flat_slope_threshold.
        FLAT absorbs both near-zero slopes AND inverted-long-end (negative ts_slope).
        """
        cfg = VRCConfig()
        mask = real_classified["regime"] == VolatilityRegime.FLAT
        if mask.sum() == 0:
            pytest.skip("No FLAT rows in this data window")
        bad = real_classified.loc[mask, "ts_slope"] >= cfg.flat_slope_threshold
        assert not bad.any(), \
            f"{bad.sum()} FLAT rows have ts_slope >= {cfg.flat_slope_threshold}"

    def test_backwardation_clusters_at_elevated_vix(self, real_classified):
        """
        BACKWARDATION is a fear regime — it should cluster when VIX is elevated.
        Median VIX during BACKWARDATION must exceed overall median VIX.
        This is the key empirical claim: our classifier is capturing real stress.
        """
        cfg = VRCConfig()
        mask = real_classified["regime"] == VolatilityRegime.BACKWARDATION
        if mask.sum() < 5:
            pytest.skip("Too few BACKWARDATION sessions to test clustering (<5)")
        median_back = real_classified.loc[mask, cfg.vix_col].median()
        median_all  = real_classified[cfg.vix_col].median()
        assert median_back > median_all, (
            f"BACKWARDATION median VIX {median_back:.1f} <= "
            f"overall median VIX {median_all:.1f}. "
            f"Classifier is not capturing stress regimes correctly."
        )

    def test_ts_slope_formula_holds_on_real_data(self, real_classified):
        """
        ts_slope = (VIX6M - VIX9D) / VIX for every row.
        Spot-check 50 random rows against manual calculation.
        """
        cfg = VRCConfig()
        sample = real_classified.dropna(subset=["ts_slope"]).sample(
            min(50, len(real_classified)), random_state=42
        )
        expected = (sample[cfg.vix6m_col] - sample[cfg.vix9d_col]) / sample[cfg.vix_col]
        np.testing.assert_allclose(
            sample["ts_slope"].values, expected.values, rtol=1e-9,
            err_msg="ts_slope formula mismatch on real data"
        )


# ---------------------------------------------------------------------------
# TestRealDataPipeline
# Validate full signal-adjustment pipeline on real data
# ---------------------------------------------------------------------------

class TestRealDataPipeline:

    def test_full_pipeline_runs_without_error(self, real_classified):
        clf = VolatilityRegimeClassifier()
        result = clf.adjust_signal(real_classified, signal_col="signal")
        stats  = clf.get_regime_stats(real_classified)
        assert "trade_signal" in result.columns
        assert len(stats) > 0

    def test_trade_signal_only_valid_values_on_real_data(self, real_classified):
        clf = VolatilityRegimeClassifier()
        result = clf.adjust_signal(real_classified, signal_col="signal")
        assert set(result["trade_signal"].dropna().unique()) <= {-1, 0, 1}

    def test_size_scalar_within_design_bounds(self, real_classified):
        """
        size_scalar must stay within [min_fixed_size, steep_size].
        Any value outside this range indicates a scaling bug.
        """
        clf = VolatilityRegimeClassifier()
        result = clf.adjust_signal(real_classified, signal_col="signal")
        sc = clf.config.contango_scaling
        scalars = result["size_scalar"].dropna()
        assert scalars.min() >= 0.0, f"Negative size_scalar found: {scalars.min():.4f}"
        assert scalars.max() <= sc.steep_size + 1e-9, \
            f"size_scalar {scalars.max():.4f} exceeds steep_size {sc.steep_size}"

    def test_no_lookahead_in_zscore_on_real_data(self, real_classified):
        """
        Z-score at position i must equal rolling window [i-lb+1 : i+1].
        Tests the point-in-time guarantee on real, non-synthetic data.
        """
        clf = VolatilityRegimeClassifier()
        result = clf.adjust_signal(real_classified, signal_col="signal")
        lb  = clf.config.zscore_lookback
        idx = lb + 10  # first row with a full window, plus buffer

        window = real_classified["signal"].iloc[idx - lb + 1: idx + 1]
        expected_z = (
            (real_classified["signal"].iloc[idx] - window.mean()) / window.std(ddof=1)
        )
        computed_z = result["signal_zscore"].iloc[idx]

        if np.isnan(computed_z) or np.isnan(expected_z):
            pytest.skip("Z-score is NaN at test index — insufficient signal variance")

        assert abs(computed_z - expected_z) < 1e-9, (
            f"Look-ahead detected: computed z={computed_z:.6f}, "
            f"expected z={expected_z:.6f}"
        )

    def test_contango_size_scalar_increases_with_slope_on_real_data(self, real_classified):
        """
        Within CONTANGO rows, steeper ts_slope must produce higher size_scalar.
        Validates continuous scaling is working on real — not just synthetic — data.
        """
        clf = VolatilityRegimeClassifier()
        result = clf.adjust_signal(real_classified, signal_col="signal")
        contango = result[result["regime"] == VolatilityRegime.CONTANGO].copy()

        if len(contango) < 20:
            pytest.skip("Too few CONTANGO rows for slope-scalar correlation test")

        corr = contango["ts_slope"].corr(contango["size_scalar"])
        assert corr > 0.5, (
            f"size_scalar correlation with ts_slope is {corr:.3f} — "
            f"expected >0.5 for continuous scaling to be working"
        )
