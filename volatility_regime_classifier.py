"""
volatility_regime_classifier.py
================================
3-state VIX term structure classifier: BACKWARDATION, FLAT, CONTANGO.

BACKWARDATION : VIX9D >= VIX  (short-term fear exceeds spot)
FLAT          : ts_slope < flat_slope_threshold  (no term premium, or inverted long-end)
CONTANGO      : normal upward structure

Within CONTANGO, entry threshold and position size scale continuously
with ts_slope = (VIX6M - VIX9D) / VIX.  Steep slope => lower z_entry
(easier to enter mean-reversion) and higher size_scalar (more edge).

Bias guard: classification is strictly point-in-time from daily closes.

Usage:
    python volatility_regime_classifier.py   # built-in demo
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional
import warnings
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Regime enum  (3 real states + UNKNOWN)
# ---------------------------------------------------------------------------

class VolatilityRegime(str, Enum):
    BACKWARDATION = "BACKWARDATION"
    FLAT          = "FLAT"
    CONTANGO      = "CONTANGO"
    UNKNOWN       = "UNKNOWN"


# ---------------------------------------------------------------------------
# Fixed thresholds for BACKWARDATION, FLAT, UNKNOWN
# ---------------------------------------------------------------------------

@dataclass
class RegimeThresholds:
    """Fixed z-score thresholds for a single regime state."""
    z_entry:     float = 1.8
    z_exit:      float = 1.1
    size_scalar: float = 1.0

    def __post_init__(self):
        if self.z_entry <= 0:
            raise ValueError("z_entry must be positive")
        if self.z_exit <= 0:
            raise ValueError("z_exit must be positive")
        if self.z_exit >= self.z_entry:
            raise ValueError("z_exit must be < z_entry")
        if not (0.0 < self.size_scalar <= 2.0):
            raise ValueError("size_scalar must be in (0, 2]")


# ---------------------------------------------------------------------------
# Continuous scaling for CONTANGO
# ---------------------------------------------------------------------------

@dataclass
class ContangoScaling:
    """
    Linear interpolation of thresholds across ts_slope range inside CONTANGO.

    slope_factor = clip((ts_slope - flat_threshold) / (slope_max - flat_threshold), 0, 1)

    At slope_factor=0  (slope just above flat boundary): base_* values apply.
    At slope_factor=1  (slope at or beyond slope_max — steep contango): steep_* apply.

    Steep contango => lower z_entry (easier to enter mean-reversion trade)
                   => higher size_scalar (structural edge is large)
                   => lower z_exit (lock in profits faster)
    """
    base_z_entry:  float = 1.80
    steep_z_entry: float = 1.20
    base_z_exit:   float = 1.10
    steep_z_exit:  float = 0.75
    base_size:     float = 0.85
    steep_size:    float = 1.30

    def __post_init__(self):
        if self.steep_z_entry >= self.base_z_entry:
            raise ValueError("steep_z_entry must be < base_z_entry (steeper slope = easier entry)")
        if self.steep_z_exit >= self.base_z_exit:
            raise ValueError("steep_z_exit must be < base_z_exit")
        if self.steep_size <= self.base_size:
            raise ValueError("steep_size must be > base_size (steeper slope = larger position)")
        if not (0 < self.base_size <= 2.0):
            raise ValueError("base_size out of range (0, 2]")
        if not (0 < self.steep_size <= 2.0):
            raise ValueError("steep_size out of range (0, 2]")

    def interpolate(self, slope_factor: float):
        """Return (z_entry, z_exit, size_scalar) for a given slope_factor in [0,1]."""
        f = float(np.clip(slope_factor, 0.0, 1.0))
        z_entry     = self.base_z_entry  - f * (self.base_z_entry  - self.steep_z_entry)
        z_exit      = self.base_z_exit   - f * (self.base_z_exit   - self.steep_z_exit)
        size_scalar = self.base_size     + f * (self.steep_size     - self.base_size)
        return z_entry, z_exit, size_scalar


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class VRCConfig:
    """
    Configuration for VolatilityRegimeClassifier.

    flat_slope_threshold : |ts_slope| below this => FLAT  (default 0.05)
    contango_slope_max   : ts_slope at which steep_* values fully apply (default 0.30)
    backwardation_threshold : VIX9D / VIX >= this => BACKWARDATION (default 1.0)
    zscore_lookback      : rolling window for signal z-score (default 20)
    """
    vix_col:   str = "vix"
    vix9d_col: str = "vix9d"
    vix3m_col: str = "vix3m"
    vix6m_col: str = "vix6m"

    flat_slope_threshold:    float = 0.05
    contango_slope_max:      float = 0.30
    backwardation_threshold: float = 1.00
    zscore_lookback:         int   = 20

    point_in_time_col: Optional[str] = None

    contango_scaling: ContangoScaling = field(default_factory=ContangoScaling)

    regime_thresholds: Dict[str, RegimeThresholds] = field(default_factory=dict)

    def __post_init__(self):
        if self.flat_slope_threshold <= 0:
            raise ValueError("flat_slope_threshold must be positive")
        if self.contango_slope_max <= self.flat_slope_threshold:
            raise ValueError("contango_slope_max must be > flat_slope_threshold")
        if self.backwardation_threshold <= 0:
            raise ValueError("backwardation_threshold must be positive")
        if self.zscore_lookback < 5:
            raise ValueError("zscore_lookback must be >= 5")

        defaults = {
            VolatilityRegime.BACKWARDATION: RegimeThresholds(z_entry=2.0, z_exit=0.8,  size_scalar=0.50),
            VolatilityRegime.FLAT:          RegimeThresholds(z_entry=2.2, z_exit=1.3,  size_scalar=0.60),
            VolatilityRegime.UNKNOWN:       RegimeThresholds(z_entry=2.5, z_exit=1.5,  size_scalar=0.25),
        }
        for regime, thresh in defaults.items():
            if regime not in self.regime_thresholds:
                self.regime_thresholds[regime] = thresh

    def get_fixed_thresholds(self, regime: VolatilityRegime) -> RegimeThresholds:
        return self.regime_thresholds.get(regime, self.regime_thresholds[VolatilityRegime.UNKNOWN])


# ---------------------------------------------------------------------------
# Bias Guard
# ---------------------------------------------------------------------------

class PointInTimeBiasGuard:
    """Validates VIX data has not been forward-filled across trading gaps."""

    def __init__(self, config: VRCConfig):
        self.config = config

    def validate(self, df: pd.DataFrame) -> None:
        self._check_required_columns(df)
        self._check_no_excessive_forward_fill(df)
        if self.config.point_in_time_col:
            self._check_pit_column(df)

    def _check_required_columns(self, df: pd.DataFrame) -> None:
        required = [self.config.vix_col, self.config.vix9d_col,
                    self.config.vix3m_col, self.config.vix6m_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _check_no_excessive_forward_fill(self, df: pd.DataFrame) -> None:
        vix = df[self.config.vix_col].dropna()
        if len(vix) < 4:
            return
        runs = (vix != vix.shift()).cumsum()
        max_run = vix.groupby(runs).transform("count").max()
        if max_run > 5:
            raise ValueError(
                f"Detected {int(max_run)} consecutive identical VIX values — "
                "likely forward-fill bias. Use raw daily CBOE closes."
            )

    def _check_pit_column(self, df: pd.DataFrame) -> None:
        col = self.config.point_in_time_col
        if col not in df.columns:
            raise ValueError(f"point_in_time_col '{col}' not found in DataFrame")
        null_pct = df[col].isna().mean()
        if null_pct > 0.10:
            warnings.warn(
                f"point_in_time_col '{col}' has {null_pct:.1%} nulls.",
                UserWarning, stacklevel=2,
            )


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class VolatilityRegimeClassifier:
    """
    3-state VIX term structure classifier.

    classify(df)          -> adds 'regime', 'ts_slope', ratio columns
    adjust_signal(df, ..) -> adds z_entry_adj, z_exit_adj, size_scalar, trade_signal
    get_regime_stats(df)  -> summary dict
    summary(df)           -> printable string
    """

    def __init__(self, config: Optional[VRCConfig] = None):
        self.config = config or VRCConfig()
        self.bias_guard = PointInTimeBiasGuard(self.config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, df: pd.DataFrame, skip_bias_check: bool = False) -> pd.DataFrame:
        if not skip_bias_check:
            self.bias_guard.validate(df)

        out = df.copy()
        cfg = self.config
        vix   = out[cfg.vix_col].astype(float)
        vix9d = out[cfg.vix9d_col].astype(float)
        vix6m = out[cfg.vix6m_col].astype(float)

        safe_vix = vix.replace(0, np.nan)
        out["ts_slope"]        = (vix6m - vix9d) / safe_vix
        out["vix9d_vix_ratio"] = vix9d / safe_vix
        out["vix6m_vix_ratio"] = vix6m / safe_vix

        any_null       = vix.isna() | vix9d.isna() | vix6m.isna()
        is_backward    = (vix9d >= vix * cfg.backwardation_threshold) & ~any_null
        # CONTANGO requires strictly positive slope above the flat threshold.
        # FLAT absorbs both near-zero slopes AND inverted-long-end (ts_slope < -threshold)
        # so that no ambiguous row ever falls through to CONTANGO incorrectly.
        is_contango    = (out["ts_slope"] >= cfg.flat_slope_threshold) & ~is_backward & ~any_null
        is_flat        = ~is_backward & ~is_contango & ~any_null

        regime = pd.Series(VolatilityRegime.UNKNOWN, index=out.index, dtype=object)
        regime[is_backward]  = VolatilityRegime.BACKWARDATION
        regime[is_flat]      = VolatilityRegime.FLAT
        regime[is_contango]  = VolatilityRegime.CONTANGO
        out["regime"] = regime
        return out

    def adjust_signal(self, df: pd.DataFrame, signal_col: str,
                      zscore_col: Optional[str] = None) -> pd.DataFrame:
        if "regime" not in df.columns:
            raise ValueError("'regime' column missing — run classify() first")
        if signal_col not in df.columns:
            raise ValueError(f"signal column '{signal_col}' not in DataFrame")

        out = df.copy()
        cfg = self.config

        # Rolling z-score (point-in-time)
        if zscore_col and zscore_col in out.columns:
            out["signal_zscore"] = out[zscore_col]
        else:
            mu  = out[signal_col].rolling(cfg.zscore_lookback, min_periods=cfg.zscore_lookback).mean()
            sig = out[signal_col].rolling(cfg.zscore_lookback, min_periods=cfg.zscore_lookback).std(ddof=1)
            out["signal_zscore"] = (out[signal_col] - mu) / sig.replace(0, np.nan)

        # Compute slope_factor for CONTANGO rows
        slope      = out["ts_slope"] if "ts_slope" in out.columns else pd.Series(np.nan, index=out.index)
        slope_range = cfg.contango_slope_max - cfg.flat_slope_threshold
        slope_factor = ((slope - cfg.flat_slope_threshold) / slope_range).clip(0, 1)

        # Vectorised threshold assignment
        z_entry_col    = pd.Series(np.nan, index=out.index)
        z_exit_col     = pd.Series(np.nan, index=out.index)
        size_scalar_col = pd.Series(np.nan, index=out.index)

        for regime in [VolatilityRegime.BACKWARDATION, VolatilityRegime.FLAT, VolatilityRegime.UNKNOWN]:
            mask = out["regime"] == regime
            if mask.any():
                t = cfg.get_fixed_thresholds(regime)
                z_entry_col[mask]     = t.z_entry
                z_exit_col[mask]      = t.z_exit
                size_scalar_col[mask] = t.size_scalar

        contango_mask = out["regime"] == VolatilityRegime.CONTANGO
        if contango_mask.any():
            sf = slope_factor[contango_mask]
            sc = cfg.contango_scaling
            z_entry_col[contango_mask]     = sc.base_z_entry  - sf * (sc.base_z_entry  - sc.steep_z_entry)
            z_exit_col[contango_mask]      = sc.base_z_exit   - sf * (sc.base_z_exit   - sc.steep_z_exit)
            size_scalar_col[contango_mask] = sc.base_size     + sf * (sc.steep_size     - sc.base_size)

        out["z_entry_adj"]  = z_entry_col
        out["z_exit_adj"]   = z_exit_col
        out["size_scalar"]  = size_scalar_col

        z = out["signal_zscore"]
        out["trade_signal"] = np.where(z < -out["z_entry_adj"],  1,
                              np.where(z >  out["z_entry_adj"], -1, 0))
        return out

    def get_regime_stats(self, df: pd.DataFrame) -> Dict:
        if "regime" not in df.columns:
            raise ValueError("'regime' column missing — run classify() first")
        total = len(df)
        stats = {}
        for regime in df["regime"].unique():
            sub = df[df["regime"] == regime]
            stats[regime] = {
                "count":   len(sub),
                "pct":     len(sub) / total if total > 0 else 0,
                "avg_vix": sub[self.config.vix_col].mean(),
                "avg_ts_slope": sub["ts_slope"].mean() if "ts_slope" in sub.columns else np.nan,
            }
        return stats

    def summary(self, df: pd.DataFrame) -> str:
        if "regime" not in df.columns:
            return "No regime column — run classify() first."
        stats = self.get_regime_stats(df)
        lines = ["=" * 65, "VIX TERM STRUCTURE REGIME CLASSIFICATION  (3-STATE)", "=" * 65]
        for regime, s in sorted(stats.items(), key=lambda x: -x[1]["count"]):
            avg_slope = s.get("avg_ts_slope", np.nan)
            slope_str = f"{avg_slope:.3f}" if not np.isnan(avg_slope) else "  n/a"
            if regime == VolatilityRegime.CONTANGO:
                sf = max(0, (avg_slope - self.config.flat_slope_threshold) /
                         (self.config.contango_slope_max - self.config.flat_slope_threshold))
                sf = min(sf, 1.0)
                ze, zx, ss = self.config.contango_scaling.interpolate(sf)
                thresh_str = f"z_entry~{ze:.2f}  size~{ss:.2f}x  (slope-scaled)"
            else:
                t = self.config.get_fixed_thresholds(regime)
                thresh_str = f"z_entry={t.z_entry:.2f}  size={t.size_scalar:.2f}x  (fixed)"
            lines.append(
                f"  {str(regime):<22} {s['count']:>5} sessions "
                f"({s['pct']:>5.1%})  avg_VIX={s['avg_vix']:.1f}  "
                f"slope={slope_str}  {thresh_str}"
            )
        lines.append("=" * 65)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Synthetic data + demo
# ---------------------------------------------------------------------------

def _generate_synthetic_vix_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng  = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    vix = np.zeros(n); vix[0] = 18.0
    for i in range(1, n):
        vix[i] = max(10.0, vix[i-1] + 0.05*(18 - vix[i-1]) + rng.normal(0, 0.8))
    spike_idx = rng.choice(n, size=15, replace=False)
    vix[spike_idx] += rng.uniform(5, 15, 15)

    vix9d = vix - rng.uniform(0.5, 2.5, n)
    vix3m = vix + rng.uniform(0.5, 2.5, n)
    vix6m = vix + rng.uniform(1.0, 5.0, n)
    vix9d[spike_idx] = vix[spike_idx] + rng.uniform(1, 4, 15)
    vix3m[spike_idx] = vix[spike_idx] - rng.uniform(0.5, 2, 15)
    vix6m[spike_idx] = vix[spike_idx] - rng.uniform(1, 3, 15)

    # Add some flat days
    flat_idx = rng.choice(n, size=20, replace=False)
    vix9d[flat_idx] = vix[flat_idx] - rng.uniform(0, 0.3, 20)
    vix3m[flat_idx] = vix[flat_idx] + rng.uniform(0, 0.3, 20)
    vix6m[flat_idx] = vix[flat_idx] + rng.uniform(0, 0.5, 20)

    signal = pd.Series(rng.normal(0, 1, n)).rolling(3).mean().to_numpy()
    return pd.DataFrame({
        "vix9d": np.round(np.clip(vix9d, 8, None), 2),
        "vix":   np.round(vix, 2),
        "vix3m": np.round(np.clip(vix3m, 9, None), 2),
        "vix6m": np.round(np.clip(vix6m, 9, None), 2),
        "signal": np.round(signal, 4),
    }, index=dates)


if __name__ == "__main__":
    print("Volatility Regime Classifier — 3-State Demo")
    print("-" * 65)
    df  = _generate_synthetic_vix_data(n=500)
    clf = VolatilityRegimeClassifier()
    classified = clf.classify(df, skip_bias_check=True)
    result     = clf.adjust_signal(classified, signal_col="signal")
    print(clf.summary(classified))
    cols = ["vix", "vix9d", "vix6m", "ts_slope", "regime", "z_entry_adj", "size_scalar"]
    print("\nSample signals (first 8 non-flat rows):")
    sample = result[result["regime"] != VolatilityRegime.FLAT][cols].head(8)
    print(sample.to_string())
    print("\nDemo complete.")
