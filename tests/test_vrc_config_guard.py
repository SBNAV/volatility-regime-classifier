"""TestConfig, TestContangoScaling, TestRegimeThresholds, TestBiasGuard."""
import warnings
import numpy as np
import pandas as pd
import pytest

from volatility_regime_classifier import (
    VRCConfig, ContangoScaling, RegimeThresholds,
    VolatilityRegime, PointInTimeBiasGuard,
)


class TestConfig:
    def test_defaults_create_fixed_thresholds_for_all_non_contango(self, default_config):
        for regime in [VolatilityRegime.BACKWARDATION, VolatilityRegime.FLAT, VolatilityRegime.UNKNOWN]:
            assert regime in default_config.regime_thresholds

    def test_contango_not_in_fixed_thresholds(self, default_config):
        assert VolatilityRegime.CONTANGO not in default_config.regime_thresholds

    def test_flat_threshold_must_be_positive(self):
        with pytest.raises(ValueError):
            VRCConfig(flat_slope_threshold=-0.01)

    def test_slope_max_must_exceed_flat_threshold(self):
        with pytest.raises(ValueError):
            VRCConfig(flat_slope_threshold=0.10, contango_slope_max=0.05)

    def test_backwardation_threshold_must_be_positive(self):
        with pytest.raises(ValueError):
            VRCConfig(backwardation_threshold=0.0)

    def test_zscore_lookback_minimum(self):
        with pytest.raises(ValueError):
            VRCConfig(zscore_lookback=3)

    def test_backwardation_smaller_size_than_contango_base(self, default_config):
        back = default_config.get_fixed_thresholds(VolatilityRegime.BACKWARDATION)
        assert back.size_scalar < default_config.contango_scaling.base_size

    def test_flat_smaller_size_than_contango_base(self, default_config):
        flat = default_config.get_fixed_thresholds(VolatilityRegime.FLAT)
        assert flat.size_scalar < default_config.contango_scaling.base_size

    def test_backwardation_higher_z_entry_than_contango_base(self, default_config):
        back = default_config.get_fixed_thresholds(VolatilityRegime.BACKWARDATION)
        assert back.z_entry > default_config.contango_scaling.base_z_entry

    def test_flat_higher_z_entry_than_contango_base(self, default_config):
        flat = default_config.get_fixed_thresholds(VolatilityRegime.FLAT)
        assert flat.z_entry > default_config.contango_scaling.base_z_entry

    def test_custom_column_names_accepted(self):
        cfg = VRCConfig(vix_col="s", vix9d_col="s9", vix3m_col="s3m", vix6m_col="s6m")
        assert cfg.vix_col == "s"


class TestContangoScaling:
    def test_steep_z_entry_must_be_less_than_base(self):
        with pytest.raises(ValueError):
            ContangoScaling(base_z_entry=1.5, steep_z_entry=2.0)

    def test_steep_z_exit_must_be_less_than_base(self):
        with pytest.raises(ValueError):
            ContangoScaling(base_z_exit=1.0, steep_z_exit=1.5)

    def test_steep_size_must_exceed_base_size(self):
        with pytest.raises(ValueError):
            ContangoScaling(base_size=1.2, steep_size=0.8)

    def test_interpolate_at_zero_returns_base_values(self):
        sc = ContangoScaling()
        z_entry, z_exit, size = sc.interpolate(0.0)
        assert z_entry == sc.base_z_entry
        assert z_exit  == sc.base_z_exit
        assert size    == sc.base_size

    def test_interpolate_at_one_returns_steep_values(self):
        sc = ContangoScaling()
        z_entry, z_exit, size = sc.interpolate(1.0)
        assert z_entry == sc.steep_z_entry
        assert z_exit  == sc.steep_z_exit
        assert size    == sc.steep_size

    def test_interpolate_at_half_is_midpoint(self):
        sc = ContangoScaling()
        z_entry, _, size = sc.interpolate(0.5)
        assert abs(z_entry - (sc.base_z_entry + sc.steep_z_entry) / 2) < 1e-10
        assert abs(size    - (sc.base_size    + sc.steep_size)    / 2) < 1e-10

    def test_interpolate_clips_below_zero(self):
        sc = ContangoScaling()
        z_entry_neg, _, _  = sc.interpolate(-1.0)
        z_entry_zero, _, _ = sc.interpolate(0.0)
        assert z_entry_neg == z_entry_zero

    def test_interpolate_clips_above_one(self):
        sc = ContangoScaling()
        _, _, size_over = sc.interpolate(2.0)
        _, _, size_one  = sc.interpolate(1.0)
        assert size_over == size_one

    def test_steeper_slope_gives_lower_z_entry(self):
        sc = ContangoScaling()
        z_low,  _, _ = sc.interpolate(0.3)
        z_high, _, _ = sc.interpolate(0.8)
        assert z_high < z_low

    def test_steeper_slope_gives_larger_size(self):
        sc = ContangoScaling()
        _, _, size_low  = sc.interpolate(0.2)
        _, _, size_high = sc.interpolate(0.9)
        assert size_high > size_low


class TestRegimeThresholds:
    def test_z_exit_must_be_less_than_z_entry(self):
        with pytest.raises(ValueError):
            RegimeThresholds(z_entry=1.0, z_exit=1.5)

    def test_z_entry_must_be_positive(self):
        with pytest.raises(ValueError):
            RegimeThresholds(z_entry=-1.0, z_exit=0.5)

    def test_size_scalar_bounds(self):
        with pytest.raises(ValueError):
            RegimeThresholds(z_entry=1.5, z_exit=1.0, size_scalar=0.0)
        with pytest.raises(ValueError):
            RegimeThresholds(z_entry=1.5, z_exit=1.0, size_scalar=2.5)

    def test_valid_thresholds_accepted(self):
        t = RegimeThresholds(z_entry=2.0, z_exit=1.0, size_scalar=0.75)
        assert t.z_entry == 2.0


class TestBiasGuard:
    def test_missing_column_raises(self, default_config):
        guard = PointInTimeBiasGuard(default_config)
        with pytest.raises(ValueError):
            guard.validate(pd.DataFrame({"vix": [15.0], "vix9d": [13.0]}))

    def test_excessive_forward_fill_detected(self, default_config):
        guard = PointInTimeBiasGuard(default_config)
        df = pd.DataFrame({
            "vix": [15.0]*10, "vix9d": [13.0]*10,
            "vix3m": [17.0]*10, "vix6m": [19.0]*10,
        })
        with pytest.raises(ValueError, match="consecutive identical"):
            guard.validate(df)

    def test_short_identical_run_allowed(self, default_config):
        guard = PointInTimeBiasGuard(default_config)
        v = [15.0, 15.0, 15.0] + [14.5 + i*0.1 for i in range(10)]
        guard.validate(pd.DataFrame({
            "vix": v, "vix9d": [x-2 for x in v],
            "vix3m": [x+2 for x in v], "vix6m": [x+4 for x in v],
        }))

    def test_missing_pit_column_raises(self, default_config):
        default_config.point_in_time_col = "pit"
        guard = PointInTimeBiasGuard(default_config)
        with pytest.raises(ValueError, match="not found"):
            guard.validate(pd.DataFrame({
                "vix": [15.0], "vix9d": [13.0], "vix3m": [17.0], "vix6m": [19.0],
            }))

    def test_high_null_rate_warns(self, default_config):
        default_config.point_in_time_col = "pit"
        guard = PointInTimeBiasGuard(default_config)
        n = 20
        df = pd.DataFrame({
            "vix": np.arange(15.0, 15.0+n), "vix9d": np.arange(13.0, 13.0+n),
            "vix3m": np.arange(17.0, 17.0+n), "vix6m": np.arange(19.0, 19.0+n),
            "pit": [None]*n,
        })
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            guard.validate(df)
            assert any("null" in str(x.message).lower() for x in w)
