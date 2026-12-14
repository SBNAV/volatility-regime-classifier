"""TestCoreLogic, TestSignalAdjustment, TestEdgeCases, TestMetrics, TestIntegration."""
import numpy as np
import pandas as pd
import pytest

from volatility_regime_classifier import (
    VRCConfig, ContangoScaling, RegimeThresholds,
    VolatilityRegime, VolatilityRegimeClassifier,
)


class TestCoreLogic:
    def test_contango_classified(self, classifier, contango_df):
        result = classifier.classify(contango_df, skip_bias_check=True)
        assert (result["regime"] == VolatilityRegime.CONTANGO).all()

    def test_backwardation_classified(self, classifier, backwardation_df):
        result = classifier.classify(backwardation_df, skip_bias_check=True)
        assert (result["regime"] == VolatilityRegime.BACKWARDATION).all()

    def test_flat_classified(self, classifier, flat_df):
        result = classifier.classify(flat_df, skip_bias_check=True)
        assert (result["regime"] == VolatilityRegime.FLAT).all()

    def test_unknown_for_null_data(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=3)
        df = pd.DataFrame({
            "vix9d": [13.0, np.nan, 14.0], "vix": [15.0, np.nan, 16.0],
            "vix3m": [17.0, np.nan, 18.0], "vix6m": [19.0, np.nan, 20.0],
        }, index=dates)
        result = classifier.classify(df, skip_bias_check=True)
        assert result["regime"].iloc[1] == VolatilityRegime.UNKNOWN

    def test_ts_slope_column_added(self, classifier, contango_df):
        result = classifier.classify(contango_df, skip_bias_check=True)
        assert "ts_slope" in result.columns

    def test_ts_slope_formula(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=1)
        df = pd.DataFrame({
            "vix9d": [12.0], "vix": [15.0], "vix3m": [17.0], "vix6m": [20.0],
        }, index=dates)
        result = classifier.classify(df, skip_bias_check=True)
        assert abs(result["ts_slope"].iloc[0] - (20.0-12.0)/15.0) < 1e-10

    def test_input_not_mutated(self, classifier, contango_df):
        original_cols = list(contango_df.columns)
        classifier.classify(contango_df, skip_bias_check=True)
        assert list(contango_df.columns) == original_cols

    def test_output_length_matches_input(self, classifier, synthetic_df):
        assert len(classifier.classify(synthetic_df, skip_bias_check=True)) == len(synthetic_df)

    def test_backwardation_takes_priority_over_flat(self, classifier):
        """VIX9D > VIX AND slope near zero => BACKWARDATION wins."""
        dates = pd.bdate_range("2023-01-03", periods=1)
        df = pd.DataFrame({
            "vix9d": [26.0], "vix": [25.0], "vix3m": [25.1], "vix6m": [25.2],
        }, index=dates)
        result = classifier.classify(df, skip_bias_check=True)
        assert result["regime"].iloc[0] == VolatilityRegime.BACKWARDATION

    def test_all_three_regimes_appear_in_synthetic(self, synthetic_df):
        clf = VolatilityRegimeClassifier()
        classified = clf.classify(synthetic_df, skip_bias_check=True)
        regime_strings = classified["regime"].astype(str)
        assert regime_strings.str.contains("BACKWARDATION").any()
        assert regime_strings.str.contains("FLAT").any()
        assert regime_strings.str.contains("CONTANGO").any()


class TestSignalAdjustment:
    def test_adds_required_columns(self, classifier, contango_df):
        classified = classifier.classify(contango_df, skip_bias_check=True)
        result = classifier.adjust_signal(classified, signal_col="signal")
        for col in ["z_entry_adj", "z_exit_adj", "size_scalar", "signal_zscore", "trade_signal"]:
            assert col in result.columns

    def test_trade_signal_only_valid_values(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        result = classifier.adjust_signal(classified, signal_col="signal")
        assert set(result["trade_signal"].dropna().unique()) <= {-1, 0, 1}

    def test_raises_without_regime_column(self, classifier, contango_df):
        with pytest.raises(ValueError, match="regime"):
            classifier.adjust_signal(contango_df, signal_col="signal")

    def test_raises_for_missing_signal_column(self, classifier, contango_df):
        classified = classifier.classify(contango_df, skip_bias_check=True)
        with pytest.raises(ValueError, match="signal"):
            classifier.adjust_signal(classified, signal_col="nonexistent")

    def test_backwardation_gets_fixed_z_entry(self, classifier, backwardation_df):
        classified = classifier.classify(backwardation_df, skip_bias_check=True)
        result = classifier.adjust_signal(classified, signal_col="signal")
        expected = classifier.config.get_fixed_thresholds(VolatilityRegime.BACKWARDATION).z_entry
        assert (result["z_entry_adj"] == expected).all()

    def test_flat_gets_fixed_z_entry(self, classifier, flat_df):
        classified = classifier.classify(flat_df, skip_bias_check=True)
        classified["signal"] = 0.0
        result = classifier.adjust_signal(classified, signal_col="signal")
        expected = classifier.config.get_fixed_thresholds(VolatilityRegime.FLAT).z_entry
        assert (result["z_entry_adj"] == expected).all()

    def test_contango_z_entry_varies_with_slope(self, classifier):
        """Steeper slope => lower z_entry in CONTANGO rows."""
        cfg = classifier.config
        dates = pd.bdate_range("2023-01-03", periods=2)
        # Row 0: shallow slope ~0.10; Row 1: steep slope ~0.35
        vix = 16.0
        df = pd.DataFrame({
            "vix9d": [vix - 1.5, vix - 2.0],
            "vix":   [vix,       vix      ],
            "vix3m": [vix + 1.0, vix + 2.0],
            "vix6m": [vix + 0.1*(vix) + vix,  vix + 0.35*(vix) + vix],
        }, index=dates)
        # Build explicit ts_slope values instead
        shallow = pd.DataFrame({
            "vix9d": [15.0], "vix": [16.0], "vix3m": [17.0], "vix6m": [17.6],
        }, index=pd.bdate_range("2023-01-03", periods=1))
        steep = pd.DataFrame({
            "vix9d": [13.0], "vix": [16.0], "vix3m": [18.0], "vix6m": [22.0],
        }, index=pd.bdate_range("2023-01-04", periods=1))

        for frame in [shallow, steep]:
            frame["signal"] = 0.0
        c_shallow = classifier.classify(shallow, skip_bias_check=True)
        c_steep   = classifier.classify(steep,   skip_bias_check=True)
        r_shallow = classifier.adjust_signal(c_shallow, signal_col="signal")
        r_steep   = classifier.adjust_signal(c_steep,   signal_col="signal")

        assert c_shallow["regime"].iloc[0] == VolatilityRegime.CONTANGO
        assert c_steep["regime"].iloc[0]   == VolatilityRegime.CONTANGO
        assert r_steep["z_entry_adj"].iloc[0] < r_shallow["z_entry_adj"].iloc[0]

    def test_contango_size_increases_with_slope(self, classifier):
        """Steeper slope => larger size_scalar in CONTANGO rows."""
        shallow = pd.DataFrame({
            "vix9d": [15.0], "vix": [16.0], "vix3m": [17.0], "vix6m": [17.6], "signal": [0.0],
        }, index=pd.bdate_range("2023-01-03", periods=1))
        steep = pd.DataFrame({
            "vix9d": [13.0], "vix": [16.0], "vix3m": [18.0], "vix6m": [22.0], "signal": [0.0],
        }, index=pd.bdate_range("2023-01-03", periods=1))
        r_shallow = classifier.adjust_signal(
            classifier.classify(shallow, skip_bias_check=True), signal_col="signal")
        r_steep = classifier.adjust_signal(
            classifier.classify(steep, skip_bias_check=True), signal_col="signal")
        assert r_steep["size_scalar"].iloc[0] > r_shallow["size_scalar"].iloc[0]

    def test_existing_zscore_col_used(self, classifier, contango_df):
        classified = classifier.classify(contango_df, skip_bias_check=True)
        classified["my_z"] = np.linspace(-3, 3, len(classified))
        result = classifier.adjust_signal(classified, signal_col="signal", zscore_col="my_z")
        pd.testing.assert_series_equal(result["signal_zscore"], classified["my_z"], check_names=False)


class TestEdgeCases:
    def test_all_null_returns_unknown(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=5)
        df = pd.DataFrame({k: [np.nan]*5 for k in ["vix9d","vix","vix3m","vix6m"]}, index=dates)
        assert (classifier.classify(df, skip_bias_check=True)["regime"] == VolatilityRegime.UNKNOWN).all()

    def test_zero_vix_does_not_crash(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=3)
        df = pd.DataFrame({
            "vix9d": [0.0,13.0,14.0], "vix": [0.0,15.0,16.0],
            "vix3m": [0.0,17.0,18.0], "vix6m": [0.0,19.0,20.0],
        }, index=dates)
        assert len(classifier.classify(df, skip_bias_check=True)) == 3

    def test_single_row(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=1)
        df = pd.DataFrame({
            "vix9d": [13.0], "vix": [16.0], "vix3m": [18.0], "vix6m": [20.0],
        }, index=dates)
        result = classifier.classify(df, skip_bias_check=True)
        assert len(result) == 1
        assert result["regime"].iloc[0] == VolatilityRegime.CONTANGO

    def test_mixed_null_rows(self, classifier):
        dates = pd.bdate_range("2023-01-03", periods=3)
        df = pd.DataFrame({
            "vix9d": [12.0, np.nan, 14.0], "vix": [15.0, np.nan, 16.0],
            "vix3m": [17.0, np.nan, 18.0], "vix6m": [20.0, np.nan, 21.0],
        }, index=dates)
        result = classifier.classify(df, skip_bias_check=True)
        assert result["regime"].iloc[1] == VolatilityRegime.UNKNOWN


class TestIntegration:
    def test_full_pipeline(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        result = classifier.adjust_signal(classified, signal_col="signal")
        stats = classifier.get_regime_stats(classified)
        assert "trade_signal" in result.columns
        assert len(stats) > 0

    def test_stats_counts_sum_to_total(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        stats = classifier.get_regime_stats(classified)
        assert sum(s["count"] for s in stats.values()) == len(classified)

    def test_stats_pct_sums_to_one(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        stats = classifier.get_regime_stats(classified)
        assert abs(sum(s["pct"] for s in stats.values()) - 1.0) < 1e-9

    def test_summary_returns_string_with_all_regimes(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        s = classifier.summary(classified)
        assert isinstance(s, str)
        assert "CONTANGO" in s and "BACKWARDATION" in s and "FLAT" in s

    def test_no_look_ahead_in_zscore(self, classifier, synthetic_df):
        classified = classifier.classify(synthetic_df, skip_bias_check=True)
        result = classifier.adjust_signal(classified, signal_col="signal")
        lb = classifier.config.zscore_lookback
        idx = 40
        window = synthetic_df["signal"].iloc[idx-lb+1: idx+1]
        expected_z = (synthetic_df["signal"].iloc[idx] - window.mean()) / window.std(ddof=1)
        computed_z = result["signal_zscore"].iloc[idx]
        if not (np.isnan(computed_z) or np.isnan(expected_z)):
            assert abs(computed_z - expected_z) < 1e-9

    def test_custom_contango_scaling_propagates(self):
        sc = ContangoScaling(base_z_entry=2.0, steep_z_entry=1.0,
                             base_z_exit=1.2, steep_z_exit=0.6,
                             base_size=0.7, steep_size=1.5)
        cfg = VRCConfig(contango_scaling=sc)
        clf = VolatilityRegimeClassifier(cfg)
        assert clf.config.contango_scaling.steep_size == 1.5

    def test_default_instantiation(self):
        clf = VolatilityRegimeClassifier()
        assert clf.config is not None
        assert clf.config.flat_slope_threshold == 0.05
