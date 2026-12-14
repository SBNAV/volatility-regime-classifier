# Volatility Regime Classifier

[![Tests](https://github.com/SBNAV/volatility-regime-classifier/actions/workflows/test.yml/badge.svg)](https://github.com/SBNAV/volatility-regime-classifier/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Point-in-time 3-state VIX term structure regime classifier (`BACKWARDATION`, `FLAT`, `CONTANGO`, plus `UNKNOWN` for missing data) with continuous contango slope scaling. Maps daily CBOE volatility curve observations (`VIX9D`, `VIX`, `VIX3M`, `VIX6M`) to regime labels, entry/exit z-score thresholds, and position size scalars.

## Regime Taxonomy

| Regime | Condition | Threshold Behavior |
|---|---|---|
| `BACKWARDATION` | `VIX9D / VIX >= backwardation_threshold` (default `1.0`) | Fixed defensive thresholds (`z_entry=2.0`, `size_scalar=0.50`) |
| `FLAT` | `ts_slope < flat_slope_threshold` (default `0.05`) | Fixed conservative thresholds (`z_entry=2.2`, `size_scalar=0.60`) |
| `CONTANGO` | Normal upward term structure (`ts_slope >= 0.05`) | Continuous linear interpolation across `ts_slope = (VIX6M - VIX9D) / VIX` (`z_entry: 1.80 -> 1.20`, `size_scalar: 0.85 -> 1.30`) |
| `UNKNOWN` | Missing/NaN VIX inputs | Fail-conservative fallback (`z_entry=2.5`, `size_scalar=0.25`) |

## Key Design Choices

- **Point-in-Time Guard (`PointInTimeBiasGuard`):** Flags suspicious forward-fill runs (>5 consecutive identical VIX closes) and excessive missing data before classification.
- **No Arbitrary Contango Buckets:** Instead of brittle step thresholds across contango sub-states, entry/exit thresholds and sizing scale smoothly with normalized term-structure slope (`ContangoScaling`).
- **Real CBOE Data Pipeline:** Includes `prepare_vix_data.py` to pull `^VIX9D`, `^VIX`, `^VIX3M`, and `^VIX6M` from Yahoo Finance without forward-filling missing sessions.

## Quickstart

```bash
pip install -r requirements.txt

# Offline synthetic demo
python volatility_regime_classifier.py

# Download real CBOE VIX term structure data
python prepare_vix_data.py
```

## Library Usage

```python
from volatility_regime_classifier import VolatilityRegimeClassifier, VRCConfig

cfg = VRCConfig(
    flat_slope_threshold=0.05,
    contango_slope_max=0.30,
    backwardation_threshold=1.00,
)
clf = VolatilityRegimeClassifier(cfg)

# df requires daily close columns: ['vix9d', 'vix', 'vix3m', 'vix6m']
classified = clf.classify(df)
print(clf.regime_summary(classified))
```

## Running Tests

```bash
# Fast offline unit tests
pytest tests/test_vrc_config_guard.py tests/test_vrc_core.py -v --cov=volatility_regime_classifier

# Live 5-year CBOE integration tests (requires internet)
pytest tests/test_vrc_real_data.py -v -m integration
```

## License

MIT
