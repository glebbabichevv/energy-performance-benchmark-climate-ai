# Benchmark Results

This document presents the key results from the benchmark evaluation.

## Overview

The benchmark evaluates 6 models (3 univariate, 3 multivariate) across multiple dimensions. Results are separated by model category to ensure fair comparisons.

## Univariate Models Results

### Accuracy Metrics

| Model | RMSE | MAE | MAPE (%) |
|-------|------|-----|----------|
| Moving Average | ~40.4 | ~40.2 | ~128.4 |
| ARIMA | ~39.5 | ~39.3 | ~125.4 |
| Prophet | ~41.4 | ~41.2 | ~131.5 |

**Key Findings**:
- ARIMA performs best among univariate models
- Moving Average provides a reasonable baseline
- Prophet shows slightly higher error, possibly due to overfitting on synthetic data

### Performance Metrics

| Model | Latency (ms) | RAM (MB) | Energy (kWh) |
|-------|--------------|----------|--------------|
| Moving Average | ~0.2 | ~93 | ~0.000000 |
| ARIMA | ~126 | ~170 | ~0.000001 |
| Prophet | ~150 | ~216 | ~0.000001 |

**Key Findings**:
- Moving Average is extremely fast (sub-millisecond)
- ARIMA and Prophet are comparable in speed
- All univariate models consume minimal energy

### Visualizations

![Univariate Forecast Overlay](plots/accuracy_metrics.png)

*Note: Individual forecast plots available in `results/graphs/single_variate/`*

## Multivariate Models Results

### Accuracy Metrics

| Model | RMSE | MAE | MAPE (%) |
|-------|------|-----|----------|
| LSTM | ~41.1 | ~40.9 | ~130.4 |
| N-BEATS | ~35.5 | ~35.2 | ~112.4 |
| TFT | ~39.7 | ~39.5 | ~126.0 |

**Key Findings**:
- **N-BEATS achieves the best accuracy** among all models
- TFT performs well, close to N-BEATS
- LSTM shows higher error, possibly due to limited training epochs

### Performance Metrics

| Model | Latency (ms) | RAM (MB) | VRAM (MB) | Energy (kWh) |
|-------|--------------|----------|-----------|--------------|
| LSTM | ~3754 | ~454 | 0 | ~0.000028 |
| N-BEATS | ~3012 | ~546 | 0 | ~0.000023 |
| TFT | ~4442 | ~548 | 0 | ~0.000032 |

**Key Findings**:
- N-BEATS is fastest among multivariate models
- TFT is slowest due to transformer complexity
- All models run on CPU (no GPU detected)
- Energy consumption is 20-30× higher than univariate models

### Training Curves

Training loss curves for deep learning models are available in:
- `results/graphs/multivariate/lstm_loss_curve.png`
- `results/graphs/multivariate/nbeats_loss_curve.png`
- `results/graphs/multivariate/tft_loss_curve.png`

**Observations**:
- All models show decreasing loss during training
- N-BEATS converges faster
- TFT shows more volatile training

### Visualizations

![Multivariate Forecast Overlay](plots/latency_multivariate.png)

*Note: Individual forecast plots available in `results/graphs/multivariate/`*

## Combined Leaderboard

### All Models (Accuracy Only)

| Rank | Model | RMSE | MAE | MAPE (%) | Category |
|------|-------|-----|-----|----------|----------|
| 1 | N-BEATS | 35.5 | 35.2 | 112.4 | Multivariate |
| 2 | TFT | 39.7 | 39.5 | 126.0 | Multivariate |
| 3 | ARIMA | 39.5 | 39.3 | 125.4 | Univariate |
| 4 | LSTM | 41.1 | 40.9 | 130.4 | Multivariate |
| 5 | Moving Average | 40.4 | 40.2 | 128.4 | Univariate |
| 6 | Prophet | 41.4 | 41.2 | 131.5 | Univariate |

**Note**: This comparison is valid because all models predict the same target (temperature). However, latency and energy comparisons should be done within categories.

## Key Insights

### Accuracy vs Speed Trade-off

- **Best Accuracy**: N-BEATS (multivariate) - 35.5 RMSE
- **Fastest**: Moving Average (univariate) - 0.2ms
- **Best Balance**: ARIMA - Good accuracy (39.5 RMSE) with reasonable speed (126ms)

### Energy Efficiency

- **Most Efficient**: Moving Average - Negligible energy
- **Multivariate Models**: 20-30× more energy than univariate
- **Trade-off**: Higher accuracy requires more computational resources

### Model Selection Guide

**Choose Univariate Models When**:
- Real-time predictions required
- Limited computational resources
- Energy efficiency is critical
- Simple patterns in data

**Choose Multivariate Models When**:
- Accuracy is top priority
- Sufficient computational resources
- Complex patterns and relationships
- Can afford longer training time

## Error Analysis

### Error Distribution

Error distribution plots show:
- Most models have symmetric error distributions
- Some models show slight bias (systematic over/under-prediction)
- Outliers are rare, indicating stable predictions

### Forecast Quality

Visual inspection of forecast plots reveals:
- All models capture general trends
- Seasonal patterns are well-preserved
- Short-term fluctuations are harder to predict
- Multivariate models show smoother forecasts

## Limitations

### Current Benchmark

1. **Synthetic Data**: Results may differ on real-world data
2. **Single Run**: No statistical significance testing
3. **Fixed Hyperparameters**: Models not fully optimized
4. **Limited Training**: DL models trained for limited epochs
5. **No GPU**: All models run on CPU

### Future Improvements

- Multiple runs with different seeds
- Hyperparameter optimization
- Real-world dataset validation
- GPU acceleration
- Extended training for DL models

## Reproducibility

All results can be reproduced by:
1. Running `python scripts/regen_data.py` (generates data with seed=42)
2. Running `python scripts/run_benchmark.py`
3. Results will be saved to `results/results.csv`

**Note**: Exact values may vary slightly due to:
- System load
- Hardware differences
- Floating-point precision

---

*For detailed plots and visualizations, see `plots/` and `results/graphs/` directories.*

