# Project Overview

## Energy & Performance Benchmark of AI Models for Climate Forecasting

### What is This Project?

This project provides a comprehensive benchmark comparing different categories of machine learning models for climate time series forecasting. Unlike traditional benchmarks that focus solely on accuracy, this work evaluates models across multiple dimensions: prediction accuracy, computational performance, and energy efficiency.

### Why This Matters

Climate forecasting is critical for agriculture, energy planning, and disaster preparedness. However, deploying ML models in real-world scenarios requires balancing accuracy with computational costs and energy consumption. This benchmark helps researchers and practitioners make informed decisions about model selection based on their specific constraints.

### What We Compare

The benchmark evaluates three categories of models:

1. **Classical Time-Series Models** (Univariate)
   - Moving Average (baseline)
   - ARIMA
   - Prophet

2. **Deep Learning Models** (Multivariate)
   - LSTM
   - N-BEATS
   - Temporal Fusion Transformer (TFT)

3. **Large Language Models** (Zero-shot)
   - GPT-4o
   - Claude 3.5
   - Gemini 2.0

### Key Metrics

We measure and compare:

- **Accuracy**: RMSE, MAE, MAPE
- **Speed**: Latency (milliseconds)
- **Memory**: RAM/VRAM usage
- **Energy**: Estimated power consumption (kWh)
- **Utilization**: CPU/GPU usage

### Main Results Summary

Based on benchmark runs, here are the average performance characteristics:

| Model Category | Avg RMSE | Avg Latency (ms) | Avg Energy (kWh) |
|---------------|----------|------------------|------------------|
| Univariate    | ~40      | ~100             | ~0.000001        |
| Multivariate  | ~38      | ~3700            | ~0.000025        |

*Note: Univariate models predict 1 target, multivariate models use 3 input features. Direct comparisons of latency and energy are not fair without considering model complexity.*

### Key Findings

1. **Accuracy**: Multivariate deep learning models (N-BEATS, TFT) generally achieve better accuracy by leveraging multiple climate features.

2. **Speed**: Univariate models are significantly faster, making them suitable for real-time applications.

3. **Energy**: Classical models consume minimal energy, while deep learning models require more computational resources.

4. **Trade-offs**: The best model depends on the use case - accuracy-critical applications favor multivariate models, while resource-constrained environments benefit from classical approaches.

### Project Structure

- **Models**: Implementations of 9 different forecasting approaches
- **Evaluation**: Comprehensive metrics and profiling tools
- **Visualization**: Detailed plots and comparisons
- **Scripts**: Utility tools for data generation, cleanup, and execution

### Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Generate data: `python scripts/regen_data.py`
3. Run benchmark: `python scripts/run_benchmark.py`
4. View results: Check `results/results.csv` and `plots/` directory

### Scientific Contribution

This benchmark addresses a critical gap in climate forecasting research by providing:
- Multi-dimensional evaluation framework
- Fair comparison methodology (separating univariate and multivariate models)
- Energy efficiency profiling
- Reproducible experimental setup
- Comprehensive visualization suite

---

*For detailed information, see other documentation files in this directory.*

