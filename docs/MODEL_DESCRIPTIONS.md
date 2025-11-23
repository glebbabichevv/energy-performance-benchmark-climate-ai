# Model Descriptions

This document provides detailed descriptions of all models implemented in the benchmark.

## Univariate Models

### Moving Average

**Type**: Baseline, Statistical  
**Input**: Temperature time series (1D)  
**Output**: Temperature forecast (1D)

**Description**:  
Moving Average is a simple baseline model that uses the average of the last N days to predict future values. It serves as a reference point to compare more sophisticated models against.

**How it works**:
- Calculates the mean of the last 7 days
- Uses this value as the forecast for all future time steps

**Pros**:
- Extremely fast (milliseconds)
- No training required
- Minimal memory usage
- Interpretable

**Cons**:
- Cannot capture trends or seasonality
- Poor accuracy for complex patterns
- No uncertainty quantification

**Use case**: Baseline comparison, very fast predictions, resource-constrained environments

---

### ARIMA

**Type**: Statistical, Time Series  
**Input**: Temperature time series (1D)  
**Output**: Temperature forecast (1D)

**Description**:  
ARIMA (AutoRegressive Integrated Moving Average) is a classical statistical model for time series forecasting. It combines autoregression, differencing, and moving average components.

**How it works**:
- Automatically selects optimal order (p, d, q) using AIC
- Models trends through differencing
- Captures autocorrelation in residuals

**Pros**:
- Well-established methodology
- Good for stationary time series
- Provides confidence intervals
- Fast training and inference

**Cons**:
- Assumes linear relationships
- Requires stationarity
- Limited to univariate forecasting
- May struggle with complex seasonality

**Use case**: Traditional time series analysis, when interpretability is important

---

### Prophet

**Type**: Statistical, Decomposition-based  
**Input**: Temperature time series (1D)  
**Output**: Temperature forecast (1D)

**Description**:  
Prophet is Facebook's time series forecasting tool designed for business time series. It decomposes time series into trend, seasonality, and holiday components.

**How it works**:
- Fits additive or multiplicative seasonality
- Handles missing data and outliers
- Provides uncertainty estimates
- Supports custom seasonality patterns

**Pros**:
- Robust to missing data
- Handles multiple seasonalities
- Good default parameters
- Provides uncertainty intervals

**Cons**:
- Slower than ARIMA
- Requires more memory
- May overfit on small datasets
- Limited to univariate forecasting

**Use case**: Business forecasting, seasonal patterns, when uncertainty estimates are needed

---

## Multivariate Models

### LSTM

**Type**: Deep Learning, Recurrent Neural Network  
**Input**: Multivariate time series (temperature, humidity, pressure)  
**Output**: Temperature forecast (1D)

**Description**:  
LSTM (Long Short-Term Memory) is a type of recurrent neural network designed to capture long-term dependencies in sequential data. Our implementation uses multivariate input to predict univariate output.

**How it works**:
- Processes sequences of 30 days
- Uses 2-layer LSTM with 64 hidden units
- Learns relationships between temperature, humidity, and pressure
- Predicts temperature using learned patterns

**Pros**:
- Can capture complex temporal patterns
- Handles multivariate input
- Learns non-linear relationships
- Good for long sequences

**Cons**:
- Requires significant training time
- Needs large datasets
- High memory usage
- May overfit on small data

**Use case**: Complex patterns, multivariate dependencies, when accuracy is prioritized

---

### N-BEATS

**Type**: Deep Learning, Neural Basis Expansion  
**Input**: Multivariate time series (temperature, humidity, pressure)  
**Output**: Temperature forecast (1D)

**Description**:  
N-BEATS (Neural Basis Expansion Analysis for Time Series) is a state-of-the-art deep learning architecture that uses interpretable basis functions for forecasting.

**How it works**:
- Decomposes time series into trend and seasonality components
- Uses multiple blocks to capture different patterns
- Each block learns basis functions
- Combines forecasts from all blocks

**Pros**:
- State-of-the-art accuracy
- Interpretable components (trend/seasonality)
- Handles multiple seasonalities
- Good generalization

**Cons**:
- Complex architecture
- Longer training time
- Requires more data
- Higher computational cost

**Use case**: High-accuracy requirements, interpretable deep learning, complex seasonality

---

### Temporal Fusion Transformer (TFT)

**Type**: Deep Learning, Transformer-based  
**Input**: Multivariate time series (temperature, humidity, pressure)  
**Output**: Temperature forecast (1D)

**Description**:  
TFT is a transformer-based architecture specifically designed for time series forecasting. It uses attention mechanisms to identify important temporal patterns.

**How it works**:
- Uses transformer encoder layers
- Applies attention to temporal patterns
- Processes multivariate input
- Projects to forecast horizon

**Pros**:
- Captures long-range dependencies
- Attention mechanism provides interpretability
- Handles multivariate input well
- Modern architecture

**Cons**:
- Very slow training
- High memory requirements
- Complex to tune
- May overfit on small datasets

**Use case**: Long-range dependencies, when attention patterns are important

---

## Large Language Models

### LLM Models (GPT-4o, Claude 3.5, Gemini 2.0)

**Type**: Large Language Model, Zero-shot  
**Input**: Tabular format of last N days (temperature, humidity, pressure)  
**Output**: Temperature forecast (1D)

**Description**:  
Large Language Models are evaluated in zero-shot mode, where they receive historical climate data as structured text and generate forecasts without fine-tuning.

**How it works**:
- Formats historical data as text prompt
- Sends prompt to LLM API
- LLM generates forecast as JSON array
- Parses and validates response

**Pros**:
- No training required
- Can leverage general knowledge
- Flexible prompt engineering
- Potential for reasoning about patterns

**Cons**:
- Requires API access (costs money)
- Slower due to API calls
- Less reliable (may not follow format)
- Higher latency
- Energy consumption at data centers

**Use case**: Exploration of LLM capabilities, zero-shot forecasting research

**Status**: Currently implemented but optional (requires API keys)

---

## Model Comparison Summary

| Model | Type | Input | Training | Speed | Accuracy | Energy |
|-------|------|-------|----------|-------|----------|--------|
| Moving Average | Baseline | 1D | None | ⚡⚡⚡ | ⭐ | ⚡⚡⚡ |
| ARIMA | Statistical | 1D | Fast | ⚡⚡ | ⭐⭐ | ⚡⚡⚡ |
| Prophet | Statistical | 1D | Medium | ⚡⚡ | ⭐⭐ | ⚡⚡ |
| LSTM | Deep Learning | 3D | Slow | ⚡ | ⭐⭐⭐ | ⚡ |
| N-BEATS | Deep Learning | 3D | Slow | ⚡ | ⭐⭐⭐⭐ | ⚡ |
| TFT | Deep Learning | 3D | Very Slow | ⚡ | ⭐⭐⭐ | ⚡ |
| LLMs | Zero-shot | Text | None | ⚡ | ⭐⭐ | ⚡ |

*Legend: ⚡ = Speed/Energy (more ⚡ = faster/lower energy), ⭐ = Accuracy (more ⭐ = better)*

---

*For implementation details, see source code in `models/` directory.*

