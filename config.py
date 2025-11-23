"""
Configuration file for benchmark settings.
"""

# Model categories
MULTIVARIATE_MODELS = ["LSTM", "TFT", "N-BEATS", "NBEATS", "LLM", "GPT-4o", "Claude 3.5", "Gemini 2.0"]
UNIVARIATE_MODELS = ["Moving Average", "ARIMA", "Prophet"]

# Model name mapping (for consistency)
MODEL_NAME_MAPPING = {
    "N-BEATS": "N-BEATS",
    "NBEATS": "N-BEATS"
}

# Input features for multivariate models
INPUT_FEATURES = ["temperature", "humidity", "pressure"]

# Target variable (what we predict)
TARGET = "temperature"

# Forecast horizon
DEFAULT_HORIZON = 30

# Train/test split
DEFAULT_TRAIN_RATIO = 0.8

