"""
Moving Average baseline model for climate forecasting.
"""

import pandas as pd
import numpy as np


def predict(data, horizon=30, target_col='temperature', window=7):
    """
    Simple moving average baseline.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data with date and target column
    horizon : int
        Number of days to forecast
    target_col : str
        Column name to forecast (default: 'temperature')
    window : int
        Moving average window size (default: 7 days)
    
    Returns:
    --------
    np.array
        Predictions for the forecast horizon
    """
    # Calculate moving average
    ts = data[target_col].values
    ma_value = np.mean(ts[-window:])
    
    # Forecast: use the last moving average value for all future points
    predictions = np.full(horizon, ma_value)
    
    return predictions

