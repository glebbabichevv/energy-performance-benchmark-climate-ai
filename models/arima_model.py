"""
ARIMA model for climate forecasting.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings('ignore')


def predict(data, horizon=30, target_col='temperature'):
    """
    Train ARIMA model and make predictions.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Time series data with date and target column
    horizon : int
        Number of days to forecast
    target_col : str
        Column name to forecast (default: 'temperature')
    
    Returns:
    --------
    np.array
        Predictions for the forecast horizon
    """
    # Extract time series
    ts = data[target_col].values
    
    # Auto ARIMA - try different orders
    best_aic = np.inf
    best_model = None
    best_order = None
    
    # Try common ARIMA orders
    orders = [(1, 1, 1), (2, 1, 2), (1, 1, 0), (0, 1, 1), (2, 1, 1)]
    
    for order in orders:
        try:
            model = ARIMA(ts, order=order)
            fitted_model = model.fit()
            if fitted_model.aic < best_aic:
                best_aic = fitted_model.aic
                best_model = fitted_model
                best_order = order
        except:
            continue
    
    # Fallback to simple ARIMA(1,1,1) if no model found
    if best_model is None:
        try:
            model = ARIMA(ts, order=(1, 1, 1))
            best_model = model.fit()
        except:
            # Last resort: simple differencing
            model = ARIMA(ts, order=(0, 1, 0))
            best_model = model.fit()
    
    # Make predictions
    forecast = best_model.forecast(steps=horizon)
    
    return forecast.values if hasattr(forecast, 'values') else np.array(forecast)

