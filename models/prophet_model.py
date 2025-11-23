"""
Prophet model for climate forecasting.
"""

import pandas as pd
import numpy as np
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')


def predict(data, horizon=30, target_col='temperature'):
    """
    Train Prophet model and make predictions.
    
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
    # Prepare data for Prophet (requires 'ds' and 'y' columns)
    df = pd.DataFrame({
        'ds': pd.to_datetime(data['date']),
        'y': data[target_col]
    })
    
    # Initialize and fit Prophet model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative'
    )
    
    try:
        model.fit(df)
    except:
        # Fallback to additive seasonality
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )
        model.fit(df)
    
    # Create future dataframe
    future = model.make_future_dataframe(periods=horizon)
    
    # Make predictions
    forecast = model.predict(future)
    
    # Extract only the forecasted values (last horizon points)
    predictions = forecast['yhat'].tail(horizon).values
    
    return predictions

