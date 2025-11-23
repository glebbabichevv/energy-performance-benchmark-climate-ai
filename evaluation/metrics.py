"""
Metrics calculation for model evaluation.
"""

import numpy as np


def rmse(y_true, y_pred):
    """
    Calculate Root Mean Squared Error.
    
    Parameters:
    -----------
    y_true : np.array
        True values
    y_pred : np.array
        Predicted values
    
    Returns:
    --------
    float
        RMSE value
    """
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    """
    Calculate Mean Absolute Error.
    
    Parameters:
    -----------
    y_true : np.array
        True values
    y_pred : np.array
        Predicted values
    
    Returns:
    --------
    float
        MAE value
    """
    return np.mean(np.abs(y_true - y_pred))


def mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error.
    
    Parameters:
    -----------
    y_true : np.array
        True values
    y_pred : np.array
        Predicted values
    
    Returns:
    --------
    float
        MAPE value (in percentage)
    """
    # Avoid division by zero
    mask = y_true != 0
    if not np.any(mask):
        return np.inf
    
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_predictions(y_true, y_pred):
    """
    Evaluate predictions using all metrics.
    
    Parameters:
    -----------
    y_true : np.array
        True values
    y_pred : np.array
        Predicted values
    
    Returns:
    --------
    dict
        Dictionary containing all metrics
    """
    return {
        'RMSE': rmse(y_true, y_pred),
        'MAE': mae(y_true, y_pred),
        'MAPE': mape(y_true, y_pred)
    }

