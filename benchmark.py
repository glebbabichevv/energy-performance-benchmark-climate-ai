"""
Unified benchmark pipeline for all models.
"""

import pandas as pd
import numpy as np
import time
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluation.metrics import evaluate_predictions
from evaluation.profiler import profile_model, get_vram_usage_mb, get_ram_usage_mb
from evaluation.energy import estimate_energy_consumption
from config import MULTIVARIATE_MODELS, UNIVARIATE_MODELS, INPUT_FEATURES, TARGET


def run_model(model_name, train_data, test_data, horizon=30, target_col='temperature'):
    """
    Run a single model and return predictions with profiling.
    
    Parameters:
    -----------
    model_name : str
        Name of the model to run
    train_data : pd.DataFrame
        Training data
    test_data : pd.DataFrame
        Test data (for evaluation)
    horizon : int
        Forecast horizon
    target_col : str
        Target column name
    
    Returns:
    --------
    dict
        Dictionary with predictions and profiling results
    """
    print(f"\n{'='*60}")
    print(f"Running {model_name}...")
    print(f"{'='*60}")
    
    # Combine train and test for model input (models use all available data)
    full_data = pd.concat([train_data, test_data], ignore_index=True)
    
    # Import model based on name
    model_func = None
    model_kwargs = {}
    
    if model_name == 'ARIMA':
        from models.arima_model import predict as arima_predict
        model_func = lambda: arima_predict(full_data, horizon=horizon, target_col=target_col)
    
    elif model_name == 'Prophet':
        from models.prophet_model import predict as prophet_predict
        model_func = lambda: prophet_predict(full_data, horizon=horizon, target_col=target_col)
    
    elif model_name == 'Moving Average':
        from models.moving_average import predict as ma_predict
        model_func = lambda: ma_predict(full_data, horizon=horizon, target_col=target_col)
    
    elif model_name == 'LSTM':
        from models.lstm_model import predict as lstm_predict
        # Multivariate model - pass input_features
        model_func = lambda: lstm_predict(
            full_data, 
            horizon=horizon, 
            target_col=target_col,
            input_features=INPUT_FEATURES
        )
    
    elif model_name == 'N-BEATS' or model_name == 'NBEATS':
        from models.nbeats_model import predict as nbeats_predict
        # Multivariate model - pass input_features
        model_func = lambda: nbeats_predict(
            full_data, 
            horizon=horizon, 
            target_col=target_col,
            input_features=INPUT_FEATURES
        )
    
    elif model_name == 'TFT':
        from models.tft_model import predict as tft_predict
        # Multivariate model - pass input_features
        model_func = lambda: tft_predict(
            full_data, 
            horizon=horizon, 
            target_col=target_col,
            input_features=INPUT_FEATURES
        )
    
    elif model_name == 'GPT-4o':
        from models.llm_model import predict as llm_predict
        model_func = lambda: llm_predict(full_data, horizon=horizon, target_col=target_col, model_name='gpt-4o')
    
    elif model_name == 'Claude 3.5':
        from models.llm_model import predict as llm_predict
        model_func = lambda: llm_predict(full_data, horizon=horizon, target_col=target_col, model_name='claude-3.5')
    
    elif model_name == 'Gemini 2.0':
        from models.llm_model import predict as llm_predict
        model_func = lambda: llm_predict(full_data, horizon=horizon, target_col=target_col, model_name='gemini-2.0')
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Profile model execution
    try:
        profile_results = profile_model(model_func)
        result = profile_results['result']
        
        # Handle models that return (predictions, loss_history) tuple
        loss_history = None
        if isinstance(result, tuple) and len(result) == 2:
            predictions, loss_history = result
        else:
            predictions = result
        
        # Ensure predictions are numpy array
        if not isinstance(predictions, np.ndarray):
            predictions = np.array(predictions)
        
        # Ensure correct length
        if len(predictions) != horizon:
            if len(predictions) > horizon:
                predictions = predictions[:horizon]
            else:
                # Extend with last value
                last_val = predictions[-1] if len(predictions) > 0 else train_data[target_col].iloc[-1]
                predictions = np.concatenate([predictions, np.full(horizon - len(predictions), last_val)])
        
        # Get true values for evaluation
        true_values = test_data[target_col].head(horizon).values
        
        # Evaluate predictions
        metrics = evaluate_predictions(true_values, predictions)
        
        # Calculate energy consumption
        runtime_seconds = profile_results['latency_ms'] / 1000.0
        energy_results = estimate_energy_consumption(
            runtime_seconds=runtime_seconds,
            cpu_utilization_percent=profile_results['cpu_utilization_percent'],
            gpu_utilization_percent=profile_results.get('gpu_utilization_percent', 0)
        )
        
        # Combine all results
        results = {
            'model': model_name,
            'predictions': predictions,
            'true_values': true_values,
            **metrics,
            'latency_ms': profile_results['latency_ms'],
            'ram_usage_mb': profile_results['ram_usage_mb'],
            'vram_usage_mb': profile_results['vram_usage_mb'],
            'cpu_utilization_percent': profile_results['cpu_utilization_percent'],
            'gpu_utilization_percent': profile_results.get('gpu_utilization_percent', 0),
            **energy_results
        }
        
        # Add loss history if available
        if loss_history is not None:
            results['loss_history'] = loss_history
        
        print(f"✓ {model_name} completed successfully")
        print(f"  RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}, MAPE: {metrics['MAPE']:.2f}%")
        print(f"  Latency: {profile_results['latency_ms']:.2f} ms")
        print(f"  Energy: {energy_results['total_energy_kwh']:.6f} kWh")
        
        return results
    
    except Exception as e:
        print(f"✗ Error running {model_name}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def run_all_models(train_data, test_data, horizon=30, target_col='temperature', 
                   models_to_run=None):
    """
    Run all models and collect results.
    Separates univariate and multivariate models.
    
    Parameters:
    -----------
    train_data : pd.DataFrame
        Training data
    test_data : pd.DataFrame
        Test data
    horizon : int
        Forecast horizon
    target_col : str
        Target column name
    models_to_run : list or None
        List of model names to run. If None, runs all models.
    
    Returns:
    --------
    dict
        Dictionary with 'univariate' and 'multivariate' keys containing result lists
    """
    # Default models to run
    if models_to_run is None:
        models_to_run = [
            'Moving Average',
            'ARIMA',
            'Prophet',
            'LSTM',
            'N-BEATS',
            'TFT',
            # LLMs are optional (require API keys)
            # 'GPT-4o',
            # 'Claude 3.5',
            # 'Gemini 2.0',
        ]
    
    univariate_results = []
    multivariate_results = []
    
    print("\n" + "="*60)
    print("SECTION A: UNIVARIATE MODELS")
    print("="*60)
    
    for model_name in models_to_run:
        if model_name in UNIVARIATE_MODELS:
            result = run_model(model_name, train_data, test_data, horizon, target_col)
            if result is not None:
                result['model_category'] = 'univariate'
                univariate_results.append(result)
    
    print("\n" + "="*60)
    print("SECTION B: MULTIVARIATE MODELS")
    print("="*60)
    
    for model_name in models_to_run:
        if model_name in MULTIVARIATE_MODELS:
            result = run_model(model_name, train_data, test_data, horizon, target_col)
            if result is not None:
                result['model_category'] = 'multivariate'
                multivariate_results.append(result)
    
    return {
        'univariate': univariate_results,
        'multivariate': multivariate_results,
        'all': univariate_results + multivariate_results
    }

