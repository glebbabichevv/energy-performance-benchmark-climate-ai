"""
Plotting utilities for benchmark results.
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


def plot_accuracy_metrics(results_df, output_path='plots/accuracy_metrics.png'):
    """
    Plot accuracy metrics comparison.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and metrics
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = results_df['model'].values
    rmse_values = results_df['RMSE'].values
    mae_values = results_df['MAE'].values
    mape_values = results_df['MAPE'].values
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Normalize values for better visualization
    rmse_norm = rmse_values / rmse_values.max() if rmse_values.max() > 0 else rmse_values
    mae_norm = mae_values / mae_values.max() if mae_values.max() > 0 else mae_values
    mape_norm = mape_values / mape_values.max() if mape_values.max() > 0 else mape_values
    
    ax.bar(x - width, rmse_norm, width, label='RMSE (normalized)', alpha=0.8)
    ax.bar(x, mae_norm, width, label='MAE (normalized)', alpha=0.8)
    ax.bar(x + width, mape_norm, width, label='MAPE (normalized)', alpha=0.8)
    
    ax.set_xlabel('Models', fontsize=12)
    ax.set_ylabel('Normalized Error (lower is better)', fontsize=12)
    ax.set_title('Accuracy Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved accuracy plot to {output_path}")


def plot_latency(results_df, output_path='plots/latency_comparison.png'):
    """
    Plot latency comparison (all models).
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and latency
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = results_df['model'].values
    latency = results_df['latency_ms'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, latency, alpha=0.8, color='steelblue')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, latency)):
        ax.text(val, i, f' {val:.1f} ms', va='center', fontsize=10)
    
    ax.set_xlabel('Latency (milliseconds)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Model Latency Comparison (All Models)', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved latency plot to {output_path}")


def plot_latency_univariate(results_df, output_path='plots/latency_comparison_univariate.png'):
    """
    Plot latency comparison for univariate models only.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and latency
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = results_df['model'].values
    latency = results_df['latency_ms'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, latency, alpha=0.8, color='steelblue')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, latency)):
        ax.text(val, i, f' {val:.1f} ms', va='center', fontsize=10)
    
    ax.set_xlabel('Latency (milliseconds)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Latency Comparison: Univariate Models Only', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add note
    ax.text(0.02, 0.98, 
            'Note: Univariate models predict 1 target (temperature).\nMultivariate models predict 3 targets.\nLatency comparisons are NOT directly comparable.',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved univariate latency plot to {output_path}")


def plot_latency_multivariate(results_df, output_path='plots/latency_multivariate.png'):
    """
    Plot latency comparison for multivariate models only.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and latency
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Filter only multivariate models
    if 'model_category' in results_df.columns:
        multivariate_df = results_df[results_df['model_category'] == 'multivariate'].copy()
    else:
        # Fallback: filter by model names
        from config import MULTIVARIATE_MODELS
        multivariate_df = results_df[results_df['model'].isin(MULTIVARIATE_MODELS)].copy()
    
    if len(multivariate_df) == 0:
        print("Warning: No multivariate models found for latency comparison")
        return
    
    models = multivariate_df['model'].values
    latency = multivariate_df['latency_ms'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, latency, alpha=0.8, color='coral')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, latency)):
        ax.text(val, i, f' {val:.1f} ms', va='center', fontsize=10)
    
    ax.set_xlabel('Latency (milliseconds)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Latency Comparison: Multivariate Models Only', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add note
    ax.text(0.02, 0.98, 
            'Note: Univariate models predict 1 target.\nMultivariate models predict 3 targets.\nLatency is NOT directly comparable.',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved multivariate latency plot to {output_path}")


def plot_energy(results_df, output_path='plots/energy_consumption.png'):
    """
    Plot energy consumption comparison (all models).
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and energy metrics
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = results_df['model'].values
    energy_kwh = results_df['total_energy_kwh'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, energy_kwh, alpha=0.8, color='darkgreen')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, energy_kwh)):
        ax.text(val, i, f' {val:.6f} kWh', va='center', fontsize=10)
    
    ax.set_xlabel('Energy Consumption (kWh)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Energy Consumption Comparison (All Models)', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved energy plot to {output_path}")


def plot_energy_univariate(results_df, output_path='plots/energy_consumption_univariate.png'):
    """
    Plot energy consumption comparison for univariate models only.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and energy metrics
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = results_df['model'].values
    energy_kwh = results_df['total_energy_kwh'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, energy_kwh, alpha=0.8, color='darkgreen')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, energy_kwh)):
        ax.text(val, i, f' {val:.6f} kWh', va='center', fontsize=10)
    
    ax.set_xlabel('Energy Consumption (kWh)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Energy Consumption Comparison: Univariate Models Only', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add note
    ax.text(0.02, 0.98, 
            'Note: Univariate models predict 1 target (temperature).\nMultivariate models predict 3 targets.\nEnergy consumption comparisons are NOT directly comparable.',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved univariate energy plot to {output_path}")


def plot_energy_multivariate(results_df, output_path='plots/energy_consumption_multivariate.png'):
    """
    Plot energy consumption comparison for multivariate models only.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with model names and energy metrics
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Filter only multivariate models
    if 'model_category' in results_df.columns:
        multivariate_df = results_df[results_df['model_category'] == 'multivariate'].copy()
    else:
        # Fallback: filter by model names
        from config import MULTIVARIATE_MODELS
        multivariate_df = results_df[results_df['model'].isin(MULTIVARIATE_MODELS)].copy()
    
    if len(multivariate_df) == 0:
        print("Warning: No multivariate models found for energy comparison")
        return
    
    models = multivariate_df['model'].values
    energy_kwh = multivariate_df['total_energy_kwh'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.barh(models, energy_kwh, alpha=0.8, color='darkgreen')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, energy_kwh)):
        ax.text(val, i, f' {val:.6f} kWh', va='center', fontsize=10)
    
    ax.set_xlabel('Energy Consumption (kWh)', fontsize=12)
    ax.set_ylabel('Models', fontsize=12)
    ax.set_title('Energy Consumption Comparison: Multivariate Models Only', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add note
    ax.text(0.02, 0.98, 
            'Note: Univariate models predict 1 target.\nMultivariate models predict 3 targets.\nEnergy consumption is NOT directly comparable.',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved multivariate energy plot to {output_path}")


def plot_combined_leaderboard(results_df, output_path='plots/combined_leaderboard.png'):
    """
    Plot combined leaderboard with multiple metrics.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with all metrics
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create composite score (lower is better for errors, latency, energy)
    # Normalize each metric to 0-1 scale
    results = results_df.copy()
    
    # Remove existing normalized columns if they exist
    norm_cols = [col for col in results.columns if col.endswith('_norm')]
    if norm_cols:
        results = results.drop(columns=norm_cols)
    
    # Normalize metrics (lower is better)
    for col in ['RMSE', 'MAE', 'MAPE', 'latency_ms', 'total_energy_kwh']:
        if col in results.columns:
            max_val = results[col].max()
            min_val = results[col].min()
            if max_val > min_val:
                results[f'{col}_norm'] = (results[col] - min_val) / (max_val - min_val)
            else:
                results[f'{col}_norm'] = 0.5
    
    # Calculate composite score (weighted average)
    weights = {
        'RMSE_norm': 0.25,
        'MAE_norm': 0.25,
        'MAPE_norm': 0.20,
        'latency_ms_norm': 0.15,
        'total_energy_kwh_norm': 0.15
    }
    
    results['composite_score'] = sum(
        results[f'{col}_norm'] * weight 
        for col, weight in weights.items() 
        if f'{col}_norm' in results.columns
    )
    
    # Sort by composite score
    results = results.sort_values('composite_score')
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Comprehensive Model Benchmark (Accuracy Only - Temperature)', fontsize=16, fontweight='bold')
    
    models = results['model'].values
    
    # RMSE
    axes[0, 0].barh(models, results['RMSE'].values, alpha=0.8, color='coral')
    axes[0, 0].set_title('RMSE (lower is better)', fontweight='bold')
    axes[0, 0].set_xlabel('RMSE')
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # MAE
    axes[0, 1].barh(models, results['MAE'].values, alpha=0.8, color='lightblue')
    axes[0, 1].set_title('MAE (lower is better)', fontweight='bold')
    axes[0, 1].set_xlabel('MAE')
    axes[0, 1].grid(axis='x', alpha=0.3)
    
    # MAPE
    axes[0, 2].barh(models, results['MAPE'].values, alpha=0.8, color='lightgreen')
    axes[0, 2].set_title('MAPE % (lower is better)', fontweight='bold')
    axes[0, 2].set_xlabel('MAPE (%)')
    axes[0, 2].grid(axis='x', alpha=0.3)
    
    # Latency
    axes[1, 0].barh(models, results['latency_ms'].values, alpha=0.8, color='gold')
    axes[1, 0].set_title('Latency (lower is better)', fontweight='bold')
    axes[1, 0].set_xlabel('Latency (ms)')
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # Energy
    axes[1, 1].barh(models, results['total_energy_kwh'].values, alpha=0.8, color='plum')
    axes[1, 1].set_title('Energy Consumption (lower is better)', fontweight='bold')
    axes[1, 1].set_xlabel('Energy (kWh)')
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    # Composite Score
    axes[1, 2].barh(models, results['composite_score'].values, alpha=0.8, color='salmon')
    axes[1, 2].set_title('Composite Score (lower is better)', fontweight='bold')
    axes[1, 2].set_xlabel('Composite Score')
    axes[1, 2].grid(axis='x', alpha=0.3)
    
    # Add note about model differences
    note_text = ('Note: Univariate models predict only 1 target.\n'
                 'Multivariate models predict 3 targets.\n'
                 'Energy & latency are NOT directly comparable.')
    fig.text(0.5, 0.02, note_text, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved combined leaderboard to {output_path}")


def plot_forecast_comparison(historical_data, predictions, true_values, model_name, 
                            output_path='results/graphs/forecast_comparison.png'):
    """
    Plot forecast comparison for a single model (history vs forecast).
    
    Parameters:
    -----------
    historical_data : np.array or pd.Series
        Historical temperature data
    predictions : np.array
        Model predictions
    true_values : np.array
        True values for comparison
    model_name : str
        Name of the model
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Historical data
    hist_len = len(historical_data)
    hist_x = np.arange(hist_len)
    ax.plot(hist_x, historical_data, 'b-', linewidth=2, label='Historical Temperature', alpha=0.7)
    
    # Forecast
    forecast_x = np.arange(hist_len, hist_len + len(predictions))
    ax.plot(forecast_x, predictions, 'r-', linewidth=2, label='Forecast', alpha=0.8)
    
    # True values (if available)
    if len(true_values) == len(predictions):
        ax.plot(forecast_x, true_values, 'g--', linewidth=1.5, label='True Values', alpha=0.6)
    
    # Vertical line separating history and forecast
    ax.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Days', fontsize=12)
    ax.set_ylabel('Temperature (°C)', fontsize=12)
    ax.set_title(f'Forecast Comparison: {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved forecast comparison to {output_path}")


def plot_all_models_overlay(results_dict, historical_data, output_path='results/graphs/forecast_full_overlay.png'):
    """
    Plot overlay comparison of all models' forecasts.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and dicts with 'predictions' as values
    historical_data : np.array or pd.Series
        Historical temperature data
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    colors = {
        'Moving Average': 'green',
        'ARIMA': 'blue',
        'Prophet': 'purple',
        'LSTM': 'red',
        'N-BEATS': 'orange',
        'TFT': 'cyan'
    }
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Historical data
    hist_len = len(historical_data)
    hist_x = np.arange(hist_len)
    ax.plot(hist_x, historical_data, 'k-', linewidth=2.5, label='Historical', alpha=0.8)
    
    # Forecasts
    forecast_x = np.arange(hist_len, hist_len + len(list(results_dict.values())[0]['predictions']))
    
    for model_name, result in results_dict.items():
        if 'predictions' in result:
            color = colors.get(model_name, 'gray')
            ax.plot(forecast_x, result['predictions'], '-', linewidth=2, 
                   label=model_name, alpha=0.7, color=color)
    
    # Vertical line
    ax.axvline(x=hist_len - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
    
    ax.set_xlabel('Days', fontsize=12)
    ax.set_ylabel('Temperature (°C)', fontsize=12)
    ax.set_title('All Models Forecast Overlay Comparison (Temperature Prediction)', fontsize=16, fontweight='bold')
    ax.legend(loc='best', ncol=2)
    ax.grid(alpha=0.3)
    
    # Add note about valid comparison
    ax.text(0.02, 0.02, 
            'Note: All models predict the same target (temperature).\nThis comparison is valid for accuracy evaluation.',
            transform=ax.transAxes, fontsize=9, verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved overlay plot to {output_path}")


def plot_error_distribution(results_dict, output_path='results/graphs/error_distribution.png'):
    """
    Plot error distribution for all models.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and dicts with 'predictions' and 'true_values'
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Error Distribution by Model', fontsize=16, fontweight='bold')
    
    axes = axes.flatten()
    
    for idx, (model_name, result) in enumerate(results_dict.items()):
        if idx >= len(axes):
            break
        
        if 'predictions' in result and 'true_values' in result:
            errors = result['true_values'] - result['predictions']
            axes[idx].hist(errors, bins=30, alpha=0.7, edgecolor='black')
            axes[idx].set_title(f'{model_name}', fontweight='bold')
            axes[idx].set_xlabel('Error (True - Predicted)')
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(alpha=0.3)
            axes[idx].axvline(x=0, color='red', linestyle='--', linewidth=1)
    
    # Hide unused subplots
    for idx in range(len(results_dict), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved error distribution to {output_path}")


def plot_error_boxplot(results_dict, output_path='results/graphs/error_boxplot.png'):
    """
    Plot boxplot of errors for all models.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with model names as keys and dicts with 'predictions' and 'true_values'
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    errors_data = []
    labels = []
    
    for model_name, result in results_dict.items():
        if 'predictions' in result and 'true_values' in result:
            errors = result['true_values'] - result['predictions']
            errors_data.append(errors)
            labels.append(model_name)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bp = ax.boxplot(errors_data, labels=labels, patch_artist=True)
    
    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(bp['boxes'])))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_ylabel('Error (True - Predicted)', fontsize=12)
    ax.set_xlabel('Models', fontsize=12)
    ax.set_title('Error Distribution Boxplot', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved error boxplot to {output_path}")


def plot_correlation_matrix(data, output_path='results/graphs/correlation_matrix.png'):
    """
    Plot correlation matrix for climate features.
    
    Parameters:
    -----------
    data : pd.DataFrame
        DataFrame with columns: temperature, humidity, pressure
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Calculate correlation
    corr_cols = ['temperature', 'humidity', 'pressure']
    corr_data = data[corr_cols].corr()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(corr_data, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    
    # Add text annotations
    for i in range(len(corr_data)):
        for j in range(len(corr_data)):
            text = ax.text(j, i, f'{corr_data.iloc[i, j]:.2f}',
                         ha="center", va="center", color="black", fontweight='bold')
    
    ax.set_xticks(np.arange(len(corr_cols)))
    ax.set_yticks(np.arange(len(corr_cols)))
    ax.set_xticklabels(corr_cols)
    ax.set_yticklabels(corr_cols)
    ax.set_title('Climate Features Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation Coefficient', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved correlation matrix to {output_path}")


def plot_seasonality(data, output_path_base='results/graphs/seasonality'):
    """
    Plot seasonality patterns for temperature, humidity, and pressure.
    
    Parameters:
    -----------
    data : pd.DataFrame
        DataFrame with columns: date, temperature, humidity, pressure
    output_path_base : str
        Base path for output files
    """
    os.makedirs(os.path.dirname(output_path_base), exist_ok=True)
    
    # Ensure date is datetime
    if not pd.api.types.is_datetime64_any_dtype(data['date']):
        data['date'] = pd.to_datetime(data['date'])
    
    # Extract month
    data['month'] = data['date'].dt.month
    
    # Plot for each feature
    features = {
        'temperature': 'Temperature (°C)',
        'humidity': 'Humidity (%)',
        'pressure': 'Pressure (hPa)'
    }
    
    for feature, ylabel in features.items():
        if feature in data.columns:
            monthly_avg = data.groupby('month')[feature].mean()
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            ax.plot(monthly_avg.index, monthly_avg.values, 'o-', linewidth=2, 
                   markersize=8, color='steelblue')
            ax.set_xticks(range(1, 13))
            ax.set_xticklabels(months)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_xlabel('Month', fontsize=12)
            ax.set_title(f'Seasonal Pattern: {ylabel}', fontsize=14, fontweight='bold')
            ax.grid(alpha=0.3)
            
            plt.tight_layout()
            output_path = f'{output_path_base}_{feature}.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Saved seasonality plot to {output_path}")


def plot_loss_curves(loss_history, model_name, output_path='results/graphs/loss_curve.png'):
    """
    Plot training loss curves for deep learning models.
    
    Parameters:
    -----------
    loss_history : dict
        Dictionary with 'train_loss' and optionally 'val_loss' lists
    model_name : str
        Name of the model
    output_path : str
        Path to save the plot
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(loss_history['train_loss']) + 1)
    ax.plot(epochs, loss_history['train_loss'], 'b-', linewidth=2, 
           label='Train Loss', alpha=0.8)
    
    if 'val_loss' in loss_history and len(loss_history['val_loss']) > 0:
        ax.plot(epochs, loss_history['val_loss'], 'r-', linewidth=2, 
               label='Validation Loss', alpha=0.8)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title(f'Training Curves: {model_name}', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved loss curve to {output_path}")


def create_all_plots(results_df, output_dir='plots'):
    """
    Create all plots and save them according to the new structure.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe
    output_dir : str
        Output directory for plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # (A) ACCURACY METRICS - Compare ALL models together (valid comparison)
    plot_accuracy_metrics(results_df, f'{output_dir}/accuracy_metrics.png')
    
    # (B) COMBINED LEADERBOARD - All models with note (accuracy only)
    plot_combined_leaderboard(results_df, f'{output_dir}/combined_leaderboard.png')
    
    # (C) LATENCY - Separate comparisons
    # Univariate models only
    if 'model_category' in results_df.columns:
        univariate_df = results_df[results_df['model_category'] == 'univariate']
        if len(univariate_df) > 0:
            plot_latency_univariate(univariate_df, f'{output_dir}/latency_comparison_univariate.png')
    
    # Multivariate models only
    plot_latency_multivariate(results_df, f'{output_dir}/latency_multivariate.png')
    
    # (D) ENERGY - Separate comparisons
    # Univariate models only
    if 'model_category' in results_df.columns:
        univariate_df = results_df[results_df['model_category'] == 'univariate']
        if len(univariate_df) > 0:
            plot_energy_univariate(univariate_df, f'{output_dir}/energy_consumption_univariate.png')
    
    # Multivariate models only
    plot_energy_multivariate(results_df, f'{output_dir}/energy_consumption_multivariate.png')


def create_detailed_plots(univariate_results_dict, multivariate_results_dict, 
                          historical_data, full_data, output_dir='results/graphs'):
    """
    Create all detailed plots (forecasts, errors, seasonality, etc.) separated by category.
    
    Parameters:
    -----------
    univariate_results_dict : dict
        Dictionary with univariate model results
    multivariate_results_dict : dict
        Dictionary with multivariate model results
    historical_data : np.array or pd.Series
        Historical temperature data
    full_data : pd.DataFrame
        Full dataset with date, temperature, humidity, pressure
    output_dir : str
        Output directory for graphs
    """
    # Create subdirectories
    univariate_dir = os.path.join(output_dir, 'single_variate')
    multivariate_dir = os.path.join(output_dir, 'multivariate')
    os.makedirs(univariate_dir, exist_ok=True)
    os.makedirs(multivariate_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # ===== UNIVARIATE MODELS =====
    if univariate_results_dict:
        print("\nCreating univariate model plots...")
        
        # 1. Individual forecast comparisons
        for model_name, result in univariate_results_dict.items():
            if 'predictions' in result:
                # Clean model name for filename
                clean_name = model_name.replace(" ", "")
                plot_forecast_comparison(
                    historical_data,
                    result['predictions'],
                    result.get('true_values', []),
                    model_name,
                    f'{univariate_dir}/forecast_single_{clean_name}.png'
                )
        
        # 2. Overlay comparison (univariate only)
        plot_all_models_overlay(univariate_results_dict, historical_data, 
                               f'{univariate_dir}/forecast_single_overlay.png')
        
        # 3. Error distribution
        plot_error_distribution(univariate_results_dict, 
                               f'{univariate_dir}/error_distribution.png')
        
        # 4. Error boxplot
        plot_error_boxplot(univariate_results_dict, 
                          f'{univariate_dir}/error_boxplot.png')
    
    # ===== MULTIVARIATE MODELS =====
    if multivariate_results_dict:
        print("\nCreating multivariate model plots...")
        
        # 1. Individual forecast comparisons
        for model_name, result in multivariate_results_dict.items():
            if 'predictions' in result:
                plot_forecast_comparison(
                    historical_data,
                    result['predictions'],
                    result.get('true_values', []),
                    model_name,
                    f'{multivariate_dir}/forecast_multi_{model_name.replace(" ", "")}.png'
                )
        
        # 2. Overlay comparison (multivariate only)
        plot_all_models_overlay(multivariate_results_dict, historical_data, 
                               f'{multivariate_dir}/forecast_multi_overlay.png')
        
        # 3. Error distribution
        plot_error_distribution(multivariate_results_dict, 
                               f'{multivariate_dir}/error_distribution.png')
        
        # 4. Error boxplot
        plot_error_boxplot(multivariate_results_dict, 
                          f'{multivariate_dir}/error_boxplot.png')
        
        # 5. Loss curves (only for multivariate DL models)
        for model_name, result in multivariate_results_dict.items():
            if 'loss_history' in result:
                clean_name = model_name.replace(" ", "").replace("-", "").lower()
                plot_loss_curves(
                    result['loss_history'],
                    model_name,
                    f'{multivariate_dir}/{clean_name}_loss_curve.png'
                )
        
        # 6. Seasonality plots (in multivariate folder)
        plot_seasonality(full_data, f'{multivariate_dir}/seasonality')
    
    # ===== COMMON PLOTS =====
    # Correlation matrix (in main graphs folder)
    plot_correlation_matrix(full_data, f'{output_dir}/correlation_matrix.png')
    
    # Global seasonality plots (in main graphs folder)
    plot_seasonality(full_data, f'{output_dir}/seasonality')
    
    # Full overlay (all models together) - in main graphs folder
    # This is valid because all models predict the same target: temperature
    all_results_dict = {**univariate_results_dict, **multivariate_results_dict}
    if all_results_dict:
        plot_all_models_overlay(all_results_dict, historical_data, 
                               f'{output_dir}/forecast_full_overlay.png')

