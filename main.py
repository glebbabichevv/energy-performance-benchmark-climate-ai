"""
Main script for running the complete benchmark.
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

from benchmark import run_all_models
from evaluation.plotter import create_all_plots, create_detailed_plots


def load_data(data_path='data/climate.csv'):
    """
    Load climate data from CSV.
    
    Parameters:
    -----------
    data_path : str
        Path to CSV file
    
    Returns:
    --------
    pd.DataFrame
        Loaded data
    """
    print(f"Loading data from {data_path}...")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"Loaded {len(df)} days of data")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nData columns: {list(df.columns)}")
    print(f"\nData preview:")
    print(df.head())
    print(f"\nData statistics:")
    print(df.describe())
    
    return df


def split_data(data, train_ratio=0.8):
    """
    Split data into train and test sets.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Full dataset
    train_ratio : float
        Ratio of data for training (default: 0.8)
    
    Returns:
    --------
    tuple
        (train_data, test_data)
    """
    split_idx = int(len(data) * train_ratio)
    train_data = data.iloc[:split_idx].copy()
    test_data = data.iloc[split_idx:].copy()
    
    print(f"\nData split:")
    print(f"  Training: {len(train_data)} days ({train_ratio*100:.0f}%)")
    print(f"  Test: {len(test_data)} days ({(1-train_ratio)*100:.0f}%)")
    
    return train_data, test_data


def save_results(results, output_path='results/results.csv'):
    """
    Save benchmark results to CSV.
    
    Parameters:
    -----------
    results : list
        List of result dictionaries
    output_path : str
        Path to save CSV
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Remove prediction arrays for CSV (keep only metrics)
    columns_to_save = [
        'model', 'RMSE', 'MAE', 'MAPE',
        'latency_ms', 'ram_usage_mb', 'vram_usage_mb',
        'cpu_utilization_percent', 'gpu_utilization_percent',
        'cpu_power_watts', 'gpu_power_watts', 'total_power_watts',
        'cpu_energy_joules', 'gpu_energy_joules', 'total_energy_joules',
        'cpu_energy_kwh', 'gpu_energy_kwh', 'total_energy_kwh'
    ]
    
    # Only include columns that exist
    columns_to_save = [col for col in columns_to_save if col in results_df.columns]
    results_df_save = results_df[columns_to_save].copy()
    
    # Round numeric columns
    numeric_columns = results_df_save.select_dtypes(include=[np.number]).columns
    results_df_save[numeric_columns] = results_df_save[numeric_columns].round(6)
    
    results_df_save.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to {output_path}")
    
    return results_df_save


def print_leaderboard(results_df):
    """
    Print formatted leaderboard.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe
    """
    print("\n" + "="*100)
    print("FINAL LEADERBOARD")
    print("="*100)
    
    # Work with a copy to avoid modifying original
    results = results_df.copy()
    
    # Create composite score for ranking
    if all(col in results.columns for col in ['RMSE', 'MAE', 'MAPE', 'latency_ms', 'total_energy_kwh']):
        # Remove existing normalized columns if they exist
        norm_cols = [col for col in results.columns if col.endswith('_norm')]
        if norm_cols:
            results = results.drop(columns=norm_cols)
        
        # Normalize metrics
        for col in ['RMSE', 'MAE', 'MAPE', 'latency_ms', 'total_energy_kwh']:
            max_val = results[col].max()
            min_val = results[col].min()
            if max_val > min_val:
                results[f'{col}_norm'] = (results[col] - min_val) / (max_val - min_val)
            else:
                results[f'{col}_norm'] = 0.5
        
        # Weighted composite score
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
    
    # Print table
    print(f"\n{'Rank':<6} {'Model':<20} {'RMSE':<10} {'MAE':<10} {'MAPE':<10} {'Latency (ms)':<15} {'Energy (kWh)':<15}")
    print("-" * 100)
    
    for idx, row in results.iterrows():
        rank = list(results_df.index).index(idx) + 1
        model = row['model']
        rmse_val = row['RMSE']
        mae_val = row['MAE']
        mape_val = row['MAPE']
        latency = row['latency_ms']
        energy = row['total_energy_kwh']
        
        print(f"{rank:<6} {model:<20} {rmse_val:<10.4f} {mae_val:<10.4f} {mape_val:<10.2f} {latency:<15.2f} {energy:<15.6f}")
    
    print("\n" + "="*100)
    print("\nDetailed Metrics:")
    print("="*100)
    
    # Print detailed metrics
    detail_cols = ['model', 'RMSE', 'MAE', 'MAPE', 'latency_ms', 'ram_usage_mb', 
                   'vram_usage_mb', 'cpu_utilization_percent', 'gpu_utilization_percent',
                   'total_energy_kwh']
    detail_cols = [col for col in detail_cols if col in results.columns]
    
    print(results[detail_cols].to_string(index=False))
    print("="*100)


def main():
    """Main execution function."""
    # Note: Cleanup is now handled by scripts/clean.py
    # Check for skip-llm flag (for future use)
    skip_llm = '--skip-llm' in sys.argv or '--no-llm' in sys.argv
    
    print("="*100)
    print("ENERGY & PERFORMANCE BENCHMARK OF AI MODELS FOR CLIMATE FORECASTING")
    print("="*100)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Configuration
    DATA_PATH = 'data/climate.csv'
    HORIZON = 30  # Forecast 30 days ahead
    TARGET_COL = 'temperature'
    TRAIN_RATIO = 0.8
    
    # Create output directories
    os.makedirs('results', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    try:
        # Load data
        data = load_data(DATA_PATH)
        
        # Split data
        train_data, test_data = split_data(data, train_ratio=TRAIN_RATIO)
        
        # Check if we have enough test data
        if len(test_data) < HORIZON:
            print(f"\nWarning: Test set has only {len(test_data)} days, but horizon is {HORIZON}.")
            print(f"Adjusting horizon to {len(test_data)} days.")
            HORIZON = len(test_data)
        
        # Run benchmarks
        print(f"\n{'='*100}")
        print("RUNNING BENCHMARKS")
        print(f"{'='*100}\n")
        
        results_dict = run_all_models(
            train_data=train_data,
            test_data=test_data,
            horizon=HORIZON,
            target_col=TARGET_COL
        )
        
        # Get all results (combined)
        all_results = results_dict['all']
        
        if not all_results:
            print("\n✗ No results obtained. Exiting.")
            return
        
        # Convert to DataFrame
        results_df = pd.DataFrame(all_results)
        
        # Save results
        results_df_save = save_results(all_results, 'results/results.csv')
        
        # Create plots
        print(f"\n{'='*100}")
        print("GENERATING PLOTS")
        print(f"{'='*100}\n")
        create_all_plots(results_df_save, output_dir='plots')
        
        # Create detailed plots (forecasts, errors, seasonality, etc.)
        print(f"\n{'='*100}")
        print("GENERATING DETAILED PLOTS")
        print(f"{'='*100}\n")
        
        # Prepare results dictionaries for detailed plots (separated by category)
        univariate_results_dict = {}
        multivariate_results_dict = {}
        
        for result in all_results:
            model_name = result['model']
            result_data = {
                'predictions': result['predictions'],
                'true_values': result['true_values']
            }
            if 'loss_history' in result:
                result_data['loss_history'] = result['loss_history']
            
            if result.get('model_category') == 'univariate':
                univariate_results_dict[model_name] = result_data
            elif result.get('model_category') == 'multivariate':
                multivariate_results_dict[model_name] = result_data
        
        # Get historical data (training data)
        historical_data = train_data[TARGET_COL].values
        
        # Create detailed plots (separated by category)
        create_detailed_plots(
            univariate_results_dict, 
            multivariate_results_dict,
            historical_data, 
            data, 
            output_dir='results/graphs'
        )
        
        # Print leaderboard
        print_leaderboard(results_df_save)
        
        print(f"\n✓ Benchmark completed successfully!")
        print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\nResults saved to: results/results.csv")
        print(f"Plots saved to: plots/")
        
    except Exception as e:
        print(f"\n✗ Error during benchmark execution: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

