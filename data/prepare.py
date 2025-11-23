"""
Data preparation script for climate forecasting benchmark.
Generates synthetic climate data for Almaty, Kazakhstan (3 years).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_climate_data(start_date='2021-01-01', days=1095, output_path='data/climate.csv'):
    """
    Generate synthetic climate data for Almaty.
    
    Parameters:
    -----------
    start_date : str
        Start date in YYYY-MM-DD format
    days : int
        Number of days to generate (default: 1095 = ~3 years)
    output_path : str
        Path to save the CSV file
    """
    # Almaty climate characteristics:
    # - Average temperature: ~10°C (ranges from -10°C in winter to 30°C in summer)
    # - Humidity: 50-70% average
    # - Pressure: ~850-900 hPa (mountain city)
    
    dates = pd.date_range(start=start_date, periods=days, freq='D')
    
    # Generate temperature with seasonal pattern
    day_of_year = dates.dayofyear
    base_temp = 10  # Average temperature in Celsius
    seasonal_amplitude = 20  # Temperature variation
    seasonal_temp = base_temp + seasonal_amplitude * np.sin(2 * np.pi * day_of_year / 365.25 - np.pi/2)
    
    # Add some randomness and trend
    noise = np.random.normal(0, 5, days)
    trend = np.linspace(0, 0.5, days)  # Slight warming trend
    temperature = seasonal_temp + noise + trend
    
    # Generate humidity (inverse relationship with temperature, with noise)
    humidity_base = 60
    humidity_variation = -0.5 * (temperature - base_temp)  # Higher temp = lower humidity
    humidity = np.clip(humidity_base + humidity_variation + np.random.normal(0, 8, days), 20, 90)
    
    # Generate pressure (slight inverse relationship with temperature, seasonal)
    pressure_base = 875  # hPa (Almaty is at ~700m elevation)
    pressure_variation = -0.3 * (temperature - base_temp)
    pressure = np.clip(pressure_base + pressure_variation + np.random.normal(0, 5, days), 850, 900)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'temperature': np.round(temperature, 2),
        'humidity': np.round(humidity, 2),
        'pressure': np.round(pressure, 2)
    })
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} days of climate data")
    print(f"Saved to {output_path}")
    print(f"\nData summary:")
    print(df.describe())
    
    return df

if __name__ == '__main__':
    np.random.seed(42)  # For reproducibility
    generate_climate_data()

