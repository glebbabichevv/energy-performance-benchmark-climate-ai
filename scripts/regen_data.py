"""
Script to regenerate climate dataset.

This script calls generate_climate_data() from data/prepare.py to recreate
the climate dataset (data/climate.csv) with ~3 years of synthetic data
for Almaty, Kazakhstan.

Usage:
    python scripts/regen_data.py

The script will:
- Generate 1095 days (~3 years) of climate data
- Include temperature, humidity, and pressure
- Save to data/climate.csv
- Ask for confirmation if file already exists

TODO:
    - Add command-line arguments for start_date, days, output_path
    - Add option to generate different cities/climates
    - Add validation of generated data
    - Support multiple output formats (JSON, Parquet)
    - Add data quality checks
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.prepare import generate_climate_data


def main():
    """Main function."""
    print("="*60)
    print("REGENERATING CLIMATE DATASET")
    print("="*60)
    
    data_path = 'data/climate.csv'
    
    # Check if file exists and ask for confirmation
    if os.path.exists(data_path):
        response = input(f"\nFile {data_path} already exists. Overwrite? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("Data regeneration cancelled.")
            return
    
    print(f"\nGenerating climate data...")
    print(f"Output: {data_path}\n")
    
    try:
        generate_climate_data(
            start_date='2021-01-01',
            days=1095,  # ~3 years
            output_path=data_path
        )
        print("\n✓ Dataset regenerated successfully!")
    except Exception as e:
        print(f"\n✗ Error generating dataset: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

