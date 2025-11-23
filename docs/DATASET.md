# Dataset Documentation

## Overview

The benchmark uses climate time series data for **Almaty, Kazakhstan** over approximately **3 years (1095 days)**.

## Current Dataset (Synthetic)

### Data Source

Currently, the dataset is **synthetic** and generated using statistical models based on Almaty's climate characteristics. The data generation script (`data/prepare.py`) creates realistic climate patterns.

### Data Structure

The dataset contains daily measurements with the following columns:

| Column | Description | Unit | Range |
|--------|-------------|------|-------|
| `date` | Date of measurement | YYYY-MM-DD | 2021-01-01 to 2023-12-31 |
| `temperature` | Daily average temperature | °C | ~-10°C to 30°C |
| `humidity` | Daily average humidity | % | 20% to 90% |
| `pressure` | Daily average atmospheric pressure | hPa | 850 to 900 |

### Climate Characteristics (Almaty)

- **Average Temperature**: ~10°C
- **Seasonal Variation**: -10°C (winter) to 30°C (summer)
- **Average Humidity**: 50-70%
- **Pressure**: ~875 hPa (mountain city at ~700m elevation)

### Data Generation

The synthetic data generation includes:

1. **Temperature**:
   - Seasonal pattern (sine wave with annual period)
   - Random noise (normal distribution)
   - Slight warming trend

2. **Humidity**:
   - Inverse relationship with temperature
   - Seasonal variation
   - Random noise

3. **Pressure**:
   - Slight inverse relationship with temperature
   - Seasonal patterns
   - Random variation

### Data Format

- **File**: `data/climate.csv`
- **Format**: CSV with header row
- **Encoding**: UTF-8
- **Date Format**: YYYY-MM-DD

### Example Data

```csv
date,temperature,humidity,pressure
2021-01-01,-8.5,68.2,882.3
2021-01-02,-7.2,70.1,880.5
2021-01-03,-9.1,72.3,883.1
...
```

## Future: Real Dataset Integration

### Planned Data Sources

1. **ИВЦ (Information and Computing Center)**
   - Official climate data for Kazakhstan
   - Historical records
   - Multiple weather stations

2. **ALSECO (Almaty State Environmental Committee)**
   - Local climate monitoring
   - Real-time and historical data
   - Multiple measurement points

### Real Data Structure (Planned)

The real dataset will include:

- **Source**: Official weather stations
- **Temporal Coverage**: 5-10 years of historical data
- **Spatial Coverage**: Multiple locations in Almaty region
- **Quality**: Validated and quality-controlled
- **Updates**: Regular updates for ongoing benchmarks

### Data Acquisition Process (Planned)

1. Request access to ИВЦ/ALSECO databases
2. Extract historical climate records
3. Quality control and validation
4. Format conversion to match current structure
5. Integration with benchmark pipeline

## Preprocessing

### Current Preprocessing

1. **Date Parsing**: Convert date strings to datetime objects
2. **Sorting**: Sort by date (ascending)
3. **Type Conversion**: Ensure numeric columns are float
4. **Missing Values**: Remove rows with NaN values
5. **Normalization**: Applied per-model (StandardScaler for DL models)

### Train/Test Split

- **Split Ratio**: 80/20 (train/test)
- **Split Method**: Temporal (not random)
  - First 80% of data → Training
  - Last 20% of data → Testing
- **Rationale**: Maintains temporal order, prevents data leakage

### Data Validation

Before training, the pipeline checks:

- Minimum data points (≥100 days recommended)
- Date continuity (no large gaps)
- Value ranges (temperature, humidity, pressure within expected bounds)
- No missing values in target column

## Data Statistics

### Typical Statistics (Synthetic Data)

```
Temperature:
  Mean: ~10°C
  Std: ~10°C
  Min: ~-15°C
  Max: ~35°C

Humidity:
  Mean: ~60%
  Std: ~10%
  Min: ~20%
  Max: ~90%

Pressure:
  Mean: ~875 hPa
  Std: ~5 hPa
  Min: ~850 hPa
  Max: ~900 hPa
```

## Data Generation Script

To regenerate the dataset:

```bash
python scripts/regen_data.py
```

Or directly:

```bash
python data/prepare.py
```

### Parameters

- `start_date`: Start date (default: '2021-01-01')
- `days`: Number of days (default: 1095)
- `output_path`: Output file path (default: 'data/climate.csv')

## Data Quality

### Synthetic Data Quality

- **Reproducibility**: Fixed random seed (42)
- **Realism**: Based on actual climate characteristics
- **Consistency**: No missing values or outliers
- **Coverage**: Full 3-year period without gaps

### Real Data Quality (Future)

- **Validation**: Cross-check with multiple sources
- **Outlier Detection**: Statistical methods
- **Gap Filling**: Interpolation for missing days
- **Quality Flags**: Metadata about data quality

## Usage in Benchmark

### Univariate Models

Use only `temperature` column:
- Input: Historical temperature values
- Output: Future temperature predictions

### Multivariate Models

Use all three features:
- Input: Historical temperature, humidity, pressure
- Output: Future temperature predictions

### LLM Models

Format as text:
- Input: Last N days as structured text
- Output: JSON array of temperature predictions

## Data Privacy and Ethics

- **Synthetic Data**: No privacy concerns
- **Real Data**: Will comply with data provider agreements
- **Public Release**: Only aggregated statistics and anonymized data

---

*For data generation code, see `data/prepare.py`*

