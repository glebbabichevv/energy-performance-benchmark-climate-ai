# Project Architecture

This document describes the architecture and structure of the benchmark project.

## Directory Structure

```
project/
├── data/                    # Data management
│   ├── climate.csv         # Climate dataset
│   └── prepare.py          # Data generation script
│
├── models/                  # Model implementations
│   ├── arima_model.py     # ARIMA (univariate)
│   ├── prophet_model.py   # Prophet (univariate)
│   ├── moving_average.py  # Moving Average (univariate)
│   ├── lstm_model.py      # LSTM (multivariate)
│   ├── nbeats_model.py    # N-BEATS (multivariate)
│   ├── tft_model.py       # TFT (multivariate)
│   └── llm_model.py       # LLM models (zero-shot)
│
├── evaluation/              # Evaluation and metrics
│   ├── metrics.py         # Accuracy metrics (RMSE, MAE, MAPE)
│   ├── profiler.py        # Performance profiling (latency, memory)
│   ├── energy.py          # Energy consumption estimation
│   └── plotter.py         # Visualization and plotting
│
├── scripts/                 # Utility scripts
│   ├── clean.py           # Clean project
│   ├── regen_data.py      # Regenerate data
│   ├── run_benchmark.py    # Run benchmark
│   ├── check_env.py       # Check environment
│   └── setup_env.py       # Setup environment
│
├── results/                 # Benchmark results
│   ├── results.csv        # Metrics in CSV format
│   └── graphs/            # Detailed visualizations
│       ├── single_variate/ # Univariate model plots
│       └── multivariate/  # Multivariate model plots
│
├── plots/                   # Main comparison plots
│   ├── accuracy_metrics.png
│   ├── combined_leaderboard.png
│   ├── latency_*.png
│   └── energy_*.png
│
├── docs/                    # Documentation
│   ├── PROJECT_OVERVIEW.md
│   ├── MODEL_DESCRIPTIONS.md
│   ├── DATASET.md
│   ├── METHODOLOGY.md
│   ├── RESULTS.md
│   ├── FUTURE_WORK.md
│   ├── DEPLOYMENT_GUIDE.md
│   ├── ARCHITECTURE.md
│   └── REFERENCES.md
│
├── main.py                  # Main orchestration script
├── benchmark.py             # Benchmark pipeline
├── config.py                # Configuration
├── requirements.txt         # Dependencies
└── README.md               # Project README
```

## Component Descriptions

### `data/` - Data Management

**Purpose**: Handle dataset generation and loading

**Components**:
- `climate.csv`: The climate dataset (temperature, humidity, pressure)
- `prepare.py`: Script to generate synthetic climate data

**Responsibilities**:
- Data generation with realistic patterns
- Data validation
- Format consistency

### `models/` - Model Implementations

**Purpose**: Implement all forecasting models

**Components**:
- Univariate models: Moving Average, ARIMA, Prophet
- Multivariate models: LSTM, N-BEATS, TFT
- LLM models: GPT-4o, Claude 3.5, Gemini 2.0

**Interface**:
All models implement:
```python
def predict(data, horizon=30, target_col='temperature', ...):
    """
    Returns: predictions (np.array) or (predictions, loss_history)
    """
```

**Responsibilities**:
- Model training (if needed)
- Prediction generation
- Loss tracking (for DL models)

### `evaluation/` - Evaluation Framework

**Purpose**: Measure and compare model performance

**Components**:

1. **`metrics.py`**: Accuracy metrics
   - RMSE, MAE, MAPE calculations
   - Error analysis

2. **`profiler.py`**: Performance profiling
   - Latency measurement
   - RAM/VRAM monitoring
   - CPU/GPU utilization tracking

3. **`energy.py`**: Energy estimation
   - CPU power estimation
   - GPU power measurement
   - Total energy calculation

4. **`plotter.py`**: Visualization
   - Accuracy plots
   - Performance plots
   - Forecast comparisons
   - Error distributions

**Responsibilities**:
- Comprehensive evaluation
- Fair comparisons
- Detailed visualizations

### `scripts/` - Utility Scripts

**Purpose**: Automation and convenience tools

**Components**:
- `clean.py`: Project cleanup
- `regen_data.py`: Data regeneration
- `run_benchmark.py`: Benchmark execution
- `check_env.py`: Environment verification
- `setup_env.py`: Environment setup

**Responsibilities**:
- Simplify common tasks
- Ensure reproducibility
- Validate environment

### `results/` - Results Storage

**Purpose**: Store benchmark outputs

**Structure**:
- `results.csv`: All metrics in tabular format
- `graphs/single_variate/`: Univariate model visualizations
- `graphs/multivariate/`: Multivariate model visualizations

### `plots/` - Main Comparisons

**Purpose**: High-level comparison plots

**Contents**:
- Accuracy metrics (all models)
- Combined leaderboard
- Latency comparisons (by category)
- Energy comparisons (by category)

## Data Flow

```mermaid
graph TD
    A[Data Generation] --> B[Data Loading]
    B --> C[Train/Test Split]
    C --> D[Model Selection]
    D --> E{Model Type?}
    E -->|Univariate| F[Univariate Preprocessing]
    E -->|Multivariate| G[Multivariate Preprocessing]
    F --> H[Model Training]
    G --> H
    H --> I[Prediction]
    I --> J[Evaluation]
    J --> K[Metrics Calculation]
    K --> L[Profiling]
    L --> M[Energy Estimation]
    M --> N[Visualization]
    N --> O[Results Export]
```

## Execution Pipeline

### Main Pipeline (`main.py`)

```
1. Load Configuration
   ↓
2. Load Data
   ↓
3. Split Data (80/20)
   ↓
4. Run Benchmark (benchmark.py)
   ↓
5. Collect Results
   ↓
6. Generate Plots
   ↓
7. Display Leaderboard
   ↓
8. Save Results
```

### Benchmark Loop (`benchmark.py`)

```
For each model:
  1. Start Resource Monitoring
  2. Start Timer
  3. Execute Model
     - Preprocess Data
     - Train (if needed)
     - Generate Predictions
  4. Stop Timer
  5. Stop Resource Monitoring
  6. Calculate Metrics
  7. Estimate Energy
  8. Store Results
```

## Model Interface

### Standard Interface

All models follow this interface:

```python
def predict(
    data: pd.DataFrame,
    horizon: int = 30,
    target_col: str = 'temperature',
    **kwargs
) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Generate predictions.
    
    Returns:
        predictions: np.array of forecast values
        loss_history: dict (optional, for DL models)
    """
```

### Univariate Models

- Input: DataFrame with `date` and `target_col`
- Output: 1D array of predictions
- Preprocessing: Extract target column only

### Multivariate Models

- Input: DataFrame with `date`, `temperature`, `humidity`, `pressure`
- Output: 1D array of temperature predictions
- Preprocessing: Extract all features, normalize, create sequences

## Evaluation Pipeline

### Metrics Calculation

```
True Values + Predictions
    ↓
Calculate RMSE
    ↓
Calculate MAE
    ↓
Calculate MAPE
    ↓
Return Metrics Dict
```

### Profiling Pipeline

```
Start Monitoring Thread
    ↓
Execute Model
    ↓
Sample Resources (every 0.1s)
    - RAM usage
    - CPU utilization
    - GPU utilization (if available)
    ↓
Stop Monitoring
    ↓
Calculate Statistics
    - Max RAM
    - Average CPU/GPU
    ↓
Return Profile Dict
```

### Energy Estimation

```
Runtime + CPU Utilization
    ↓
Estimate CPU Power
    ↓
Get GPU Power (if available)
    ↓
Calculate Total Power
    ↓
Calculate Energy (Power × Time)
    ↓
Convert to kWh
    ↓
Return Energy Dict
```

## Visualization Pipeline

### Plot Generation

```
Results DataFrame
    ↓
Filter by Category
    ├── Univariate → single_variate/
    └── Multivariate → multivariate/
    ↓
Generate Plots
    - Forecast comparisons
    - Error distributions
    - Performance metrics
    ↓
Save to Appropriate Directory
```

## Configuration System

### `config.py`

Centralized configuration:
- Model categories
- Input features
- Target variable
- Default parameters

### Benefits

- Single source of truth
- Easy to modify
- Consistent across modules
- Type safety

## Error Handling

### Model Execution

- Try-catch blocks around model execution
- Graceful degradation (fallback predictions)
- Error logging
- Continue with other models if one fails

### Data Validation

- Check data availability
- Validate data format
- Ensure minimum data size
- Handle missing values

## Extensibility

### Adding New Models

1. Create model file in `models/`
2. Implement `predict()` function
3. Add to `config.py` (univariate or multivariate)
4. Update `benchmark.py` to include model
5. Test and validate

### Adding New Metrics

1. Add function to `evaluation/metrics.py`
2. Update `evaluate_predictions()` if needed
3. Add to results dictionary in `benchmark.py`
4. Update visualization if needed

### Adding New Visualizations

1. Add function to `evaluation/plotter.py`
2. Call from `create_detailed_plots()`
3. Save to appropriate directory
4. Update documentation

## Performance Considerations

### Optimization Strategies

1. **Lazy Loading**: Models imported only when needed
2. **Resource Monitoring**: Background thread to minimize overhead
3. **Batch Processing**: Group similar operations
4. **Caching**: Cache preprocessed data when possible

### Scalability

- Modular design allows parallel execution
- Can be extended to distributed computing
- Supports cloud deployment

## Security Considerations

### API Keys

- Never committed to repository
- Use environment variables
- Documented in `.gitignore`
- Validation in code

### Data Privacy

- Synthetic data: No privacy concerns
- Real data: Will comply with data provider agreements
- No personal information processed

---

*For implementation details, see source code in respective directories.*

