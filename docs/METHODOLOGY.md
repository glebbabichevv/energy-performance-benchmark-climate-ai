# Methodology

This document describes the complete methodology for the benchmark, including how we measure accuracy, performance, and energy consumption.

## Accuracy Metrics

### RMSE (Root Mean Squared Error)

**Formula**:
```
RMSE = √(1/n × Σ(y_true - y_pred)²)
```

**Description**:  
RMSE measures the standard deviation of prediction errors. It penalizes large errors more than small ones due to the squaring operation.

**Units**: Same as target variable (°C for temperature)

**Interpretation**: Lower is better. RMSE of 5°C means predictions are typically within ±5°C of actual values.

### MAE (Mean Absolute Error)

**Formula**:
```
MAE = (1/n) × Σ|y_true - y_pred|
```

**Description**:  
MAE measures the average magnitude of errors without considering direction. It's more robust to outliers than RMSE.

**Units**: Same as target variable (°C)

**Interpretation**: Lower is better. Easier to interpret than RMSE.

### MAPE (Mean Absolute Percentage Error)

**Formula**:
```
MAPE = (100/n) × Σ|(y_true - y_pred) / y_true|
```

**Description**:  
MAPE expresses errors as percentages, making it scale-independent and useful for comparing across different datasets.

**Units**: Percentage (%)

**Interpretation**: Lower is better. MAPE of 10% means average error is 10% of actual value.

**Note**: MAPE can be problematic when actual values are close to zero.

## Latency Measurement

### Method

**Tool**: `time.perf_counter()` (Python high-resolution timer)

**Process**:
1. Record start time before model execution
2. Execute model (training + prediction)
3. Record end time after completion
4. Calculate: `latency = (end_time - start_time) × 1000` (convert to milliseconds)

### Why Separate Univariate and Multivariate?

**Univariate models**:
- Process only 1 feature (temperature)
- Minimal computation
- Typical latency: 10-200 ms

**Multivariate models**:
- Process 3 features (temperature, humidity, pressure)
- More complex computations
- Neural network training required
- Typical latency: 2000-5000 ms

**Fair Comparison**: Comparing univariate (10ms) vs multivariate (3000ms) is unfair because they solve different problems. Multivariate models use more information and perform more computation.

### Measurement Details

- **Includes**: Model initialization, training, and prediction
- **Excludes**: Data loading and preprocessing (measured separately)
- **Environment**: Single-threaded execution for consistency
- **Warm-up**: No warm-up runs (cold start measurement)

## Energy Consumption Estimation

### CPU Energy

**Formula**:
```
CPU_power = base_power + (max_power - base_power) × (utilization / 100)
CPU_energy = CPU_power × runtime_seconds
```

**Parameters**:
- `base_power`: 10W (idle CPU)
- `max_power`: 80W (full load CPU)
- `utilization`: Measured CPU usage percentage

**Measurement**: CPU utilization sampled every 0.1 seconds during execution

### GPU Energy

**Method 1** (if available):
- Direct measurement via `nvidia-smi`
- Command: `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits`
- Real-time power consumption in Watts

**Method 2** (fallback):
- Estimation based on utilization
- Formula: `GPU_power = 50W + (utilization / 100) × 200W`
- Typical range: 50W (idle) to 250W (full load)

### Total Energy

**Formula**:
```
Total_power = CPU_power + GPU_power
Total_energy = Total_power × runtime_seconds
Total_energy_kWh = Total_energy / 3,600,000
```

**Units**: 
- Power: Watts (W)
- Energy: Joules (J) or kilowatt-hours (kWh)

### Why Separate Univariate and Multivariate?

**Univariate models**:
- Predict 1 target variable
- Minimal computation
- Typical energy: 0.000001 kWh

**Multivariate models**:
- Use 3 input features (but predict 1 target)
- More computation (neural networks)
- Typical energy: 0.000025 kWh

**Fair Comparison**: Energy consumption should be compared within model categories because:
1. Different computational complexity
2. Different number of input features processed
3. Different model architectures

**Note**: Even though multivariate models predict only temperature, they process 3× more input data, which is why energy comparison is separated.

## Memory Measurement

### RAM Usage

**Tool**: `psutil` library

**Method**:
1. Monitor process memory during execution
2. Sample every 0.1 seconds
3. Record peak memory usage
4. Report in megabytes (MB)

**Measurement**: Resident Set Size (RSS) - actual physical memory used

### VRAM Usage

**Tool**: `nvidia-smi` (if GPU available)

**Method**:
1. Query GPU memory before execution
2. Monitor during execution
3. Record peak memory usage
4. Report in megabytes (MB)

**Measurement**: GPU memory allocated by PyTorch/CUDA

## CPU/GPU Utilization

### CPU Utilization

**Tool**: `psutil.cpu_percent()`

**Method**:
- Sample CPU usage every 0.1 seconds
- Calculate average across all cores
- Report as percentage (0-100%)

### GPU Utilization

**Tool**: `nvidia-smi`

**Method**:
- Query GPU utilization percentage
- Sample every 0.1 seconds
- Report as percentage (0-100%)

## Benchmark Pipeline

### Complete Workflow

```
1. Data Loading
   ├── Load CSV file
   ├── Parse dates
   ├── Validate data
   └── Sort by date

2. Data Splitting
   ├── 80% → Training set
   └── 20% → Test set

3. For Each Model:
   ├── Start resource monitoring
   ├── Start timer
   ├── Train model (if needed)
   ├── Generate predictions
   ├── Stop timer
   ├── Stop resource monitoring
   └── Calculate metrics

4. Evaluation
   ├── Calculate RMSE, MAE, MAPE
   ├── Record latency
   ├── Record memory usage
   ├── Calculate energy consumption
   └── Store all metrics

5. Visualization
   ├── Generate accuracy plots
   ├── Generate performance plots
   ├── Generate forecast comparisons
   └── Create leaderboard

6. Results Export
   ├── Save CSV with all metrics
   └── Save all plots
```

### Model Execution Flow

```
Input Data (full dataset)
    ↓
Model-Specific Preprocessing
    ├── Univariate: Extract temperature only
    └── Multivariate: Extract temperature, humidity, pressure
    ↓
Normalization (if needed)
    ├── Classical: No normalization
    └── Deep Learning: StandardScaler
    ↓
Training (if needed)
    ├── Classical: Fit model
    └── Deep Learning: Train for N epochs
    ↓
Prediction
    ├── Generate forecast for horizon (30 days)
    └── Denormalize (if needed)
    ↓
Evaluation
    ├── Compare with test set
    └── Calculate metrics
```

## Fair Comparison Methodology

### Why Separate Categories?

1. **Different Input Complexity**:
   - Univariate: 1 feature → 1 target
   - Multivariate: 3 features → 1 target

2. **Different Computational Requirements**:
   - Univariate: Simple statistical operations
   - Multivariate: Complex neural network training

3. **Different Use Cases**:
   - Univariate: Fast, lightweight predictions
   - Multivariate: Higher accuracy, more resources

### Comparison Rules

**Accuracy Metrics** (RMSE, MAE, MAPE):
- ✅ Compare ALL models together
- Reason: All predict the same target (temperature)
- Fair: Same output, different methods

**Latency**:
- ❌ Don't compare univariate vs multivariate directly
- ✅ Compare within categories only
- Reason: Different computational complexity

**Energy**:
- ❌ Don't compare univariate vs multivariate directly
- ✅ Compare within categories only
- Reason: Different input processing requirements

**Memory**:
- ✅ Can compare all models
- Reason: Memory usage is independent of input complexity

## Statistical Significance

### Current Approach

- Single run per model
- Fixed random seed for reproducibility
- Same train/test split for all models

### Future Improvements

- Multiple runs with different seeds
- Confidence intervals for metrics
- Statistical significance tests
- Cross-validation framework

## Reproducibility

### Fixed Parameters

- Random seed: 42 (for data generation)
- Train/test split: 80/20 (temporal)
- Forecast horizon: 30 days
- Sequence length: 30 days (for DL models)

### Variable Parameters

- Hardware (CPU/GPU performance)
- System load (background processes)
- Python version
- Library versions

### Reproducibility Measures

- Version pinning in `requirements.txt`
- Fixed random seeds
- Deterministic algorithms where possible
- Documented hardware specifications

---

*For implementation details, see `evaluation/` directory.*

