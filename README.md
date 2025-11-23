# Energy & Performance Benchmark of AI Models for Climate Forecasting

A comprehensive comparative study of Classical, Deep Learning, and Large Language Models for climate time series forecasting.

## 📌 Project Goal

This project creates a full ML benchmark comparing different categories of models (classical, deep learning, LLMs) for climate forecasting across multiple dimensions:

- **Accuracy**: RMSE, MAE, MAPE
- **Speed**: Latency (milliseconds)
- **Memory**: VRAM / RAM usage
- **Utilization**: CPU/GPU utilization
- **Energy Efficiency**: Estimated energy consumption
- **Stability**: Model consistency
- **Final Leaderboard**: Comprehensive ranking

The benchmark distinguishes between **univariate models** (predicting only temperature) and **multivariate models** (using temperature, humidity, and pressure as inputs but predicting temperature), ensuring fair comparisons across model categories.

## 🏗️ Project Architecture

```
project/
├── data/
│   ├── climate.csv          # Climate dataset (3 years, ~1095 days)
│   └── prepare.py           # Data generation script
├── models/
│   ├── arima_model.py       # ARIMA implementation (univariate)
│   ├── prophet_model.py     # Prophet implementation (univariate)
│   ├── moving_average.py    # Moving Average baseline (univariate)
│   ├── lstm_model.py        # LSTM implementation (multivariate)
│   ├── nbeats_model.py      # N-BEATS implementation (multivariate)
│   ├── tft_model.py         # TFT implementation (multivariate)
│   └── llm_model.py         # LLM models (GPT-4o, Claude 3.5, Gemini 2.0)
├── evaluation/
│   ├── metrics.py           # RMSE, MAE, MAPE calculations
│   ├── profiler.py          # Latency, RAM/VRAM, CPU/GPU profiling
│   ├── energy.py            # Energy consumption estimation
│   └── plotter.py           # Visualization utilities
├── scripts/                 # Utility scripts
│   ├── clean.py            # Clean project script
│   ├── regen_data.py       # Regenerate data script
│   ├── run_benchmark.py    # Run benchmark script
│   ├── check_env.py        # Check environment script
│   └── setup_env.py        # Setup environment script
├── results/
│   ├── results.csv          # Benchmark results
│   └── graphs/              # Generated graphs
│       ├── single_variate/ # Univariate model plots
│       └── multivariate/   # Multivariate model plots
├── plots/                   # Output plots directory
├── main.py                  # Main orchestration script
├── benchmark.py             # Unified benchmark pipeline
├── config.py                # Configuration file
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## 🤖 Models Implemented

### Univariate Models (Temperature Only)

1. **Moving Average** - Simple baseline using rolling average
2. **ARIMA** - AutoRegressive Integrated Moving Average with automatic order selection
3. **Prophet** - Facebook's time series forecasting tool with seasonality

### Multivariate Models (3 Input Features → Temperature Prediction)

4. **LSTM** - Long Short-Term Memory network with multivariate input
5. **N-BEATS** - Neural Basis Expansion Analysis for Time Series
6. **TFT** - Temporal Fusion Transformer with attention mechanisms

### Large Language Models (Zero-shot Forecasting)

7. **GPT-4o** - OpenAI's GPT-4o model (requires API key)
8. **Claude 3.5** - Anthropic's Claude 3.5 Sonnet (requires API key)
9. **Gemini 2.0** - Google's Gemini 2.0 Flash (requires API key)

*Note: LLMs receive the last N days of data in tabular format and provide forecasts for the next period.*

## 📊 Metrics Measured

### Accuracy Metrics
- **RMSE** (Root Mean Squared Error): Lower is better
- **MAE** (Mean Absolute Error): Lower is better
- **MAPE** (Mean Absolute Percentage Error): Lower is better

### Performance Metrics
- **Latency** (milliseconds): Time to generate predictions
- **RAM Usage** (MB): Peak memory consumption
- **VRAM Usage** (MB): GPU memory consumption (if GPU available)
- **CPU Utilization** (%): Average CPU usage during execution
- **GPU Utilization** (%): Average GPU usage during execution

### Energy Metrics
- **Total Energy** (kWh): Estimated energy consumption
- **Power** (Watts): Estimated power draw

*Important: Univariate models predict 1 target, multivariate models use 3 input features. Energy and latency comparisons are separated by model category for fairness.*

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Or use the setup script:

```bash
python scripts/setup_env.py
```

### 2. Prepare Data

If `data/climate.csv` doesn't exist or you want to regenerate it:

```bash
# Option 1: Using utility script
python scripts/regen_data.py

# Option 2: Direct call
python data/prepare.py
```

### 3. Run Benchmark

```bash
# Option 1: Direct run
python main.py

# Option 2: Using convenience script
python scripts/run_benchmark.py

# Option 3: Clean and run
python scripts/run_benchmark.py --cleanup
```

### 4. Check Environment (Optional)

```bash
# Verify all dependencies are installed
python scripts/check_env.py
```

## 📈 Output Structure

### Plots (`/plots`)

- `accuracy_metrics.png` - Accuracy comparison (all models)
- `combined_leaderboard.png` - Comprehensive leaderboard (accuracy only)
- `latency_comparison_univariate.png` - Latency (univariate models only)
- `latency_multivariate.png` - Latency (multivariate models only)
- `energy_consumption_univariate.png` - Energy (univariate models only)
- `energy_consumption_multivariate.png` - Energy (multivariate models only)

### Graphs (`/results/graphs`)

#### Single Variate (`/single_variate/`)
- Individual forecast comparisons for Moving Average, ARIMA, Prophet
- Overlay comparison
- Error distribution and boxplots

#### Multivariate (`/multivariate/`)
- Individual forecast comparisons for LSTM, N-BEATS, TFT
- Overlay comparison
- Error distribution and boxplots
- Training loss curves
- Seasonality patterns

#### Common (`/`)
- Full model overlay (all models together)
- Correlation matrix
- Global seasonality plots

## 📋 Example Output

After running the benchmark, you'll see:

```
====================================================================================================
FINAL LEADERBOARD
====================================================================================================

Rank   Model                RMSE       MAE        MAPE       Latency (ms)   Energy (kWh)    
----------------------------------------------------------------------------------------------------
1      N-BEATS              35.4796    35.2467    112.45     3012.01        0.000023
2      TFT                  39.7299    39.5246    126.03     4441.65        0.000032
3      LSTM                 41.0679    40.8698    130.37     3753.97        0.000028
...
```

## 🔑 LLM API Keys

To use LLM models, set the following environment variables:

```bash
export OPENAI_API_KEY="your-openai-key"
export ANTHROPIC_API_KEY="your-anthropic-key"
export GOOGLE_API_KEY="your-google-key"
```

Or create a `.env` file (not included in repo for security).

## 🧹 Utility Scripts

The project includes several utility scripts in the `scripts/` folder:

### Clean Project

```bash
# Clean results, plots, and cache files
python scripts/clean.py

# Clean everything including data (use with caution)
python scripts/clean.py --all

# Force cleanup without confirmation
python scripts/clean.py --force
```

### Regenerate Data

```bash
# Regenerate climate dataset
python scripts/regen_data.py
```

### Run Benchmark

```bash
# Run full benchmark
python scripts/run_benchmark.py

# Clean and run
python scripts/run_benchmark.py --cleanup

# Skip LLM models (if supported)
python scripts/run_benchmark.py --skip-llm
```

### Check Environment

```bash
# Check if all dependencies are installed
python scripts/check_env.py
```

### Setup Environment (Optional)

```bash
# Create venv and install all dependencies
python scripts/setup_env.py
```

## 🔧 Configuration

### Benchmark Settings
Edit `config.py` to adjust:
- Model categories (univariate vs multivariate)
- Input features for multivariate models
- Target variable
- Default horizon and train ratio

### Model Selection
Edit `benchmark.py` in `run_all_models()` to select which models to run.

## 📊 Scientific Value

This benchmark provides a comprehensive evaluation framework for climate forecasting models, addressing a critical gap in the literature by simultaneously measuring accuracy, computational efficiency, and energy consumption. The separation of univariate and multivariate models ensures fair comparisons, while the inclusion of both classical and modern deep learning approaches offers insights into the trade-offs between model complexity and performance. The energy profiling component is particularly valuable for sustainable AI research, as it quantifies the environmental impact of different modeling approaches. By providing reproducible code, standardized metrics, and detailed visualizations, this work enables researchers to make informed decisions about model selection for climate forecasting applications. The benchmark can serve as a foundation for future research in energy-efficient time series forecasting and contribute to the development of more sustainable AI systems for climate science.

## 🚧 Future Extensions

- [ ] Add more multivariate models (Transformer, Informer, etc.)
- [ ] Support for multi-target forecasting (temperature, humidity, pressure)
- [ ] Cross-validation framework
- [ ] Hyperparameter optimization
- [ ] Real-world climate datasets integration
- [ ] Distributed training support
- [ ] Model compression techniques
- [ ] Edge device deployment benchmarks

## 👤 Author

**Gleb Babichev**

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Documentation

Comprehensive documentation is available in the `docs/` directory:

- [PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) - Project overview and key findings
- [MODEL_DESCRIPTIONS.md](docs/MODEL_DESCRIPTIONS.md) - Detailed model descriptions
- [DATASET.md](docs/DATASET.md) - Dataset documentation and future data sources
- [METHODOLOGY.md](docs/METHODOLOGY.md) - Complete methodology and measurement details
- [RESULTS.md](docs/RESULTS.md) - Benchmark results and analysis
- [FUTURE_WORK.md](docs/FUTURE_WORK.md) - Roadmap and planned improvements
- [DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) - Deployment instructions
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - Project architecture and design
- [REFERENCES.md](docs/REFERENCES.md) - Research papers and resources

## 📚 Citation

If you use this work, please cite it using the information in [CITATION.cff](CITATION.cff).

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

**Last Updated**: November 2024
