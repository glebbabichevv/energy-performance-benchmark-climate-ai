# Deployment Guide

This guide provides step-by-step instructions for deploying and running the benchmark project.

## Local Deployment

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (8GB+ recommended for deep learning models)
- Optional: NVIDIA GPU with CUDA support

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd "Energy & Performance Benchmark of AI Models for Climate Forecasting"
```

### Step 2: Set Up Virtual Environment

**Option A: Using setup script (recommended)**

```bash
python scripts/setup_env.py
```

This will:
- Create `venv/` directory
- Install all dependencies
- Configure Prophet's cmdstan

**Option B: Manual setup**

```bash
# Create virtual environment
python -m venv venv

# Activate (Unix/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python scripts/check_env.py
```

This will verify all required packages are installed correctly.

### Step 4: Generate Data

```bash
python scripts/regen_data.py
```

This creates `data/climate.csv` with ~3 years of synthetic climate data.

### Step 5: Run Benchmark

```bash
# Option 1: Using convenience script
python scripts/run_benchmark.py

# Option 2: Direct execution
python main.py
```

The benchmark will:
- Load data
- Train all models
- Calculate metrics
- Generate plots
- Save results

### Step 6: View Results

- **CSV Results**: `results/results.csv`
- **Plots**: `plots/` directory
- **Detailed Graphs**: `results/graphs/` directory

## Configuration

### Environment Variables

For LLM models, set API keys:

```bash
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
export GOOGLE_API_KEY="your-key"
```

Or create `.env` file:

```bash
OPENAI_API_KEY=your-key
ANTHROPIC_API_KEY=your-key
GOOGLE_API_KEY=your-key
```

### Benchmark Settings

Edit `config.py` to adjust:
- Model categories
- Input features
- Target variable
- Default horizon

Edit `main.py` to adjust:
- Forecast horizon
- Train/test split ratio
- Model selection

## CI/CD Integration

### GitHub Actions Example

Create `.github/workflows/benchmark.yml`:

```yaml
name: Benchmark

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  benchmark:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    
    - name: Generate data
      run: |
        python scripts/regen_data.py
    
    - name: Run benchmark
      run: |
        python scripts/run_benchmark.py --skip-llm
    
    - name: Upload results
      uses: actions/upload-artifact@v2
      with:
        name: benchmark-results
        path: |
          results/
          plots/
```

### Docker Deployment (Future)

```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "main.py"]
```

## Production Deployment

### Requirements

- Stable Python environment
- Sufficient computational resources
- Data storage for results
- Optional: Web server for dashboard

### Deployment Steps

1. **Prepare Environment**
   ```bash
   python scripts/setup_env.py
   python scripts/check_env.py
   ```

2. **Generate/Prepare Data**
   ```bash
   python scripts/regen_data.py
   # Or load real data to data/climate.csv
   ```

3. **Run Benchmark**
   ```bash
   python scripts/run_benchmark.py
   ```

4. **Monitor Execution**
   - Check logs for errors
   - Monitor resource usage
   - Verify results generation

5. **Archive Results**
   - Save `results/results.csv`
   - Archive plots and graphs
   - Document configuration used

## Web Interface (Future)

### Planned Features

- Interactive model selection
- Real-time benchmark execution
- Custom dataset upload
- Results visualization
- Export capabilities

### Deployment Path

1. **Backend API** (Flask/FastAPI)
   - RESTful API for benchmark execution
   - Result storage and retrieval
   - Model management

2. **Frontend** (React/Vue)
   - Interactive dashboard
   - Visualization components
   - User interface

3. **Database** (PostgreSQL/MongoDB)
   - Store benchmark results
   - User management
   - Historical data

4. **Deployment** (Docker/Kubernetes)
   - Containerized services
   - Scalable architecture
   - Cloud deployment

### Access URL (Future)

```
https://climate-benchmark.example.com
```

*Note: Web interface is planned for future development*

## Troubleshooting

### Common Issues

**Issue**: Prophet installation fails
- **Solution**: Install cmdstan separately: `pip install cmdstanpy`

**Issue**: CUDA/GPU not detected
- **Solution**: Install PyTorch with CUDA: `pip install torch --index-url https://download.pytorch.org/whl/cu118`

**Issue**: Out of memory errors
- **Solution**: Reduce batch size in model configurations, use smaller datasets

**Issue**: API key errors for LLMs
- **Solution**: Verify environment variables are set correctly, check API key validity

### Getting Help

- Check existing GitHub issues
- Review documentation in `docs/`
- Open a new issue with:
  - Error messages
  - System information
  - Steps to reproduce

## Performance Optimization

### For Faster Execution

1. **Skip LLM Models**: Use `--skip-llm` flag
2. **Reduce Epochs**: Edit model files to use fewer training epochs
3. **Smaller Dataset**: Use subset of data for testing
4. **GPU Acceleration**: Ensure CUDA is properly configured

### For Lower Energy

1. **Use Univariate Models**: Much lower energy consumption
2. **Reduce Training**: Fewer epochs = less energy
3. **CPU Optimization**: Use optimized BLAS libraries
4. **Batch Processing**: Process multiple models in single session

## Maintenance

### Regular Tasks

- Update dependencies: `pip install -r requirements.txt --upgrade`
- Regenerate data: `python scripts/regen_data.py`
- Clean old results: `python scripts/clean.py`
- Check environment: `python scripts/check_env.py`

### Backup

Important files to backup:
- `results/results.csv` - Benchmark results
- `data/climate.csv` - Dataset
- Configuration files
- Generated plots (optional)

---

*For more information, see [ARCHITECTURE.md](ARCHITECTURE.md) and [README.md](../README.md)*

