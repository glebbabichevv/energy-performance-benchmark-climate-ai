# Contributing to Energy & Performance Benchmark of AI Models for Climate Forecasting

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## 🤝 How to Contribute

### Reporting Issues

- Use GitHub Issues to report bugs or suggest features
- Provide clear descriptions, steps to reproduce, and expected vs actual behavior
- Include relevant system information (OS, Python version, etc.)

### Proposing Changes

1. **Fork the repository**
2. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes** following the code style guidelines
4. **Test your changes** to ensure they work correctly
5. **Commit your changes** with clear, descriptive messages
6. **Push to your fork** and create a Pull Request

## 🔀 Git Flow

### Branch Naming

- `feature/description` - New features
- `fix/description` - Bug fixes
- `docs/description` - Documentation updates
- `refactor/description` - Code refactoring
- `test/description` - Test additions

### Pull Request Process

1. Ensure your code follows the style guidelines
2. Add tests if applicable
3. Update documentation if needed
4. Ensure all tests pass
5. Request review from maintainers
6. Address review comments
7. Once approved, maintainers will merge

## 📝 Code Style

### Python Style Guide

- Follow **PEP 8** style guide
- Use **4 spaces** for indentation (no tabs)
- Maximum line length: **100 characters**
- Use descriptive variable and function names
- Add docstrings to all functions and classes

### Example

```python
def calculate_metrics(y_true, y_pred):
    """
    Calculate accuracy metrics for predictions.
    
    Parameters:
    -----------
    y_true : np.array
        True values
    y_pred : np.array
        Predicted values
    
    Returns:
    --------
    dict
        Dictionary with RMSE, MAE, MAPE
    """
    # Implementation
    pass
```

### Import Organization

```python
# Standard library
import os
import sys

# Third-party
import numpy as np
import pandas as pd

# Local
from evaluation.metrics import evaluate_predictions
```

## 🧪 Testing Requirements

### Minimum Testing

- Test new model implementations with sample data
- Verify metrics calculations with known inputs/outputs
- Ensure plots are generated without errors
- Test edge cases (empty data, single data point, etc.)

### Running Tests

```bash
# Run basic validation
python scripts/check_env.py

# Test data generation
python scripts/regen_data.py

# Test benchmark pipeline
python scripts/run_benchmark.py --skip-llm
```

### Test Structure

```python
# Example test structure (if adding pytest)
def test_metric_calculation():
    """Test that metrics are calculated correctly."""
    y_true = np.array([1, 2, 3])
    y_pred = np.array([1.1, 2.1, 2.9])
    
    metrics = evaluate_predictions(y_true, y_pred)
    
    assert 'RMSE' in metrics
    assert metrics['RMSE'] > 0
    # Add more assertions
```

## 🔐 API Keys and Large Models

### API Keys

- **Never commit API keys** to the repository
- Use environment variables or `.env` files (gitignored)
- Document required API keys in README
- Provide placeholder examples in documentation

### Large Model Files

- **Do not commit** large model checkpoints or weights
- Use `.gitignore` to exclude model files
- Document where to download pre-trained models
- Provide download scripts if needed

### Model Size Guidelines

- Models > 100MB should be stored externally
- Use Git LFS for necessary large files
- Document model download procedures

## 📚 Documentation

### Code Documentation

- Add docstrings to all public functions and classes
- Include parameter descriptions and return types
- Add usage examples in docstrings when helpful

### README Updates

- Update README when adding new models
- Document new features and configuration options
- Keep installation instructions current

## 🎯 Contribution Areas

### High Priority

- Additional time series models
- Improved error handling
- Better visualization options
- Performance optimizations

### Medium Priority

- Unit tests
- Documentation improvements
- Code refactoring
- Additional datasets

### Low Priority

- UI improvements
- Additional export formats
- Extended model configurations

## 📋 Checklist for Pull Requests

- [ ] Code follows style guidelines
- [ ] Tests pass (if applicable)
- [ ] Documentation updated
- [ ] No API keys or sensitive data committed
- [ ] Large files excluded (if applicable)
- [ ] Commit messages are clear and descriptive
- [ ] Branch is up to date with main

## 🚫 What Not to Do

- Don't commit API keys or secrets
- Don't commit large model files
- Don't modify core architecture without discussion
- Don't break backward compatibility without good reason
- Don't submit PRs with broken code

## 💬 Getting Help

- Open an issue for questions or discussions
- Check existing issues before creating new ones
- Be respectful and constructive in all communications

## 🙏 Thank You

Your contributions help make this project better for everyone. Thank you for taking the time to contribute!

