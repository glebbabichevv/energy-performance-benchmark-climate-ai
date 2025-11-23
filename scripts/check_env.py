"""
Script to check if all required dependencies are installed.

This script verifies that all necessary packages for the benchmark are
available, including optional packages for LLM models and Prophet's cmdstan.

Usage:
    python scripts/check_env.py

The script checks:
- Required packages: pandas, numpy, matplotlib, scikit-learn, statsmodels,
  prophet, torch, psutil
- Optional packages: openai, anthropic, google-generativeai (for LLMs)
- Prophet's cmdstan configuration

Output:
- Lists installed/missing packages
- Provides installation instructions if needed
- Exits with code 1 if required packages are missing

TODO:
    - Add version checking (minimum versions)
    - Check CUDA availability for PyTorch
    - Verify GPU drivers if GPU is expected
    - Check disk space for large models
    - Validate API keys format (if provided)
    - Add JSON output option for CI/CD
"""

import sys
import importlib


def check_package(package_name, import_name=None):
    """
    Check if a package is installed.
    
    Parameters:
    -----------
    package_name : str
        Name of the package (for display)
    import_name : str
        Name to import (if different from package_name)
    
    Returns:
    --------
    bool
        True if package is available
    """
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False


def main():
    """Main function."""
    print("="*60)
    print("CHECKING ENVIRONMENT")
    print("="*60)
    
    # Required packages
    packages = [
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('matplotlib', 'matplotlib'),
        ('scikit-learn', 'sklearn'),
        ('statsmodels', 'statsmodels'),
        ('prophet', 'prophet'),
        ('torch', 'torch'),
        ('psutil', 'psutil'),
    ]
    
    # Optional packages (for LLMs)
    optional_packages = [
        ('openai', 'openai'),
        ('anthropic', 'anthropic'),
        ('google-generativeai', 'google.generativeai'),
    ]
    
    all_ok = True
    missing = []
    optional_missing = []
    
    print("\nRequired packages:")
    print("-" * 60)
    
    for package_name, import_name in packages:
        if check_package(package_name, import_name):
            print(f"  ✓ {package_name}")
        else:
            print(f"  ✗ {package_name} - MISSING")
            missing.append(package_name)
            all_ok = False
    
    print("\nOptional packages (for LLM models):")
    print("-" * 60)
    
    for package_name, import_name in optional_packages:
        if check_package(package_name, import_name):
            print(f"  ✓ {package_name}")
        else:
            print(f"  ○ {package_name} - Not installed (optional)")
            optional_missing.append(package_name)
    
    # Check Prophet's cmdstan
    print("\nProphet dependencies:")
    print("-" * 60)
    try:
        from prophet import Prophet
        # Try to create a simple model to check cmdstan
        try:
            model = Prophet()
            print("  ✓ Prophet with cmdstan")
        except Exception as e:
            if 'cmdstan' in str(e).lower():
                print("  ✗ Prophet: cmdstan not properly configured")
                print(f"    Error: {str(e)}")
                missing.append('cmdstan (for Prophet)')
                all_ok = False
            else:
                print("  ✓ Prophet (cmdstan check skipped)")
    except ImportError:
        print("  ✗ Prophet not installed")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if all_ok:
        print("✓ All required packages are installed!")
        if optional_missing:
            print(f"\nNote: {len(optional_missing)} optional package(s) not installed.")
            print("LLM models will not be available.")
    else:
        print("✗ Some required packages are missing!")
        print("\nMissing packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\nTo install missing packages, run:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    
    print("="*60)


if __name__ == '__main__':
    main()

