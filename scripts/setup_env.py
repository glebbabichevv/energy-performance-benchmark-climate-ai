"""
Script to set up the environment for the benchmark.

This script automates the complete environment setup:
- Creates a virtual environment (venv)
- Installs all dependencies from requirements.txt
- Configures cmdstan for Prophet
- Provides activation instructions

Usage:
    python scripts/setup_env.py

The script:
- Creates venv/ directory
- Upgrades pip
- Installs requirements.txt
- Attempts to configure Prophet's cmdstan
- Shows instructions for activation

Platform Support:
- Windows: Uses venv\\Scripts\\
- Unix/Mac: Uses venv/bin/

TODO:
    - Add option to use conda instead of venv
    - Add support for different Python versions
    - Add automatic venv activation detection
    - Add option to install development dependencies
    - Add GPU-specific PyTorch installation
    - Add progress indicators for long operations
    - Add rollback on failure
"""

import os
import sys
import subprocess
import platform


def run_command(cmd, cwd=None, check=True):
    """Run a shell command."""
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, check=check)
    return result.returncode == 0


def main():
    """Main function."""
    print("="*60)
    print("SETTING UP BENCHMARK ENVIRONMENT")
    print("="*60)
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    
    # Check if venv already exists
    venv_path = os.path.join(project_root, 'venv')
    if os.path.exists(venv_path):
        response = input("\nVirtual environment already exists. Recreate? (yes/no): ")
        if response.lower() in ['yes', 'y']:
            import shutil
            print("Removing existing venv...")
            shutil.rmtree(venv_path)
        else:
            print("Using existing venv.")
            venv_exists = True
    else:
        venv_exists = False
    
    # Create venv
    if not venv_exists:
        print("\n1. Creating virtual environment...")
        if not run_command([sys.executable, '-m', 'venv', 'venv']):
            print("✗ Failed to create virtual environment")
            sys.exit(1)
        print("✓ Virtual environment created")
    
    # Determine activation script
    if platform.system() == 'Windows':
        activate_script = os.path.join('venv', 'Scripts', 'activate.bat')
        pip_path = os.path.join('venv', 'Scripts', 'pip')
        python_path = os.path.join('venv', 'Scripts', 'python')
    else:
        activate_script = os.path.join('venv', 'bin', 'activate')
        pip_path = os.path.join('venv', 'bin', 'pip')
        python_path = os.path.join('venv', 'bin', 'python')
    
    # Install dependencies
    print("\n2. Installing dependencies...")
    requirements_file = os.path.join(project_root, 'requirements.txt')
    
    if not os.path.exists(requirements_file):
        print(f"✗ requirements.txt not found at {requirements_file}")
        sys.exit(1)
    
    # Upgrade pip first
    print("  Upgrading pip...")
    run_command([python_path, '-m', 'pip', 'install', '--upgrade', 'pip'], check=False)
    
    # Install requirements
    print("  Installing packages from requirements.txt...")
    if not run_command([pip_path, 'install', '-r', requirements_file]):
        print("✗ Failed to install dependencies")
        sys.exit(1)
    print("✓ Dependencies installed")
    
    # Setup cmdstan for Prophet
    print("\n3. Setting up cmdstan for Prophet...")
    try:
        # Try to import prophet and trigger cmdstan installation
        print("  Installing cmdstanpy...")
        run_command([pip_path, 'install', 'cmdstanpy'], check=False)
        
        print("  Configuring cmdstan...")
        # This will trigger cmdstan download if needed
        cmd = [python_path, '-c', 'from prophet import Prophet; print("Prophet configured")']
        run_command(cmd, check=False)
        print("✓ Prophet setup completed (cmdstan will be downloaded on first use)")
    except Exception as e:
        print(f"⚠ Warning: Could not fully configure Prophet: {str(e)}")
        print("  Prophet will attempt to download cmdstan on first use")
    
    # Summary
    print("\n" + "="*60)
    print("SETUP COMPLETE")
    print("="*60)
    print("\nTo activate the virtual environment:")
    if platform.system() == 'Windows':
        print(f"  {activate_script}")
    else:
        print(f"  source {activate_script}")
    print("\nTo run the benchmark:")
    print("  python scripts/run_benchmark.py")
    print("\nTo check environment:")
    print("  python scripts/check_env.py")
    print("="*60)


if __name__ == '__main__':
    main()

