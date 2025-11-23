"""
Script to run the full benchmark pipeline.

This script provides a convenient way to run the complete benchmark with
optional flags for cleanup and model selection.

Usage:
    python scripts/run_benchmark.py                    # Run full benchmark
    python scripts/run_benchmark.py --cleanup            # Clean before running
    python scripts/run_benchmark.py --skip-llm           # Skip LLM models

The script:
- Changes to project root directory
- Optionally cleans previous results
- Runs python main.py with appropriate flags
- Handles errors and interruptions gracefully

TODO:
    - Add --models flag to select specific models
    - Add --horizon flag to set forecast horizon
    - Add --quick flag for faster testing (fewer epochs)
    - Add progress bar for long-running benchmarks
    - Add email/notification on completion
    - Support parallel model execution
"""

import sys
import os
import subprocess


def main():
    """Main function."""
    # Get script directory and project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    # Change to project root
    os.chdir(project_root)
    
    # Build command
    cmd = [sys.executable, 'main.py']
    
    # Parse flags
    skip_llm = '--skip-llm' in sys.argv or '--no-llm' in sys.argv
    cleanup_first = '--cleanup' in sys.argv or '-c' in sys.argv
    
    if cleanup_first:
        print("Cleaning up previous results first...")
        cleanup_cmd = [sys.executable, 'scripts/clean.py', '--force']
        subprocess.run(cleanup_cmd, cwd=project_root)
        print()
    
    if skip_llm:
        # Note: This would require modifying main.py to accept flags
        # For now, just pass the flag
        cmd.append('--skip-llm')
        print("Note: LLM models will be skipped (if supported)")
    
    print("="*60)
    print("RUNNING BENCHMARK")
    print("="*60)
    print(f"Command: {' '.join(cmd)}\n")
    
    # Run benchmark
    try:
        result = subprocess.run(cmd, cwd=project_root)
        sys.exit(result.returncode)
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error running benchmark: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()

