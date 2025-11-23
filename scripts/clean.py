"""
Script to clean up benchmark project.

This script removes:
- results/ directory (all benchmark results)
- plots/ directory (all generated plots)
- .prophet/ cache directory
- All __pycache__/ directories throughout the project
- All .pyc files

Usage:
    python scripts/clean.py              # Interactive cleanup
    python scripts/clean.py --force      # Skip confirmation
    python scripts/clean.py --all        # Also remove data/climate.csv

TODO:
    - Add option to preserve specific result files
    - Add dry-run mode to preview what will be deleted
    - Add logging to file option
    - Support selective cleanup (only results, only plots, etc.)
"""

import os
import glob
import shutil
import sys


def clean_results(confirm=True):
    """
    Clean up all benchmark results.
    
    Parameters:
    -----------
    confirm : bool
        If True, print what will be deleted (default: True)
    """
    files_removed = []
    dirs_removed = []
    
    # Directories to remove completely
    dirs_to_remove = [
        'results',
        'plots',
        '.prophet'
    ]
    
    print("="*60)
    print("CLEANING UP BENCHMARK PROJECT")
    print("="*60)
    
    # Remove directories
    for dir_path in dirs_to_remove:
        if os.path.exists(dir_path):
            if confirm:
                print(f"  Removing directory: {dir_path}/")
            shutil.rmtree(dir_path)
            dirs_removed.append(dir_path)
    
    # Clean __pycache__ directories recursively
    pycache_dirs = []
    for root, dirs, files in os.walk('.'):
        # Skip venv and .git directories
        if 'venv' in root or '.venv' in root or '.git' in root:
            continue
        
        if '__pycache__' in dirs:
            pycache_path = os.path.join(root, '__pycache__')
            if confirm:
                print(f"  Removing: {pycache_path}/")
            shutil.rmtree(pycache_path)
            pycache_dirs.append(pycache_path)
    
    # Remove .pyc files
    pyc_files = []
    for root, dirs, files in os.walk('.'):
        # Skip venv and .git directories
        if 'venv' in root or '.venv' in root or '.git' in root:
            continue
        
        for file in files:
            if file.endswith('.pyc'):
                pyc_path = os.path.join(root, file)
                if confirm:
                    print(f"  Removing: {pyc_path}")
                os.remove(pyc_path)
                pyc_files.append(pyc_path)
    
    # Summary
    print("\n" + "="*60)
    print("CLEANUP SUMMARY")
    print("="*60)
    print(f"Directories removed: {len(dirs_removed)}")
    print(f"__pycache__ directories removed: {len(pycache_dirs)}")
    print(f".pyc files removed: {len(pyc_files)}")
    
    if dirs_removed:
        print("\nRemoved directories:")
        for dir in dirs_removed:
            print(f"  ✓ {dir}/")
    
    if pycache_dirs:
        print(f"\nRemoved {len(pycache_dirs)} __pycache__ directories")
    
    if pyc_files:
        print(f"Removed {len(pyc_files)} .pyc files")
    
    print("\n✓ Cleanup completed successfully!")
    print("="*60)


def clean_all(confirm=True):
    """
    Clean everything including data files (use with caution).
    
    Parameters:
    -----------
    confirm : bool
        If True, print what will be deleted (default: True)
    """
    clean_results(confirm=confirm)
    
    # Additional cleanup for --all flag
    additional_files = [
        'data/climate.csv'  # Regenerated data
    ]
    
    print("\n" + "="*60)
    print("ADDITIONAL CLEANUP (--all flag)")
    print("="*60)
    
    for file_path in additional_files:
        if os.path.exists(file_path):
            if confirm:
                print(f"  Removing: {file_path}")
            os.remove(file_path)
    
    print("✓ Additional cleanup completed!")


def main():
    """Main function."""
    # Check for --all flag
    clean_all_flag = '--all' in sys.argv or '-a' in sys.argv
    force = '--force' in sys.argv or '-f' in sys.argv
    
    if not force:
        if clean_all_flag:
            response = input("\nAre you sure you want to delete ALL files including data? (yes/no): ")
        else:
            response = input("\nAre you sure you want to clean up benchmark results? (yes/no): ")
        
        if response.lower() not in ['yes', 'y']:
            print("Cleanup cancelled.")
            return
    
    if clean_all_flag:
        clean_all(confirm=True)
    else:
        clean_results(confirm=True)


if __name__ == '__main__':
    main()

