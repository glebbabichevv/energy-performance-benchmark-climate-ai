"""
Profiling utilities for latency, RAM, VRAM, and CPU/GPU utilization.
"""

import time
import psutil
import subprocess
import os
import threading
from typing import Dict, Optional
import numpy as np


class ResourceMonitor:
    """Monitor system resources during model execution."""
    
    def __init__(self):
        self.ram_samples = []
        self.cpu_samples = []
        self.gpu_samples = []
        self.monitoring = False
        self.monitor_thread = None
    
    def start_monitoring(self, interval=0.1):
        """Start monitoring resources in background thread."""
        self.monitoring = True
        self.ram_samples = []
        self.cpu_samples = []
        self.gpu_samples = []
        
        def monitor_loop():
            while self.monitoring:
                # RAM
                process = psutil.Process(os.getpid())
                ram_mb = process.memory_info().rss / 1024 / 1024
                self.ram_samples.append(ram_mb)
                
                # CPU
                cpu_percent = psutil.cpu_percent(interval=None)
                self.cpu_samples.append(cpu_percent)
                
                # GPU (if available)
                try:
                    gpu_info = get_gpu_info()
                    if gpu_info:
                        self.gpu_samples.append(gpu_info.get('utilization', 0))
                except:
                    pass
                
                time.sleep(interval)
        
        self.monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """Stop monitoring and return statistics."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        
        stats = {
            'ram_max_mb': np.max(self.ram_samples) if self.ram_samples else 0,
            'ram_mean_mb': np.mean(self.ram_samples) if self.ram_samples else 0,
            'cpu_mean_percent': np.mean(self.cpu_samples) if self.cpu_samples else 0,
            'cpu_max_percent': np.max(self.cpu_samples) if self.cpu_samples else 0,
        }
        
        if self.gpu_samples:
            stats['gpu_mean_percent'] = np.mean(self.gpu_samples)
            stats['gpu_max_percent'] = np.max(self.gpu_samples)
        else:
            stats['gpu_mean_percent'] = 0
            stats['gpu_max_percent'] = 0
        
        return stats


def get_gpu_info() -> Optional[Dict]:
    """
    Get GPU information using nvidia-smi.
    
    Returns:
    --------
    dict or None
        Dictionary with GPU info (utilization, memory) or None if not available
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', 
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=2
        )
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines and lines[0]:
                parts = lines[0].split(',')
                if len(parts) >= 3:
                    return {
                        'utilization': float(parts[0].strip()),
                        'memory_used_mb': float(parts[1].strip()),
                        'memory_total_mb': float(parts[2].strip())
                    }
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    
    return None


def get_vram_usage_mb() -> float:
    """
    Get current VRAM usage in MB.
    
    Returns:
    --------
    float
        VRAM usage in MB, or 0 if not available
    """
    gpu_info = get_gpu_info()
    if gpu_info:
        return gpu_info.get('memory_used_mb', 0)
    return 0


def get_ram_usage_mb() -> float:
    """
    Get current RAM usage in MB.
    
    Returns:
    --------
    float
        RAM usage in MB
    """
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def measure_latency(func, *args, **kwargs):
    """
    Measure execution time of a function.
    
    Parameters:
    -----------
    func : callable
        Function to measure
    *args, **kwargs
        Arguments to pass to function
    
    Returns:
    --------
    tuple
        (result, latency_ms)
    """
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    
    latency_ms = (end_time - start_time) * 1000
    
    return result, latency_ms


def profile_model(model_func, *args, **kwargs):
    """
    Profile a model function comprehensively.
    
    Parameters:
    -----------
    model_func : callable
        Model function to profile
    *args, **kwargs
        Arguments to pass to model function
    
    Returns:
    --------
    dict
        Dictionary with profiling results
    """
    # Start resource monitoring
    monitor = ResourceMonitor()
    monitor.start_monitoring()
    
    # Get initial VRAM
    vram_initial = get_vram_usage_mb()
    ram_initial = get_ram_usage_mb()
    
    # Measure latency and execute
    start_time = time.perf_counter()
    result = model_func(*args, **kwargs)
    end_time = time.perf_counter()
    
    # Stop monitoring
    stats = monitor.stop_monitoring()
    
    # Get final VRAM
    vram_final = get_vram_usage_mb()
    ram_final = get_ram_usage_mb()
    
    latency_ms = (end_time - start_time) * 1000
    
    return {
        'latency_ms': latency_ms,
        'ram_usage_mb': max(ram_final - ram_initial, stats['ram_max_mb']),
        'vram_usage_mb': max(vram_final - vram_initial, 0),
        'cpu_utilization_percent': stats['cpu_mean_percent'],
        'gpu_utilization_percent': stats.get('gpu_mean_percent', 0),
        'result': result
    }

