"""
Energy consumption estimation.
"""

import time
import subprocess
from typing import Optional


def get_gpu_power_watts() -> Optional[float]:
    """
    Get current GPU power consumption in Watts.
    
    Returns:
    --------
    float or None
        GPU power in Watts, or None if not available
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=power.draw', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=2
        )
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines and lines[0]:
                return float(lines[0].strip())
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    
    return None


def estimate_cpu_power_watts(cpu_utilization_percent: float) -> float:
    """
    Estimate CPU power consumption based on utilization.
    Rough estimation: idle ~10W, full load ~50-100W depending on CPU.
    
    Parameters:
    -----------
    cpu_utilization_percent : float
        CPU utilization percentage
    
    Returns:
    --------
    float
        Estimated CPU power in Watts
    """
    # Rough estimation: base power + utilization-dependent power
    base_power = 10.0  # Idle power
    max_power = 80.0   # Full load power
    utilization_factor = cpu_utilization_percent / 100.0
    
    return base_power + (max_power - base_power) * utilization_factor


def estimate_energy_consumption(
    runtime_seconds: float,
    cpu_utilization_percent: float,
    gpu_utilization_percent: float = 0.0
) -> dict:
    """
    Estimate energy consumption for model execution.
    
    Parameters:
    -----------
    runtime_seconds : float
        Total runtime in seconds
    cpu_utilization_percent : float
        Average CPU utilization percentage
    gpu_utilization_percent : float
        Average GPU utilization percentage (default: 0)
    
    Returns:
    --------
    dict
        Dictionary with energy estimates
    """
    # CPU energy
    cpu_power = estimate_cpu_power_watts(cpu_utilization_percent)
    cpu_energy_joules = cpu_power * runtime_seconds
    cpu_energy_kwh = cpu_energy_joules / 3600000  # Convert to kWh
    
    # GPU energy
    gpu_power = get_gpu_power_watts()
    if gpu_power is None:
        # Estimate GPU power if nvidia-smi not available
        if gpu_utilization_percent > 0:
            # Rough estimate: GPU uses more power when utilized
            gpu_power = 50.0 + (gpu_utilization_percent / 100.0) * 200.0
        else:
            gpu_power = 10.0  # Idle GPU
    else:
        # Use actual measured power
        pass
    
    gpu_energy_joules = gpu_power * runtime_seconds
    gpu_energy_kwh = gpu_energy_joules / 3600000
    
    # Total energy
    total_power = cpu_power + gpu_power
    total_energy_joules = total_power * runtime_seconds
    total_energy_kwh = total_energy_joules / 3600000
    
    return {
        'cpu_power_watts': cpu_power,
        'gpu_power_watts': gpu_power,
        'total_power_watts': total_power,
        'cpu_energy_joules': cpu_energy_joules,
        'gpu_energy_joules': gpu_energy_joules,
        'total_energy_joules': total_energy_joules,
        'cpu_energy_kwh': cpu_energy_kwh,
        'gpu_energy_kwh': gpu_energy_kwh,
        'total_energy_kwh': total_energy_kwh
    }

