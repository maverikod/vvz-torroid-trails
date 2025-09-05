#!/usr/bin/env python3
"""
GPU Monitor Script for Toroidal Tail Experiment
Shows real-time CUDA/GPU usage during computation
"""

import subprocess
import time
import sys
import os

def get_gpu_info():
    """Get GPU information using nvidia-smi"""
    try:
        result = subprocess.run([
            'nvidia-smi',
            '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
            '--format=csv,noheader,nounits'
        ], capture_output=True, text=True, timeout=5)

        if result.returncode == 0:
            data = result.stdout.strip().split(',')
            return {
                'memory_used': int(data[0]),
                'memory_total': int(data[1]),
                'utilization': int(data[2]),
                'temperature': int(data[3])
            }
    except:
        pass
    return None

def print_gpu_status():
    """Print current GPU status"""
    gpu_info = get_gpu_info()
    if gpu_info:
        mem_percent = (gpu_info['memory_used'] / gpu_info['memory_total']) * 100
        print("2d", end='')
        print(",.0f"                 f"°C]", end='', flush=True)
    else:
        print("2d", end='', flush=True)

def monitor_gpu():
    """Monitor GPU usage in real-time"""
    print("🚀 GPU Monitor Started")
    print("Format: [Memory: XXXX/XXXX MB (XX%)] [GPU: XX%] [Temp: XX°C]")
    print("-" * 60)

    try:
        while True:
            print_gpu_status()
            time.sleep(2)  # Update every 2 seconds
    except KeyboardInterrupt:
        print("\n👋 GPU Monitor Stopped")

if __name__ == "__main__":
    monitor_gpu()
