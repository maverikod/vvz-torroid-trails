#!/usr/bin/env python3
"""
Quick GPU test for hypothesis verification
"""

import sys
import os
sys.path.insert(0, 'src')

import subprocess
import threading
import time

def gpu_monitor():
    """Monitor GPU usage in background"""
    print("🚀 GPU Monitor Started")
    try:
        while True:
            result = subprocess.run([
                'nvidia-smi',
                '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=2)

            if result.returncode == 0:
                data = result.stdout.strip().split(',')
                mem_used = int(data[0])
                mem_total = int(data[1])
                util = int(data[2])
                temp = int(data[3])

                mem_percent = (mem_used / mem_total) * 100
                print("2d", end='')
                sys.stdout.flush()

            time.sleep(1)
    except:
        pass

# Start GPU monitoring in background
monitor_thread = threading.Thread(target=gpu_monitor, daemon=True)
monitor_thread.start()

print("🔬 Starting Quick GPU Test")
print("=" * 50)

# Import and run experiment
try:
    from toro_tail_experiment import cli
    import sys as sys_mod

    # Set up arguments
    sys_mod.argv = ['cli', '--config', 'examples/sample_config.yaml']

    print("⚡ Running experiment with GPU acceleration...")
    cli.main()

    print("\n✅ Test completed!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n📊 Checking results...")

# Check if results exist
if os.path.exists('results/single_test/experiment_report.md'):
    print("📋 Results found! Reading report...")

    with open('results/single_test/experiment_report.md', 'r') as f:
        content = f.read()
        print("\n" + "="*50)
        print("EXPERIMENT REPORT")
        print("="*50)
        print(content)
else:
    print("❌ No results found")

print("\n🎯 GPU Test Complete!")
