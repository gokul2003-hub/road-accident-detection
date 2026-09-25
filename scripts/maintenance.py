import os
import sys
import time
import subprocess
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

FAILURE_LOG = os.path.join("data", "logs", "prediction_failures.csv")

def get_failure_count():
    if not os.path.exists(FAILURE_LOG):
        return 0
    try:
        with open(FAILURE_LOG, "r") as f:
            lines = f.readlines()
            return len(lines)
    except:
        return 0

def retrain_model():
    print("\n[MAINTENANCE] Detected prediction failures. Starting auto-build/retrain...")
    try:
        # Run training script
        subprocess.run([sys.executable, "scripts/train_tare.py"], check=True)
        print("[MAINTENANCE] Retraining complete. New model deployed.")
        
        # Clear the failure log after successful retraining
        if os.path.exists(FAILURE_LOG):
            os.remove(FAILURE_LOG)
            print("[MAINTENANCE] Failure log cleared.")
            
        return True
    except Exception as e:
        print(f"[MAINTENANCE] Retraining failed: {e}")
        return False

def monitor_loop():
    print("="*50)
    print("AI MAINTENANCE MONITOR: ACTIVE")
    print("Observing prediction accuracy and handling failures...")
    print("="*50)
    
    while True:
        num_failures = get_failure_count()
        
        if num_failures > 0:
            print(f"[MONITOR] Found {num_failures} prediction failures in logs.")
            # Trigger build if we have a few failures to learn from
            if num_failures >= 3:
                retrain_model()
            else:
                print(f"[MONITOR] Waiting for more failure data (need at least 3, currently {num_failures})")
        
        # Sleep for a bit before checking again
        time.sleep(10) # check every 10 seconds

if __name__ == "__main__":
    monitor_loop()
