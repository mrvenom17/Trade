#!/usr/bin/env python3
import subprocess
import os
import time

def main():
    print("=====================================================")
    print("         MSLE v2 GRID BACKTESTER (TIME-WARP)         ")
    print("=====================================================")
    
    # 1. Lower MSLE threshold to 40 for simulated environments
    os.environ["MSLE_SCORE_THRESHOLD_SIM"] = "40.0"
    
    # 2. Launch C++ engine in SIM mode
    print("[GRID] Starting C++ chaos_engine --sim")
    cpp_engine = subprocess.Popen(
        ["./build/chaos_engine", "--sim"], 
        cwd="cpp"
    )
    
    time.sleep(1)
    
    # 3. Launch Python engine 
    print("[GRID] Starting Python MSLE Brain")
    py_engine = subprocess.Popen(
        ["python3", "python/engine.py", "--sim"]
    )

    time.sleep(2)

    # 4. Launch C++ sim_feeder to stream ticks.csv
    print("[GRID] Starting C++ sim_feeder")
    sim_feeder = subprocess.Popen(
        ["cpp/build/sim_feeder"]
    )
    
    try:
        sim_feeder.wait()
        
        print("[GRID] Simulation complete. Waiting for engines to flush...")
        time.sleep(3)
        cpp_engine.terminate()
        py_engine.terminate()
        
    except KeyboardInterrupt:
        print("[GRID] Shutting down...")
        sim_feeder.terminate()
        cpp_engine.terminate()
        py_engine.terminate()

if __name__ == "__main__":
    main()
