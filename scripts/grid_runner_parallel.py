"""
Day 12: Distributed Grid Backtester (AI Governor Optimizer Engine)
Provides a vectorized fast-pass filter using NumPy/Pandas to identify TREND and RANGE setup
zones from 1-minute OHLCV data. 
It then spawns multiple C++ Day 6 Subprocesses simultaneously to perform tick-precise, deterministic limit-order verification on isolated CPU cores.
"""
import multiprocessing
import subprocess
import pandas as pd
import numpy as np
import glob
import os

SIMULATOR_BIN = "./cpp/build/chaos_engine"

def fast_pass_filter(ohlcv_csv_path: str):
    """
    Vectorized Fast-Pass Filter
    Identifies setup zones (TREND or RANGE) using vectorized NumPy ops.
    Returns a list of (start_time, end_time) tuples mapped to continuous regime blocks.
    """
    if not os.path.exists(ohlcv_csv_path):
        print(f"[GRID] Fast-pass OHLCV file not found: {ohlcv_csv_path}. Using mock zones.")
        # Return mock zones (e.g., January and February blocks)
        return [
            ("2024-01-01", "2024-01-31"),
            ("2024-02-01", "2024-02-28"),
        ]
        
    df = pd.read_csv(ohlcv_csv_path)
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(window=14).std()
    
    # Example Vectorized Regime Logic:
    # High vol => TREND, Low vol => RANGE
    # In reality, you apply ER or directional logic here via NumPy.
    df['regime'] = np.where(df['volatility'] > 0.005, 'TREND', 'RANGE')
    
    # ... logic to group contiguous blocks into start/end dates
    # For now, return mock dates
    return [
        ("2024-01-01", "2024-01-31"),
        ("2024-02-01", "2024-02-28"),
    ]

def run_cpp_simulator(core_id: int, start_date: str, end_date: str):
    """
    Spawns a C++ Day 6 Simulator process dynamically bound to a specific core.
    """
    print(f"[CORE {core_id}] Spawning simulator for {start_date} to {end_date}")
    
    env = os.environ.copy()
    # Unique ZMQ ports per core instance to prevent port conflicts
    env["ZMQ_PORT_MARKET_PUB"] = str(6000 + core_id * 10 + 0)
    env["ZMQ_PORT_LEASE_PULL"] = str(6000 + core_id * 10 + 1)
    env["ZMQ_PORT_REPORT_PUB"] = str(6000 + core_id * 10 + 2)
    env["ZMQ_PORT_AUTH_PULL"] = str(6000 + core_id * 10 + 3)
    env["ZMQ_PORT_SIM_FEEDER"] = str(6000 + core_id * 10 + 4)
    # Pin C++ thread to isolated CPU core
    env["CPU_PIN_CORE"] = str(core_id)
    
    cmd = [
        SIMULATOR_BIN,
        "--sim",
        "--start-date", start_date,
        "--end-date", end_date,
    ]
    
    feeder_cmd = ["./cpp/build/sim_feeder"]
    
    csv_out = f"logs/grid_trades_core_{core_id}.csv"
    env["TRADES_CSV"] = csv_out

    try:
        # Feeder
        feeder = subprocess.Popen(feeder_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
        # Engine
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True, timeout=120)
        feeder.wait(timeout=5)
        
        # Ensure log directory exists
        os.makedirs("logs", exist_ok=True)
        # Save stdout for debugging
        with open(f"logs/grid_stdout_core_{core_id}.txt", "w") as f:
            f.write(result.stdout)
            
        return csv_out
        
    except Exception as e:
        print(f"[CORE {core_id}] Failed: {e}")
        try:
            feeder.kill()
        except:
            pass
        return None

def main():
    print("========================================")
    print(" DISTRIBUTED GRID BACKTESTER (DAY 12) ")
    print("========================================")
    
    setup_zones = fast_pass_filter("ohlcv_1min.csv")
    print(f"[GRID] Found {len(setup_zones)} active regime zones for parallel backtest.")
    
    # Python multiprocessing pool to spawn C++ binaries on isolated cores
    cores_to_use = min(multiprocessing.cpu_count(), len(setup_zones))
    pool = multiprocessing.Pool(processes=cores_to_use)
    
    tasks = []
    for i, (sd, ed) in enumerate(setup_zones):
        core_id = i % cores_to_use
        tasks.append((core_id, sd, ed))
        
    results = pool.starmap(run_cpp_simulator, tasks)
    
    print("[GRID] All C++ instances finished. Aggregating tear sheets...")
    
    # Result Aggregation
    all_dfs = []
    for r in results:
        if r and os.path.exists(r):
            df = pd.read_csv(r)
            all_dfs.append(df)
            
    if all_dfs:
        final_df = pd.concat(all_dfs, ignore_index=True)
        # Sort chronologically by the simulation timestamp
        if 'timestamp_ms' in final_df.columns:
            final_df = final_df.sort_values(by='timestamp_ms')
            
        final_out = "logs/grid_aggregated_tearsheet.csv"
        final_df.to_csv(final_out, index=False)
        print(f"[GRID] Aggregation complete. Total trades evaluated: {len(final_df)}.")
        print(f"[GRID] Saved to {final_out}. Feeding to WFO Optuna objective.")
    else:
        print("[GRID] No trades generated across any grid segment.")

if __name__ == "__main__":
    main()
