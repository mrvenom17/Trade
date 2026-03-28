import os
import json
import subprocess
import glob
import pandas as pd
import optuna
from datetime import datetime, timedelta

# Day 11: AI Governor (WFO Optimizer)
# Simulates the C++ engine over a range of parameter sets, evaluates performance,
# and updates config.json if out-of-sample metrics satisfy the structural constraints.

VAULT_DIR = "vault/ticks"
SIMULATOR_BIN = "./cpp/build/chaos_engine"
CONFIG_FILE = "config/engine_config.json"
TEARSHEET_GLOB = "logs/tearsheet-*.csv"

# WFO Settings
TRAIN_DAYS = 10
TEST_DAYS = 4

def update_config(params: dict):
    with open(CONFIG_FILE, "w") as f:
        json.dump(params, f, indent=4)

def run_simulation(start_date: str, end_date: str, trial_idx: int = 0) -> pd.DataFrame:
    # Clear old tearsheets
    for f in glob.glob(TEARSHEET_GLOB):
        os.remove(f)
        
    # Run the C++ simulator over the target vault days
    cmd = [
        SIMULATOR_BIN,
        "--sim",
        "--start-date", start_date,
        "--end-date", end_date
    ]
    # We capture stderr so we can print it on crash, but suppress stdout
    import copy
    env = copy.deepcopy(os.environ)
    env["ZMQ_PORT_MARKET_PUB"] = "6555"
    env["ZMQ_PORT_LEASE_PULL"] = "6556"
    env["ZMQ_PORT_REPORT_PUB"] = "6557"
    env["ZMQ_PORT_AUTH_PULL"] = "6558"
    env["ZMQ_PORT_SIM_FEEDER"] = str(6554 + trial_idx)

    print(f"  [RUN] CMD: {' '.join(cmd)}")
    print(f"  [RUN] ZMQ_PORT_SIM_FEEDER: {env['ZMQ_PORT_SIM_FEEDER']}")

    try:
        # Launch feeder first in background
        feeder = subprocess.Popen(
            ["./cpp/build/sim_feeder"], 
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL, 
            env=env
        )
        
        # Then launch the engine (blocking, max 15s)
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
            check=True,
            text=True,
            timeout=15
        )
        feeder.wait(timeout=5)
    except subprocess.TimeoutExpired:
        feeder.kill()
        print("[ERROR] Simulator timed out (15s exceeded)!")
        raise subprocess.CalledProcessError(1, cmd)
    except subprocess.CalledProcessError as e:
        feeder.kill()
        print(f"[ERROR] Simulator crashed! Exit code: {e.returncode}")
        print(f"[ERROR] STDERR: {e.stderr}")
        raise
    except Exception as e:
        feeder.kill()
        raise e
        
    sheets = glob.glob(TEARSHEET_GLOB)
    if not sheets:
        return pd.DataFrame() # No trades
        
    latest_sheet = sorted(sheets)[-1]
    return pd.read_csv(latest_sheet)

def calculate_metrics(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 5:
        return {"pnl": 0.0, "sr": 0.0, "dd": 0.0, "trades": len(df)}
        
    total_pnl = df["session_pnl"].iloc[-1]
    trades = len(df)
    
    # Simple simulated Sharpe approximation: mean(trade_pnl) / std(trade_pnl)
    # Note: For intraday, we usually do this slightly differently, but this works for punishment.
    trade_pnls = df["session_pnl"].diff().fillna(df["session_pnl"].iloc[0])
    mean_pnl = trade_pnls.mean()
    std_pnl = trade_pnls.std()
    sr = (mean_pnl / std_pnl) if std_pnl > 1e-6 else 0.0
    
    # Max Drawdown
    cumulative = df["session_pnl"].cummax()
    drawdown = cumulative - df["session_pnl"]
    max_dd = drawdown.max()
    
    return {
        "pnl": total_pnl,
        "sr": sr,
        "dd": max_dd,
        "trades": trades
    }

def objective(trial):
    # Propose Bayesian Parameters
    params = {
        "trend_er_threshold": round(trial.suggest_float("trend_er_threshold", 0.65, 0.95), 2),
        "range_er_threshold": round(trial.suggest_float("range_er_threshold", 0.20, 0.45), 2),
        "ofi_sigma_multiplier": round(trial.suggest_float("ofi_sigma_multiplier", 1.5, 4.0), 1),
        "time_stop_seconds": int(trial.suggest_int("time_stop_seconds", 30, 300, step=30)),
        "vpoc_proximity_bps": round(trial.suggest_float("vpoc_proximity_bps", 1.0, 10.0), 1)
    }
    
    update_config(params)
    
    # Find vault dates (We want the last 14 days)
    # Realistically in production we query the Vault. Here we just assume continuous days.
    # For simplicity of the mock WFO we ask the simulator to run on all available vault data.
    # In a real pipeline, we'd pass exact --start-date and --end-date.
    
    # Run Simulation
    try:
        # Assuming vault contains enough data.
        df = run_simulation("2024-01-01", "2024-01-14", trial.number) 
    except subprocess.CalledProcessError:
        return -1000.0 # Punish crashes
        
    metrics = calculate_metrics(df)
    
    # ── THE PENALTY FUNCTION (AI Governor Constraint) ──
    # Maximize SR, but penalize heavily for:
    # 1. Negative PnL
    # 2. Drawdowns exceeding acceptable limits
    # 3. Overtrading (curve fitting) or Undertrading (no statistical significance)
    
    score = metrics["sr"]
    
    if metrics["pnl"] < 0:
        score -= 5.0
        
    if metrics["dd"] > 5000: # Example $5000 max acceptable DD
        score -= (metrics["dd"] - 5000) / 1000.0
        
    if metrics["trades"] < 50:
        score -= (50 - metrics["trades"]) * 0.1 # Penalty for undertrading
        
    if metrics["trades"] > 500:
        score -= (metrics["trades"] - 500) * 0.01 # Penalty for overtrading
        
    return score

if __name__ == "__main__":
    print("=========================================================")
    print(" AI GOVERNOR WFO PIPELINE: STARTED")
    print("=========================================================")
    
    # Set Optuna sampler to avoid aggressive overfitting initially
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=20)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    
    print("[WFO] Starting Bayesian Optimization (100 iterations)...")
    study.optimize(objective, n_trials=100)
    
    print("\n[WFO] Complete. Best parameters (In-Sample):")
    best_params = study.best_params
    for k, v in best_params.items():
        print(f"  {k}: {v}")
        
    print("[WFO] Running Out-Of-Sample Validation (Walk-Forward Analysis)...")
    update_config(best_params) # Write it so simulator loads it
    
    try:
        # Run OOS on the subsequent unseen data timeframe (e.g. Day 15 to Day 18)
        oos_df = run_simulation("2024-01-15", "2024-01-18", 999)
    except Exception as e:
        print(f"[WFO] OOS Simulator error: {e}")
        oos_df = pd.DataFrame()
        
    oos_metrics = calculate_metrics(oos_df)
    print(f"[WFO] OOS Metrics: PnL={oos_metrics['pnl']:.2f}, SR={oos_metrics['sr']:.2f}, Trades={oos_metrics['trades']}")
    
    # Walk-Forward Constraint: The in-sample optimized parameters MUST STILL 
    # generate a positive Sharpe and positive PnL on unseen Out-Of-Sample data.
    if oos_metrics["sr"] > 0.0 and oos_metrics["pnl"] > 0:
        print("[WFO] WFA Passed! Deploying parameters to production config.json.")
    else:
        print("[WFO] WFA FAILED (Overfit detected)! Reverting to structurally safe default priors.")
        # If the ML overfit the in-sample data, we revert to conservative math priors for tomorrow.
        update_config({
            "trend_er_threshold": 0.85,
            "range_er_threshold": 0.25,
            "ofi_sigma_multiplier": 3.0,
            "time_stop_seconds": 120,
            "vpoc_proximity_bps": 5.0
        })
        
    print("[WFO] Done.")
