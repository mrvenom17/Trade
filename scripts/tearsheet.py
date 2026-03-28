#!/usr/bin/env python3
"""
Generates ruthless metrics from the Determinsitic Replay simulator trades.csv.
"""
import pandas as pd
import numpy as np
import os
import argparse

REGIME_NAMES = {
    0: "TREND",
    1: "RANGE",
    2: "TRANSITION",
    3: "DEAD"
}

def generate_tearsheet(csv_path="data/trades.csv"):
    if not os.path.exists(csv_path) or os.stat(csv_path).st_size == 0:
        print(f"[ERROR] {csv_path} not found or empty.")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("[WARNING] No trades found in CSV.")
        return

    total_pnl = df["pnl"].sum()
    win_rate = len(df[df["pnl"] > 0]) / len(df) * 100 if len(df) > 0 else 0.0

    # Max Drawdown
    df["cum_pnl"] = df["pnl"].cumsum()
    df["peak"] = df["cum_pnl"].cummax()
    df["drawdown"] = df["cum_pnl"] - df["peak"]
    max_drawdown = df["drawdown"].min()
    
    # Sharpe Ratio logic (pseudo-Sharpe scaled by sqrt(N) for trade frequency)
    # Using fixed $1000 base capital for return scaling
    df["return"] = df["pnl"] / 1000.0
    mean_ret = df["return"].mean()
    std_ret = df["return"].std()
    
    # We use per-trade sharpe scaled by sqrt(total_trades) 
    sharpe = (mean_ret / std_ret) * np.sqrt(len(df)) if std_ret > 0 else 0.0

    print("=" * 60)
    print("                 MSLE v2 — TEAR SHEET                 ")
    print("=" * 60)
    print(f" Total Trades:      {len(df)}")
    print(f" Total PnL:         ${total_pnl:.4f}")
    print(f" Win Rate:          {win_rate:.2f}%")
    print(f" Max Drawdown:      ${max_drawdown:.4f}")
    print(f" Trade Sharpe:      {sharpe:.2f}")
    print("-" * 60)
    print(" WIN-RATE BY REGIME")
    print("-" * 60)

    for regime_id, group in df.groupby("regime"):
        reg_name = REGIME_NAMES.get(regime_id, "UNKNOWN")
        reg_total = len(group)
        reg_wins = len(group[group["pnl"] > 0])
        reg_win_rate = reg_wins / reg_total * 100 if reg_total > 0 else 0.0
        reg_pnl = group["pnl"].sum()
        print(f" {reg_name:<12} | {reg_total:>4} trades | {reg_win_rate:>5.1f}% WR | PnL: ${reg_pnl:>7.4f}")

    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/trades.csv", help="Path to trades.csv")
    args = parser.parse_args()
    generate_tearsheet(args.csv)
