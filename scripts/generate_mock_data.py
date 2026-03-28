#!/usr/bin/env python3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_mock_data():
    np.random.seed(42)
    start_date = datetime(2026, 1, 1, 9, 15) # Market open
    
    # 1. Configuration
    DAYS = 30
    MINS_PER_DAY = 375 # 6 hours 15 mins (09:15 to 15:30)
    TOTAL_MINS = DAYS * MINS_PER_DAY
    
    # 2. Base Random Walk
    base_price = 50000.0
    returns = np.random.normal(0, 0.0005, TOTAL_MINS)
    
    # 3. Inject Massive Trend Days (Directional ER > 0.7)
    trend_days = [2, 5, 12, 19, 25] # 0-indexed day numbers
    for day in trend_days:
        start_idx = day * MINS_PER_DAY
        end_idx = start_idx + MINS_PER_DAY
        # Inject persistent upward drift
        returns[start_idx:end_idx] += np.random.normal(0.0002, 0.0001, MINS_PER_DAY)

    prices = base_price * np.exp(np.cumsum(returns))
    
    # Generate OHLCV
    ohlcv = []
    ticks = []
    
    current_time = start_date
    tick_id = 0
    
    print("Generating Synthetic Prices...")
    for i in range(TOTAL_MINS):
        # Handle overnight gap
        if i > 0 and i % MINS_PER_DAY == 0:
            current_time += timedelta(days=1)
            # Skip weekends
            while current_time.weekday() >= 5:
                current_time += timedelta(days=1)
            current_time = current_time.replace(hour=9, minute=15)
        
        p = prices[i]
        
        # Golden Setup: Day 5 (index 4), 10:15 AM (60 mins in)
        is_golden_setup = (i // MINS_PER_DAY == 4) and (i % MINS_PER_DAY == 60)
        
        # 1-minute OHLCV approximation
        high = p * (1 + abs(np.random.normal(0, 0.001)))
        low = p * (1 - abs(np.random.normal(0, 0.001)))
        open_px = p * (1 + np.random.normal(0, 0.0005))
        close_px = p
        vol = int(abs(np.random.normal(100, 50)))
        
        if is_golden_setup:
            high = high * 1.005 # Pierce previous day high
            vol = 5000 # Massive TradeVol
            
        ohlcv.append({
            "timestamp": int(current_time.timestamp() * 1000),
            "open": open_px,
            "high": high,
            "low": low,
            "close": close_px,
            "volume": vol
        })
        
        # Generate 10 ticks per minute
        for t in range(10):
            tick_time = current_time + timedelta(seconds=t*6)
            tick_p = low + (high - low) * np.random.random()
            
            bid = tick_p * 0.9999
            ask = tick_p * 1.0001
            bid_vol = int(abs(np.random.normal(10, 5)))
            ask_vol = int(abs(np.random.normal(10, 5)))
            
            if is_golden_setup and t == 5:
                # The Exact Golden Setup Moment
                bid_vol = 10000     # Absorption
                trade_vol = 5000    # Confirms absorption
                # To flip OFI negative violently, we simulate a drop in Bid and Ask immediately after
            else:
                trade_vol = int(vol / 10)
                
            ticks.append({
                "timestamp": int(tick_time.timestamp() * 1e9), # Nanoseconds for C++
                "bid": bid,
                "ask": ask,
                "bid_v": bid_vol,
                "ask_v": ask_vol,
                "trade_p": tick_p,
                "trade_v": trade_vol
            })
            
        current_time += timedelta(minutes=1)
        
    print(f"Generated {len(ohlcv)} OHLCV candles")
    pd.DataFrame(ohlcv).to_csv("data/ohlcv_1min.csv", index=False)
    
    print(f"Generated {len(ticks)} Ticks")
    pd.DataFrame(ticks).to_csv("data/ticks.csv", index=False)
    print("Files written: data/ohlcv_1min.csv, data/ticks.csv")

if __name__ == "__main__":
    generate_mock_data()
