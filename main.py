# main.py
"""
Final automatic MEXC Futures BUY/SELL/WHale bot
- Uses 1h + 15m
- EMA9/EMA21, RSI, volume spike, small-move checks
- Sends Telegram messages immediately when signals occur
"""

import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime

# === Settings ===
INTERVAL_MAIN = "1h"
INTERVAL_FAST = "15m"
LIMIT_MAIN = 200
LIMIT_FAST = 200

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

MEXC_CONTRACT_DETAIL = "https://contract.mexc.com/api/v1/contract/detail"
MEXC_KLINE = "https://contract.mexc.com/api/v1/contract/kline/{}?interval={}&limit={}"

# === Helpers / indicators ===
def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

# === Telegram send (debuggable) ===
def send_telegram(text):
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("❌ TELEGRAM_TOKEN veya CHAT_ID eksik.")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=15)
        print(f"[TG] status: {r.status_code}")
        if r.status_code != 200:
            print("[TG] response:", r.text)
        return r.status_code == 200
    except Exception as e:
        print("Telegram error:", e)
        return False

# === Fetch futures symbols ===
def fetch_futures_symbols():
    try:
        r = requests.get(MEXC_CONTRACT_DETAIL, timeout=10)
        j = r.json()
        data = j.get("data") or []
        symbols = [item["symbol"] for item in data if item.get("state", 1) == 0]
        return symbols
    except Exception as e:
        print("fetch_futures_symbols error:", e)
        return []

# === Fetch klines ===
def fetch_klines(symbol, interval, limit):
    try:
        url = MEXC_KLINE.format(symbol, interval, limit)
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            print(f"Kline API {symbol} {interval} returned {r.status_code}")
            return None
        j = r.json()
        data = j.get("data") or j.get("datas") or []
        if not data:
            return None
        df = pd.DataFrame(data)
        if df.shape[1] >= 6:
            df = df.iloc[:, :6]
            df.columns = ["time", "open", "high", "low", "close", "volume"]
        else:
            print("Unexpected kline shape for", symbol)
            return None
        df[["open","high","low","close","volume"]] = df[["open","high","low","close","volume"]].astype(float)
        return df
    except Exception as e:
        print("fetch_klines error:", symbol, interval, e)
        return None

# === Volume spike ===
def is_volume_spike(df, lookback=20, mult=2.0):
    if len(df) < lookback + 1:
        return False
    vol_avg = df["volume"].iloc[-(lookback+1):-1].mean()
    last_vol = df["volume"].iloc[-1]
    if vol_avg <= 0:
        return False
    return last_vol > vol_avg * mult

# === small move check ===
def small_move(last_open, last_close, pct_threshold=0.03):
    return abs(last_open - last_close) / max(1e-9, last_close) < pct_threshold

# === Per-symbol analysis ===
def analyze_symbol(symbol):
    signals = []

    df_main = fetch_klines(symbol, INTERVAL_MAIN, LIMIT_MAIN)
    df_fast = fetch_klines(symbol, INTERVAL_FAST, LIMIT_FAST)

    if df_main is None:
        return signals

    df_main["ema9"] = ema(df_main["close"], 9)
    df_main["ema21"] = ema(df_main["close"], 21)
    df_main["rsi"] = rsi(df_main["close"])

    last = df_main.iloc[-1]
    prev = df_main.iloc[-2]
    price_change_pct = (last["close"] - prev["close"]) / prev["close"] * 100

    vol_spike_main = is_volume_spike(df_main, lookback=20, mult=2.0)
    vol_spike_fast = False
    if df_fast is not None:
        vol_spike_fast = is_volume_spike(df_fast, lookback=20, mult=2.0)

    last_small_move = small_move(last["open"], last["close"], pct_threshold=0.03)
    rsi_val = last["rsi"] if not np.isnan(last["rsi"]) else None
    ema_relation = last["ema9"] - last["ema21"]

    # SELL logic
    if price_change_pct <= -0.7 and (rsi_val is not None and rsi_val < 45) and ema_relation < 0:
        signals.append(f"🔴 SELL (weak): {symbol} {price_change_pct:.2f}% RSI={rsi_val:.1f}")

    if price_change_pct <= -2.0 and (rsi_val is not None and rsi_val < 40) and (vol_spike_main or vol_spike_fast):
        signals.append(f"🔻 STRONG SELL: {symbol} {price_change_pct:.2f}% RSI={rsi_val:.1f} vol_spike")

    if vol_spike_main and last["close"] < last["open"] and last_small_move:
        signals.append(f"🐋 WHALE SELL: {symbol} vol={last['volume']:.0f}")

    # BUY logic
    if price_change_pct >= 0.7 and (rsi_val is not None and rsi_val > 55) and ema_relation > 0:
        signals.append(f"🟢 BUY (weak): {symbol} +{price_change_pct:.2f}% RSI={rsi_val:.1f}")

    if price_change_pct >= 2.0 and (rsi_val is not None and rsi_val > 60) and (vol_spike_main or vol_spike_fast):
        signals.append(f"🔺 STRONG BUY: {symbol} +{price_change_pct:.2f}% RSI={rsi_val:.1f} vol_spike")

    if vol_spike_main and last["close"] > last["open"] and last_small_move:
        signals.append(f"🐳 WHALE BUY: {symbol} vol={last['volume']:.0f}")

    # fast timeframe mini-trend note
    if df_fast is not None and len(df_fast) >= 5:
        closes = df_fast["close"].iloc[-5:]
        fast_trend = np.sign(closes.diff().mean())
        if fast_trend < 0:
            signals = [s + " (fast trend down)" if "BUY" in s else s for s in signals]
        elif fast_trend > 0:
            signals = [s + " (fast trend up)" if "SELL" in s else s for s in signals]

    return signals

# === Main run ===
def main():
    print("Starting analysis:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    symbols = fetch_futures_symbols()
    if not symbols:
        print("No symbols fetched - aborting.")
        return

    total_signals = []
    for sym in symbols:
        try:
            sigs = analyze_symbol(sym)
            if sigs:
                for s in sigs:
                    total_signals.append(s)
                    send_telegram(s)
                    time.sleep(0.3)
            else:
                print(f"{sym}: no signals")
        except Exception as e:
            print("Error analyzing", sym, e)
        time.sleep(0.2)

    if total_signals:
        summary = f"📌 {len(total_signals)} signals found at {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        send_telegram(summary)
    else:
        print("No signals found in this run.")

if __name__ == "__main__":
    main()
