"""Train a calibrated LightGBM model for Kalshi KXBTC15M (BTC up/down, 15 minutes).

Usage:
    python train_model.py                  # label approximates Kalshi settlement
    python train_model.py --label candle   # label = window close >= window open
    python train_model.py --days 120

`live_bot.py` imports the feature code from this file, so training and live
inference cannot drift apart.

Kalshi settles on the 60-second average of CF Benchmarks' BRTI before the close
versus the same average before the open. The default "settlement" label
approximates each average with the OHLC4 of the matching Coinbase 1m candle.
"""
from __future__ import annotations

import argparse
import math
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

MODEL_PATH = "btc15m_model.joblib"
MAX_DECISION_MINUTE = 12          # minute 12 = 3 minutes remaining
MIN_EDGE = 0.035
KELLY_MULT = 0.25
MAX_BET_FRACTION = 0.04
DAILY_LOSS_LIMIT = 0.15
TAKER_RATE, MAKER_RATE = 0.07, 0.0175

FEATURES = [
    "minute", "time_remaining", "dist", "dist_z", "ret_1m", "ret_3m", "ret_5m",
    "rv_5", "rv_15", "rv_60", "rv_ratio", "vol_spike_1m", "vol_spike_5m",
    "bar_range", "window_pos",
]

LGB_PARAMS = dict(
    objective="binary", metric="binary_logloss", learning_rate=0.02,
    num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
    verbosity=-1, seed=42, deterministic=True, force_row_wise=True,
)


# --------------------------------------------------------------------- fees
def fee_total(price: float, count: float, rate: float, multiplier: float = 1.0) -> float:
    """Kalshi quadratic fee in dollars, rounded up to $0.0001."""
    raw = multiplier * rate * count * price * (1.0 - price)
    return math.ceil(raw * 10_000 - 1e-9) / 10_000


def kelly_fraction(prob: float, price: float) -> float:
    """Quarter-Kelly fraction of balance, capped at 4%."""
    if not 0 < price < 1:
        return 0.0
    return max(0.0, min(KELLY_MULT * (prob - price) / (1 - price), MAX_BET_FRACTION))


# --------------------------------------------------------------------- data
def fetch_candles(days: float, exchange=None) -> pd.DataFrame:
    """Download completed Coinbase BTC/USD 1m candles, indexed by open time (UTC)."""
    import ccxt

    exchange = exchange or ccxt.coinbase({"enableRateLimit": True})
    now_ms = exchange.milliseconds()
    end_ms = now_ms - now_ms % 60_000            # excludes the forming candle
    since = end_ms - int(days * 86_400_000)
    rows: list = []
    while since < end_ms:
        for attempt in range(6):
            try:
                batch = exchange.fetch_ohlcv("BTC/USD", "1m", since=since, limit=300)
                break
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable):
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        batch = [r for r in batch if since <= r[0] < end_ms]
        rows.extend(batch)
        since = batch[-1][0] + 60_000 if batch else since + 300 * 60_000
    if not rows:
        raise RuntimeError("Coinbase returned no candles")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
    return df[~df.index.duplicated()].sort_index()


def regular_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing minutes (no trades) with flat, zero-volume bars."""
    out = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="1min"))
    out["close"] = out["close"].ffill()
    for col in ("open", "high", "low"):
        out[col] = out[col].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out


# ----------------------------------------------------------------- features
def build_features(candles: pd.DataFrame, label_mode: str = "settlement") -> pd.DataFrame:
    """One row per completed minute. Each row uses only data up to that minute's close."""
    df = regular_grid(candles)
    close, vol = df["close"], df["volume"]
    ret = np.log(close).diff()
    window = df.index.floor("15min")

    out = pd.DataFrame(index=df.index)
    out["window"] = window
    out["minute"] = (df.index.minute % 15) + 1     # minutes elapsed at bar close
    out["time_remaining"] = (15 - out["minute"]) / 15

    typical = df[["open", "high", "low", "close"]].mean(axis=1)
    if label_mode == "settlement":
        ref = typical.reindex(window - pd.Timedelta(minutes=1)).to_numpy()
    elif label_mode == "candle":
        ref = df["open"].reindex(window).to_numpy()
    else:
        raise ValueError(f"unknown label mode: {label_mode}")
    out["ref"] = ref

    for n in (1, 3, 5):
        out[f"ret_{n}m"] = np.log(close / close.shift(n))
    for n in (5, 15, 60):
        out[f"rv_{n}"] = ret.rolling(n).std()
    out["rv_ratio"] = out["rv_5"] / (out["rv_60"] + 1e-9)
    out["vol_spike_1m"] = vol / (vol.shift(1).rolling(30).mean() + 1e-9)
    out["vol_spike_5m"] = vol.rolling(5).mean() / (vol.rolling(60).mean() + 1e-9)
    out["bar_range"] = (df["high"] - df["low"]) / close

    out["dist"] = np.log(close / out["ref"])
    out["dist_z"] = out["dist"] / (out["rv_15"] * np.sqrt(15 - out["minute"] + 0.5) + 1e-9)
    hi = df["high"].groupby(window).cummax()
    lo = df["low"].groupby(window).cummin()
    out["window_pos"] = (close - lo) / (hi - lo + 1e-9)
    out["typical"] = typical
    out["close"] = close
    return out


def add_labels(feats: pd.DataFrame, label_mode: str) -> pd.DataFrame:
    """Label complete windows 1 (close >= reference) or 0; drop unusable rows."""
    column = "typical" if label_mode == "settlement" else "close"
    last = feats[feats["minute"] == 15]
    final = pd.Series(last[column].to_numpy(), index=pd.DatetimeIndex(last["window"]))
    data = feats[feats["minute"] <= MAX_DECISION_MINUTE].copy()
    data["final"] = final.reindex(pd.DatetimeIndex(data["window"])).to_numpy()
    data = data.dropna(subset=FEATURES + ["final", "ref"])
    data["label"] = (data["final"].round(2) >= data["ref"].round(2)).astype(int)
    return data


# ----------------------------------------------------------------- modeling
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrated(train: pd.DataFrame, rounds: int = 600) -> dict:
    """Fit LightGBM on the older 80% of windows; early-stop and calibrate later.

    The next 10% picks the tree count and the newest 10% fits Platt scaling.
    """
    windows = np.sort(train["window"].unique())
    a, b = int(len(windows) * 0.8), int(len(windows) * 0.9)
    fit = train[train["window"] < windows[a]]
    stop = train[(train["window"] > windows[a]) & (train["window"] < windows[b])]
    cal = train[train["window"] > windows[b]]      # one-window embargo at each cut

    booster = lgb.train(
        LGB_PARAMS, lgb.Dataset(fit[FEATURES], fit["label"]), rounds,
        valid_sets=[lgb.Dataset(stop[FEATURES], stop["label"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    raw = booster.predict(cal[FEATURES], raw_score=True)
    platt = LogisticRegression(C=1e6).fit(raw.reshape(-1, 1), cal["label"])
    return {
        "booster": booster.model_to_string(num_iteration=booster.best_iteration),
        "platt_a": float(platt.coef_[0, 0]),
        "platt_b": float(platt.intercept_[0]),
        "features": FEATURES,
    }


def predict(bundle: dict, frame: pd.DataFrame, booster=None) -> np.ndarray:
    """Calibrated probability that the window settles YES."""
    booster = booster or lgb.Booster(model_str=bundle["booster"])
    raw = booster.predict(frame[bundle["features"]], raw_score=True)
    return 1 / (1 + np.exp(-(bundle["platt_a"] * raw + bundle["platt_b"])))


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Simple distance-over-volatility model, used as a stand-in market price."""
    def x(d):
        z = d["dist_z"].clip(-6, 6)
        return np.column_stack([z, z * d["time_remaining"]])
    model = LogisticRegression(C=10).fit(x(train), train["label"])
    return model.predict_proba(x(test))[:, 1]


def walk_forward(data: pd.DataFrame, folds: int = 5) -> pd.DataFrame:
    """Expanding-window validation over the newest 50% of windows."""
    windows = np.sort(data["window"].unique())
    edges = np.linspace(len(windows) // 2, len(windows), folds + 1).astype(int)
    results = []
    for i in range(folds):
        start, end = edges[i], edges[i + 1]
        train = data[data["window"] < windows[start - 1]]        # embargo
        test = data[(data["window"] >= windows[start]) & (data["window"] <= windows[end - 1])]
        out = test[["window", "minute", "label"]].copy()
        out["prob"] = predict(fit_calibrated(train), test)
        out["mkt"] = baseline_predict(train, test)
        results.append(out)
        print(f"  fold {i + 1}: train={len(train):>7,} test={len(test):>6,} "
              f"logloss={log_loss(out['label'], out['prob'], labels=[0, 1]):.4f}")
    return pd.concat(results)


# ----------------------------------------------------------------- backtest
def backtest(oos: pd.DataFrame, fee_rate: float, bankroll: float = 1000.0) -> dict:
    """Maker-order simulation against a SYNTHETIC market (the baseline model).

    Quotes are a 2c spread around the baseline. A resting bid fills only when the
    synthetic price falls to it, which models adverse selection.
    """
    start_equity = equity = peak = day_start = bankroll
    day, halted_day, max_dd = None, None, 0.0
    orders, trades = 0, []

    for window, rows in oos.sort_values(["window", "minute"]).groupby("window", sort=True):
        if window.date() != day:
            day, day_start = window.date(), equity
        if halted_day == day:
            continue
        order = fill = None
        for r in rows.itertuples():
            if order:
                side, price, count = order
                mkt = r.mkt if side == "yes" else 1 - r.mkt
                if mkt <= price:
                    fill = order
                    break
                prob = r.prob if side == "yes" else 1 - r.prob
                if prob - price - fee_total(price, 1, fee_rate) < MIN_EDGE:
                    order = None
            if order is None and r.minute < MAX_DECISION_MINUTE:
                for side, prob, mkt in (("yes", r.prob, r.mkt), ("no", 1 - r.prob, 1 - r.mkt)):
                    price = math.floor(mkt * 100) / 100   # bid+1c of a mkt±1c book
                    if not 0.05 <= price <= 0.95:
                        continue
                    if prob - price - fee_total(price, 1, fee_rate) < MIN_EDGE:
                        continue
                    count = min(int(equity * kelly_fraction(prob, price) / price), 125)
                    if count >= 1:
                        order, orders = (side, price, count), orders + 1
                        break
        if not fill:
            continue
        side, price, count = fill
        won = (rows["label"].iloc[0] == 1) == (side == "yes")
        pnl = count * ((1 - price) if won else -price) - fee_total(price, count, fee_rate)
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, 1 - equity / peak)
        trades.append((won, price, pnl))
        if equity <= day_start * (1 - DAILY_LOSS_LIMIT):
            halted_day = day

    n = len(trades)
    return {
        "orders": orders, "fills": n,
        "win_rate": sum(t[0] for t in trades) / n if n else 0.0,
        "avg_price": sum(t[1] for t in trades) / n if n else 0.0,
        "pnl": equity - start_equity, "max_drawdown": max_dd,
    }


# --------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=60)
    parser.add_argument("--label", choices=["settlement", "candle"], default="settlement")
    args = parser.parse_args()

    print(f"Downloading {args.days:g} days of 1m candles from Coinbase...")
    candles = fetch_candles(args.days)
    data = add_labels(build_features(candles, args.label), args.label)
    print(f"{len(candles):,} candles, {data['window'].nunique():,} windows, "
          f"up-rate {data.groupby('window')['label'].first().mean():.3f}")

    print("Walk-forward validation:")
    oos = walk_forward(data)
    y = oos["label"]
    print("\nOut-of-sample          model    baseline")
    print(f"  accuracy           {accuracy_score(y, oos['prob'] >= .5):.4f}    "
          f"{accuracy_score(y, oos['mkt'] >= .5):.4f}")
    print(f"  log-loss           {log_loss(y, oos['prob']):.4f}    {log_loss(y, oos['mkt']):.4f}")
    print(f"  Brier              {brier_score_loss(y, oos['prob']):.4f}    "
          f"{brier_score_loss(y, oos['mkt']):.4f}")
    print("\n  by minute elapsed (accuracy):")
    for minute, g in oos.groupby("minute"):
        print(f"    {minute:>2}: {accuracy_score(g['label'], g['prob'] >= .5):.3f}")

    print("\nSIMULATED backtest, $1,000 start. Market prices are SYNTHETIC, not Kalshi history.")
    for name, rate in (("maker fee $0", 0.0), ("maker fee 0.0175", MAKER_RATE),
                       ("stress: taker 0.07", TAKER_RATE)):
        s = backtest(oos, rate)
        print(f"  {name:<20} orders={s['orders']:<5} fills={s['fills']:<5} "
              f"win={s['win_rate']:.3f} avg_px={s['avg_price']:.3f} "
              f"pnl=${s['pnl']:+.2f} max_dd={s['max_drawdown']:.1%}")

    print("\nFitting final model...")
    bundle = fit_calibrated(data)
    bundle.update(label_mode=args.label, trained_until=str(candles.index[-1]))
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()