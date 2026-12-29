import argparse
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from train_model import fetch_candles, regular_grid, build_features, FEATURES

HOURLY_FEATURES = list(FEATURES) + ["dist_strike_pct", "mins_left_norm", "z_score_hourly"]

def build_hourly_dataset(df: pd.DataFrame) -> pd.DataFrame:
    feat_df = build_features(regular_grid(df)).copy()
    feat_df["ts"] = pd.to_datetime(feat_df.index, utc=True); feat_df["timestamp"] = feat_df["ts"].astype("int64") // 10**9
    feat_df["hour_bucket"] = feat_df["ts"].dt.floor("1h")
    hour_close = feat_df.groupby("hour_bucket")["close"].last().rename("hour_settle")
    feat_df = feat_df.merge(hour_close, on="hour_bucket", how="inner")
    feat_df["mins_left"] = 60 - feat_df["ts"].dt.minute
    sub = feat_df[(feat_df["mins_left"] >= 8) & (feat_df["mins_left"] <= 48)].dropna(subset=FEATURES).copy()

    rows = []
    offsets = [-0.005, -0.003, -0.0015, 0.0, 0.0015, 0.003, 0.005]
    for off in offsets:
        part = sub.copy()
        strike = part["close"] * (1.0 + off)
        part["dist_strike_pct"] = (part["close"] - strike) / part["close"]
        part["mins_left_norm"] = part["mins_left"] / 60.0
        vol_est = np.maximum(part["rv_15"] * np.sqrt(part["mins_left"] / 15.0), 1e-4)
        part["z_score_hourly"] = part["dist_strike_pct"] / vol_est
        part["target"] = (part["hour_settle"] > strike).astype(int)
        rows.append(part)

    out = pd.concat(rows, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--out", default="btc_hourly_model.joblib")
    args = ap.parse_args()

    print(f"Downloading {args.days:g} days of 1m BTC candles for hourly model...")
    raw = fetch_candles(days=args.days)
    ds = build_hourly_dataset(raw)
    print(f"Built {len(ds):,} hourly strike training samples.")

    n = len(ds)
    tr_end = int(n * 0.70)
    va_end = int(n * 0.85)
    train_df, val_df, test_df = ds.iloc[:tr_end], ds.iloc[tr_end:va_end], ds.iloc[va_end:]

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": 42,
    }
    dtrain = lgb.Dataset(train_df[HOURLY_FEATURES], label=train_df["target"])
    dval = lgb.Dataset(val_df[HOURLY_FEATURES], label=val_df["target"], reference=dtrain)
    booster = lgb.train(params, dtrain, num_boost_round=600, valid_sets=[dval], callbacks=[lgb.early_stopping(40, verbose=False)])

    val_raw = booster.predict(val_df[HOURLY_FEATURES], raw_score=True).reshape(-1, 1)
    platt = LogisticRegression()
    platt.fit(val_raw, val_df["target"])

    test_raw = booster.predict(test_df[HOURLY_FEATURES], raw_score=True)
    test_prob = 1.0 / (1.0 + np.exp(-(float(platt.coef_[0][0]) * test_raw + float(platt.intercept_[0]))))
    brier = float(np.mean((test_prob - test_df["target"]) ** 2))
    acc = float(np.mean((test_prob >= 0.5) == test_df["target"]))
    print(f"Out-of-sample Test Accuracy: {acc:.2%} | Brier Score: {brier:.4f}")

    bundle = {
        "booster": booster.model_to_string(),
        "platt_a": float(platt.coef_[0][0]),
        "platt_b": float(platt.intercept_[0]),
        "features": HOURLY_FEATURES,
        "trained_until": str(pd.to_datetime(ds["timestamp"].max(), unit="s", utc=True)),
    }
    joblib.dump(bundle, args.out)
    print(f"Saved {args.out}!")

if __name__ == "__main__":
    main()
