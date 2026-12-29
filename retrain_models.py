import shutil
import subprocess
import sys
from pathlib import Path
import joblib
import numpy as np
import lightgbm as lgb
from train_model import fetch_candles, regular_grid, build_features, add_labels, FEATURES
from train_hourly_model import build_hourly_dataset, HOURLY_FEATURES

def eval_brier_15m(bundle_path: Path, test_df) -> float:
    b = joblib.load(bundle_path)
    booster = lgb.Booster(model_str=b["booster"])
    raw = booster.predict(test_df[b["features"]], raw_score=True)
    prob = 1.0 / (1.0 + np.exp(-(b["platt_a"] * raw + b["platt_b"])))
    return float(np.mean((prob - test_df["target"]) ** 2))

def eval_brier_hourly(bundle_path: Path, test_df) -> float:
    b = joblib.load(bundle_path)
    booster = lgb.Booster(model_str=b["booster"])
    raw = booster.predict(test_df[b["features"]], raw_score=True)
    prob = 1.0 / (1.0 + np.exp(-(b["platt_a"] * raw + b["platt_b"])))
    return float(np.mean((prob - test_df["target"]) ** 2))

def main():
    print("Fetching fresh 30-day BTC candles for validation...")
    raw = fetch_candles(days=30.0)

    # 1. Evaluate & retrain 15m model
    feats_15 = add_labels(build_features(regular_grid(raw)), label_mode="settlement").dropna(subset=FEATURES + ["target"])
    test_15 = feats_15.iloc[int(len(feats_15) * 0.85):]
    cur_15 = Path("btc15m_model.joblib")
    tmp_15 = Path("btc15m_model.cand.joblib")
    old_brier_15 = eval_brier_15m(cur_15, test_15) if cur_15.exists() else 1.0

    subprocess.run([sys.executable, "train_model.py", "--days", "30", "--out", str(tmp_15)], check=True)
    new_brier_15 = eval_brier_15m(tmp_15, test_15)
    print(f"[15M] Old Brier: {old_brier_15:.4f} -> New Brier: {new_brier_15:.4f}")
    if new_brier_15 <= old_brier_15 + 0.005:
        shutil.move(str(tmp_15), str(cur_15))
        print("[15M] Promoted updated btc15m_model.joblib!")
    else:
        tmp_15.unlink(missing_ok=True)
        print("[15M] Kept existing model (candidate did not improve calibration).")

    # 2. Evaluate & retrain Hourly model
    ds_hr = build_hourly_dataset(raw)
    test_hr = ds_hr.iloc[int(len(ds_hr) * 0.85):]
    cur_hr = Path("btc_hourly_model.joblib")
    tmp_hr = Path("btc_hourly_model.cand.joblib")
    old_brier_hr = eval_brier_hourly(cur_hr, test_hr) if cur_hr.exists() else 1.0

    subprocess.run([sys.executable, "train_hourly_model.py", "--days", "30", "--out", str(tmp_hr)], check=True)
    new_brier_hr = eval_brier_hourly(tmp_hr, test_hr)
    print(f"[HOURLY] Old Brier: {old_brier_hr:.4f} -> New Brier: {new_brier_hr:.4f}")
    if new_brier_hr <= old_brier_hr + 0.005:
        shutil.move(str(tmp_hr), str(cur_hr))
        print("[HOURLY] Promoted updated btc_hourly_model.joblib!")
    else:
        tmp_hr.unlink(missing_ok=True)
        print("[HOURLY] Kept existing model (candidate did not improve calibration).")

if __name__ == "__main__":
    main()
