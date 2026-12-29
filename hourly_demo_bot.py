import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import lightgbm as lgb
from dotenv import load_dotenv
from live_bot import Bot
from train_model import fetch_candles, regular_grid, build_features, FEATURES, kelly_fraction, fee_total

load_dotenv(".env", override=True)
MIN_EDGE = 0.025
MIN_PROB = 0.62

MODEL_PATH = "btc_hourly_model.joblib"
LOG_FILE = Path("trades_log_hourly.csv")
STATE_FILE = Path("bot_state_hourly-demo.json")
MIN_EDGE = 0.025
MIN_PROB = 0.50
FEE_RATE = 0.07

def log_row(event, ticker="", side="", prob="", bid="", ask="", price="", count="", ev="", eq="", note=""):
    exists = LOG_FILE.exists()
    with LOG_FILE.open("a", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["ts", "mode", "event", "ticker", "side", "prob", "bid", "ask", "price", "count", "ev", "equity", "note"])
        w.writerow([datetime.now(timezone.utc).isoformat(), "hourly-demo", event, ticker, side, prob, bid, ask, price, count, ev, eq, note])

def adaptive_min_edge(csv_path, base_edge=MIN_EDGE):
    try:
        rows = [r.split(",") for r in Path(csv_path).read_text().splitlines() if ",SETTLED," in r]
        if len(rows) >= 2 and float(rows[-1][10]) < 0 and float(rows[-2][10]) < 0:
            return base_edge + 0.02
    except Exception:
        pass
    return base_edge

def main():
    bundle = joblib.load(MODEL_PATH)
    booster = lgb.Booster(model_str=bundle["booster"])
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"traded": []}
    api = Bot().api
    streak = (None, None, 0)
    log_row("START", note=f"loaded {MODEL_PATH}")

    while True:
        try:
            now = time.time()
            dt_now = datetime.fromtimestamp(now, tz=timezone.utc)
            mins_left = 60 - dt_now.minute - (dt_now.second / 60.0)

            bal_data = api.request("GET", "/portfolio/balance")
            equity = float(bal_data.get("balance", 0)) / 100.0

            if not (8.0 <= mins_left <= 52.0):
                log_row("SKIP", eq=round(equity, 2), note=f"hourly timing ({mins_left:.1f}m left)")
                time.sleep(60)
                continue

            evs = api.request("GET", "/events", params={"series_ticker": "KXBTCD", "status": "open", "limit": 5}).get("events", [])
            if not evs:
                log_row("SKIP", eq=round(equity, 2), note="no open KXBTCD event")
                time.sleep(60)
                continue

            ev_ticker = evs[0]["event_ticker"]
            if ev_ticker in state["traded"]:
                log_row("SKIP", ticker=ev_ticker, eq=round(equity, 2), note="already traded this hour")
                time.sleep(60)
                continue

            mkts = api.request("GET", "/markets", params={"event_ticker": ev_ticker, "limit": 200}).get("markets", [])
            candles = fetch_candles(days=0.25)
            feat_df = build_features(regular_grid(candles)).dropna(subset=FEATURES)
            if feat_df.empty:
                time.sleep(60)
                continue

            latest = feat_df.iloc[[-1]].copy()
            spot = float(latest["close"].iloc[0])
            vol_est = max(float(latest["rv_15"].iloc[0]) * math.sqrt(mins_left / 15.0), 1e-4)
            best = None

            for m in mkts:
                strike = m.get("floor_strike")
                if not strike:
                    continue
                yb = float(m.get("yes_bid_dollars") or 0)
                ya = float(m.get("yes_ask_dollars") or 1)
                nb = float(m.get("no_bid_dollars") or 0)
                na = float(m.get("no_ask_dollars") or 1)
                if not (0.15 <= ya <= 0.85 or 0.15 <= na <= 0.85):
                    continue

                row = latest.copy()
                dist = (spot - float(strike)) / spot
                row["dist_strike_pct"] = dist
                row["mins_left_norm"] = mins_left / 60.0
                row["z_score_hourly"] = dist / vol_est

                raw = float(booster.predict(row[bundle["features"]], raw_score=True)[0])
                p_yes = 1.0 / (1.0 + math.exp(-(bundle["platt_a"] * raw + bundle["platt_b"])))
                p_no = 1.0 - p_yes

                for side, p, bid, ask in [("yes", p_yes, yb, ya), ("no", p_no, nb, na)]:
                    if ask < 0.30 or ask > 0.75 or (ask - bid) > 0.04:
                        continue
                    ev = p - ask - fee_total(ask, 1, FEE_RATE)
                    if ev >= adaptive_min_edge(LOG_FILE) and p >= MIN_PROB:
                        if best is None or ev > best[0]:
                            best = (ev, m["ticker"], side, p, bid, ask)

            if not best:
                streak = (None, None, 0)
                log_row("SKIP", ticker=ev_ticker, eq=round(equity, 2), note="no hourly strike >= 2.5% EV")
                time.sleep(60)
                continue

            ev, tkr, side, p, bid, ask = best
            prev_t, prev_s, prev_n = streak
            cnt_streak = (prev_n + 1) if (prev_t == tkr and prev_s == side) else 1
            streak = (tkr, side, cnt_streak)

            if cnt_streak < 2:
                log_row("SKIP", ticker=tkr, side=side, prob=round(p, 4), bid=bid, ask=ask, ev=round(ev, 4), eq=round(equity, 2), note=f"confirming {side} ({cnt_streak}/2)")
                time.sleep(60)
                continue

            budget = min(equity * 0.25, equity * kelly_fraction(p, ask))
            count = max(1, math.floor(budget / (ask + fee_total(ask, 1, FEE_RATE))))
            import uuid
            yes_price = ask if side == "yes" else 1.0 - ask
            payload = {
                "ticker": tkr,
                "client_order_id": str(uuid.uuid4()),
                "side": "bid" if side == "yes" else "ask",
                "count": f"{count:.2f}",
                "price": f"{yes_price:.4f}",
                "time_in_force": "good_till_canceled",
                "post_only": False,
                "cancel_order_on_pause": True,
                "self_trade_prevention_type": "taker_at_cross",
            }
            api.request("POST", "/portfolio/events/orders", body=payload)
            state["traded"].append(ev_ticker)
            STATE_FILE.write_text(json.dumps(state, indent=2))
            log_row("ORDER", ticker=tkr, side=side, prob=round(p, 4), bid=bid, ask=ask, price=ask, count=count, ev=round(ev, 4), eq=round(equity, 2), note="hourly demo order")
        except Exception as e:
            log_row("ERROR", note=str(e)[:120])
        check_settlements(api, state, equity)
        time.sleep(60)

def check_settlements(api, state, equity):
    seen = set(state.get("settled_tickers", []))
    try:
        res = api.request("GET", "/portfolio/settlements", params={"limit": 20})
        for s in res.get("settlements", []):
            tk = s.get("ticker", "")
            if not tk.startswith("KXBTCD-") or tk in seen:
                continue
            yc, nc = int(s.get("yes_count", 0)), int(s.get("no_count", 0))
            side = "yes" if yc > 0 else "no"
            cnt = yc if yc > 0 else nc
            cost = (s.get("yes_total_cost", 0) if yc > 0 else s.get("no_total_cost", 0)) / 100.0
            rev = s.get("revenue", 0) / 100.0
            pnl = round(rev - cost, 2)
            px = round(cost / cnt, 4) if cnt else 0
            log_row("SETTLED", ticker=tk, side=side, price=px, count=cnt, pnl=pnl, equity=round(equity, 2), note=f"result={s.get('market_result', '')}")
            seen.add(tk)
        state["settled_tickers"] = list(seen)[-100:]
        STATE_FILE.write_text(json.dumps(state, indent=2))
    except Exception:
        pass

if __name__ == "__main__":
    main()
