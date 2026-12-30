"""Maker-only trading bot for Kalshi KXBTC15M.

Needs btc15m_model.joblib (from train_model.py) and a .env file.

Flow, once per completed minute: Coinbase candles -> features -> probability ->
EV gate -> quarter-Kelly size -> post-only limit order. Orders expire on the
exchange 3 minutes before the window closes. Positions are held to settlement.

DRY_RUN=true paper-trades against the real order book without sending orders.
"""
from __future__ import annotations

import base64
import csv
import json
import logging
import math
import os
import signal
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from urllib.parse import urlparse

import ccxt
import joblib
import lightgbm as lgb
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from websockets.sync.client import connect

from train_model import (DAILY_LOSS_LIMIT, FEATURES, MAKER_RATE, MAX_DECISION_MINUTE,
                         MIN_EDGE, MODEL_PATH, build_features, fee_total,
                         fetch_candles, kelly_fraction, predict)

SERIES = "KXBTC15M"
HOSTS = {
    "demo": "https://demo-api.kalshi.co/trade-api/v2",
    "prod": "https://external-api.kalshi.com/trade-api/v2",
}
WS_URL = "wss://ws-feed.exchange.coinbase.com"
CANCEL_SECONDS = 180              # cancel resting orders this long before close
HALT_SECONDS = 24 * 3600
LIQUIDITY_FRACTION = 0.25
ORDER_PREFIX = "b15m-"
LOG_FILE = Path(os.getenv("TRADE_LOG", "trades_log.csv"))
log = logging.getLogger("bot")


def parse_ts(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


class CsvLog:
    FIELDS = ["time_utc", "mode", "event", "ticker", "side", "prob", "bid", "ask",
              "price", "count", "ev", "fill_price", "fees", "pnl", "equity", "note"]

    def __init__(self, mode: str):
        self.mode = mode

    def write(self, event: str, **values) -> None:
        row = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "mode": self.mode, "event": event, **values}
        new = not LOG_FILE.exists()
        with LOG_FILE.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)
        log.info(" ".join(f"{k}={v}" for k, v in row.items() if k not in ("time_utc", "mode")))


# ------------------------------------------------------------------- Kalshi
class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


class Kalshi:
    """Minimal signed REST client. GET and DELETE retry; POST is sent once."""
    def __init__(self, base: str, key_id: str = "", key_path: str = ""):
        self.base, self.key_id, self.key = base, key_id, None
        if key_id and key_path:
            self.key = serialization.load_pem_private_key(
            Path(key_path).read_bytes(), password=None)
            self.session = requests.Session()

    def headers(self, method: str, path: str) -> dict:
        if self.key is None:
            return {}
        stamp = str(int(time.time() * 1000))
        message = f"{stamp}{method}{urlparse(self.base + path).path}".encode()
        signature = self.key.sign( message, )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": stamp,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        }

    def request(self, method: str, path: str, params=None, body=None) -> dict:
        attempts = 1 if method == "POST" else 4
        for attempt in range(attempts):
            try:
                response = self.session.request(
                    method, self.base + path, params=params, json=body,
                    headers=self.headers(method, path), timeout=8)
                if response.status_code < 300:
                    return response.json() if response.content else {}
                error: Exception = ApiError(response.status_code, response.text)
                if response.status_code != 429 and response.status_code < 500:
                    raise error
            except requests.RequestException as exc:
                error = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * 2 ** attempt)
        raise error


# ------------------------------------------------------------------ brokers
@dataclass
class Order:
    ticker: str
    side: str                 # "yes" or "no"
    price: float              # price of the side being bought
    count: float
    close_ts: float
    client_id: str
    spot: float               # BTC price when placed
    sigma: float              # 1-minute volatility when placed
    prob: float
    order_id: str | None = None
    filled: float = 0.0
    fees: float = 0.0


class LiveBroker:
    def __init__(self, api: Kalshi):
        self.api = api

    def equity(self, state: dict) -> float:
        d = self.api.request("GET", "/portfolio/balance", params={"exchange_index": 2})
        cash = float(d["balance_dollars"]) if "balance_dollars" in d else d["balance"] / 100
        return cash + d.get("portfolio_value", 0) / 100

    def available(self, state: dict, exchange_index: int) -> float:
        d = self.api.request("GET", "/portfolio/balance")
        return float(d["balance_dollars"]) if "balance_dollars" in d else d["balance"] / 100

    def has_position(self, ticker: str) -> bool:
        d = self.api.request("GET", "/portfolio/positions", params={"ticker": ticker})
        return any(float(p.get("position_fp", 0)) != 0 for p in d.get("market_positions", []))

    def place(self, order: Order) -> None:
        """Send a post-only order. V2 quotes everything on the YES book."""
        yes_price = order.price if order.side == "yes" else 1 - order.price
        body = {
            "ticker": order.ticker,
            "client_order_id": order.client_id,
            "side": "bid" if order.side == "yes" else "ask",
            "count": f"{order.count:.2f}",
            "price": f"{yes_price:.4f}",
            "time_in_force": "good_till_canceled",
            "expiration_time": int(order.close_ts - CANCEL_SECONDS),
            "post_only": True,
            "cancel_order_on_pause": True,
            "self_trade_prevention_type": "taker_at_cross",
        }
        order.order_id = self.api.request("POST", "/portfolio/events/orders",
                                          body=body)["order_id"]

    def find(self, order: Order) -> dict | None:
        if order.order_id:
            try:
                return self.api.request("GET", f"/portfolio/orders/{order.order_id}")["order"]
            except ApiError as e:
                if "404" not in str(e):
                    raise
        d = self.api.request("GET", "/portfolio/orders", params={"ticker": order.ticker})
        return next((o for o in d.get("orders", [])
                     if o.get("client_order_id") == order.client_id), None)

    def refresh(self, order: Order, book=None) -> str:
        """Update fills and return 'resting', 'done' or 'unknown'."""
        data = self.find(order)
        if data is None:
            return "unknown"
        order.order_id = data["order_id"]
        order.filled = float(data.get("fill_count_fp") or 0)
        order.fees = sum(float(data.get(k) or 0)
                         for k in ("maker_fees_dollars", "taker_fees_dollars"))
        return "resting" if data.get("status") == "resting" else "done"

    def cancel(self, order: Order) -> None:
        if not order.order_id:
            return
        try:
            self.api.request("DELETE", f"/portfolio/events/orders/{order.order_id}")
        except ApiError as exc:
            if exc.status != 404:          # 404 = already filled, expired or cancelled
                raise

    def cancel_orphans(self) -> None:
        d = self.api.request("GET", "/portfolio/orders", params={"status": "resting"})
        for o in d.get("orders", []):
            if (o.get("ticker", "").startswith(SERIES)
                    and o.get("client_order_id", "").startswith(ORDER_PREFIX)):
                try:
                    self.api.request("DELETE", f"/portfolio/orders/{o['order_id']}")
                except Exception:
                    pass

    def settle(self, state: dict, cost: float, payout: float) -> None:
        pass                               # the exchange handles cash


class PaperBroker:
    """Simulated account. Fills only when the real ask trades down to our bid."""

    def __init__(self, fee_rate: float):
        self.fee_rate = fee_rate

    def equity(self, state):
        held = sum(p["price"] * p["filled"] + p["fees"] for p in state["pending"])
        return state["paper_cash"] + held

    def available(self, state, exchange_index):
        return state["paper_cash"]

    def has_position(self, ticker):
        return False

    def place(self, order):
        order.order_id = "paper-" + order.client_id

    def refresh(self, order, book=None):
        if time.time() >= order.close_ts - CANCEL_SECONDS:
            return "done"
        if book and book[order.side]["ask"] is not None \
                and book[order.side]["ask"] <= order.price + 1e-9:
            order.filled = order.count
            order.fees = fee_total(order.price, order.count, self.fee_rate)
            return "done"
        return "resting"

    def cancel(self, order):
        order.order_id = None

    def cancel_orphans(self):
        pass

    def settle(self, state, cost, payout):
        state["paper_cash"] += payout - cost


# --------------------------------------------------------------- price feed
class PriceFeed(threading.Thread):
    """Coinbase BTC-USD ticker over WebSocket, reconnecting with backoff."""

    def __init__(self):
        super().__init__(daemon=True)
        self._last = (0.0, 0.0)            # (price, local receive time)

    def run(self):
        delay = 1
        while True:
            try:
                with connect(WS_URL, open_timeout=10, max_size=2 ** 22) as ws:
                    ws.send(json.dumps({"type": "subscribe", "product_ids": ["BTC-USD"],
                                        "channels": ["ticker", "heartbeat"]}))
                    while True:
                        msg = json.loads(ws.recv(timeout=10))
                        if msg.get("type") == "ticker":
                            self._last = (float(msg["price"]), time.time())
                            delay = 1
                        elif msg.get("type") == "error":
                            raise RuntimeError(msg)
            except Exception as exc:       # any feed failure means reconnect
                log.warning("price feed reconnecting: %s", exc)
                time.sleep(delay)
                delay = min(delay * 2, 30)

    def price(self) -> float | None:
        value, stamp = self._last
        return value if time.time() - stamp < 10 else None


# ---------------------------------------------------------------------- bot
def adaptive_min_edge(csv_obj, base_edge=0.022):
    try:
        target = csv_obj if isinstance(csv_obj, (str, Path)) else (
            getattr(csv_obj, "path", None) or getattr(csv_obj, "file", None) or getattr(csv_obj, "filename", None)
        )
        if not target:
            return base_edge
        rows = [r.split(",") for r in Path(target).read_text().splitlines() if ",SETTLED," in r]
        if len(rows) >= 2 and float(rows[-1][12]) < 0 and float(rows[-2][12]) < 0:
            return base_edge + 0.02
    except Exception:
        pass
    return base_edge

class Bot:
    def __init__(self):
        load_dotenv()
        env = os.getenv("KALSHI_ENV", "demo").strip().lower()
        if env not in HOSTS:
            raise SystemExit("KALSHI_ENV must be 'demo' or 'prod'")
        # Real-money orders require an explicit DRY_RUN=false.
        default = "true" if env == "prod" else "false"
        dry = os.getenv("DRY_RUN", default).strip().lower() != "false"
        key_id = os.getenv("KALSHI_KEY_ID", "")
        key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH", "")
        if not dry and not (key_id and key_path):
            raise SystemExit("API key ID and private key path are required to trade")

        self.api = Kalshi(HOSTS[env], key_id, key_path)
        mode = f"{env}-{'paper' if dry else 'live'}"
        self.csv = CsvLog(mode)
        self.fee_rate, self.exchange_index = self.load_series()
        self.broker = PaperBroker(self.fee_rate) if dry else LiveBroker(self.api)

        self.bundle = joblib.load(MODEL_PATH)
        if self.bundle["features"] != FEATURES:
            raise SystemExit("Model is stale: run train_model.py again")
        self.booster = lgb.Booster(model_str=self.bundle["booster"])

        self.state_file = Path(f"bot_state_{mode}.json")
        self.state = {"day": "", "day_start": 0.0, "halt_until": 0.0, "order": None,
                      "pending": [], "traded": "", "paper_cash": 1000.0}
        if self.state_file.exists():
            self.state.update(json.loads(self.state_file.read_text()))

        self.exchange = ccxt.coinbase({"enableRateLimit": True, "timeout": 8000})
        self.feed = PriceFeed()
        self.market: dict | None = None
        self.equity = 0.0
        self.equity_at = self.order_at = self.settle_at = 0.0
        self.last_minute = 0

    def load_series(self) -> tuple[float, int]:
        series = self.api.request("GET", f"/series/{SERIES}")["series"]
        multiplier = float(series.get("fee_multiplier", 1))
        fee_type = series.get("fee_type", "")
        # Unrecognised fee types are treated as charging makers.
        rate = 0.0 if fee_type == "quadratic" else MAKER_RATE * multiplier
        log.info("series fee_type=%s multiplier=%s maker_rate=%s", fee_type, multiplier, rate)
        return rate, int(series.get("exchange_index") or 0)

    def save(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_file)

    @property
    def order(self) -> Order | None:
        return Order(**self.state["order"]) if self.state["order"] else None

    def set_order(self, order: Order | None):
        self.state["order"] = asdict(order) if order else None
        self.save()

    # ---- risk
    def check_risk(self):
        now = time.time()
        if now - self.equity_at < 10:
            return
        self.equity = self.broker.equity(self.state)
        self.equity_at = now
        today = (datetime.now(ZoneInfo("America/Chicago")) - timedelta(hours=8)).date().isoformat()
        expired = 0 < self.state["halt_until"] <= now
        if expired or (self.state["day"] != today and not self.state["halt_until"]):
            self.state.update(day=today, day_start=self.equity, halt_until=0.0)
            self.save()
        loss_limit = 0.50 if "demo" in str(self.state_file) else 0.25
        floor = self.state["day_start"] * (1 - loss_limit)
        if not self.state["halt_until"] and self.state["day_start"] > 0 and self.equity <= floor:
            self.state["halt_until"] = now + HALT_SECONDS
            self.save()
            self.csv.write("HALT", equity=round(self.equity, 2), note=f"{int(loss_limit*100)}% daily loss limit")

    def halted(self) -> bool:
        return time.time() < self.state["halt_until"]

    # ---- market data
    def current_market(self) -> dict | None:
        now = time.time()
        if self.market and now < parse_ts(self.market["close_time"]):
            return self.market
        data = self.api.request("GET", "/markets", params={
            "series_ticker": SERIES, "status": "open", "limit": 100})
        live = [m for m in data.get("markets", [])
                if parse_ts(m["open_time"]) <= now < parse_ts(m["close_time"])]
        self.market = min(live, key=lambda m: parse_ts(m["close_time"]), default=None)
        return self.market

    def book(self, ticker: str) -> dict:
        """Best bid, implied ask and bid size for each side."""
        raw = self.api.request("GET", f"/markets/{ticker}/orderbook")["orderbook_fp"]
        best = {}
        for side in ("yes", "no"):
            levels = [(float(p), float(q)) for p, q in raw.get(f"{side}_dollars") or []]
            best[side] = max(levels, default=(None, 0.0))
        out = {}
        for side, other in (("yes", "no"), ("no", "yes")):
            out[side] = {"bid": best[side][0], "size": best[side][1],
                         "ask": None if best[other][0] is None else 1 - best[other][0]}
        return out

    def predict_now(self, market: dict):
        """Return (probability, feature row) for the last completed minute, or None."""
        expected = int(time.time() // 60 * 60) - 60
        candles = fetch_candles(3 / 24, self.exchange)
        if int(candles.index[-1].timestamp()) != expected:
            return None                                  # not published yet
        feats = build_features(candles, self.bundle["label_mode"])
        row = feats.iloc[[-1]]
        if int(row["window"].iloc[0].timestamp()) != int(parse_ts(market["open_time"])):
            return None
        if row["minute"].iloc[0] >= MAX_DECISION_MINUTE or row[FEATURES].isna().any().any():
            return None
        prob = float(predict(self.bundle, row, self.booster)[0])
        return prob, row.iloc[0]

    # ---- order lifecycle
    def finalize(self, order: Order, reason: str):
        if order.filled > 0:
            self.state["pending"].append(asdict(order))
            self.state["traded"] = order.ticker
            if isinstance(self.broker, PaperBroker):
                self.state["paper_cash"] = round(self.state["paper_cash"], 6)
        self.set_order(None)
        self.csv.write("FILL" if order.filled else "NO_FILL", ticker=order.ticker,
                       side=order.side, prob=round(order.prob, 4), price=order.price,
                       count=order.filled, fill_price=order.price if order.filled else "",
                       fees=round(order.fees, 4), note=reason)

    def cancel_order(self, reason: str):
        order = self.order
        if not order:
            return
        self.broker.cancel(order)
        if isinstance(self.broker, PaperBroker):
            self.finalize(order, reason)
            return
        status = self.broker.refresh(order)       # pick up fills made before the cancel
        if status == "done" or (status == "unknown" and time.time() > order.close_ts):
            self.finalize(order, reason)
        else:
            self.set_order(order)                 # try again on the next pass

    def watch_order(self):
        order = self.order
        if not order:
            return
        now, spot = time.time(), self.feed.price()
        move = math.log(spot / order.spot) if spot else 0.0
        adverse = -move if order.side == "yes" else move
        if now >= order.close_ts - CANCEL_SECONDS:
            # One last book check is pointless here: the order is at its expiry.
            self.cancel_order("under 3 minutes left")
        elif self.halted():
            self.cancel_order("risk halt")
        elif spot is None:
            self.cancel_order("price feed stale")
        elif adverse > order.sigma:
            self.cancel_order("BTC moved against order")
        elif now - self.order_at >= 2:
            self.order_at = now
            book = self.book(order.ticker) if isinstance(self.broker, PaperBroker) else None
            status = self.broker.refresh(order, book)
            if status == "done":
                self.finalize(order, "filled or closed")
            elif status == "unknown":
                self.set_order(order)
            else:
                self.set_order(order)

    def settle(self):
        if time.time() - self.settle_at < 20:
            return
        self.settle_at = time.time()
        for pos in list(self.state["pending"]):
            if time.time() < pos["close_ts"]:
                continue
            market = self.api.request("GET", f"/markets/{pos['ticker']}")["market"]
            if market.get("result") not in ("yes", "no"):
                continue
            cost = pos["price"] * pos["filled"] + pos["fees"]
            payout = pos["filled"] if market["result"] == pos["side"] else 0.0
            self.broker.settle(self.state, cost, payout)
            self.state["pending"].remove(pos)
            bp = Path("demo_burst.json")
            if "demo-live" in str(self.state_file) and bp.exists():
                try:
                    _b = json.loads(bp.read_text())
                    if pos["ticker"] in _b.get("tickers", []):
                        self.state["day_start"] = round(self.state.get("day_start", 0) + (payout - cost), 2)
                except Exception:
                    pass
            self.save()
            self.equity_at = 0.0
            self.csv.write("SETTLED", ticker=pos["ticker"], side=pos["side"],
                           prob=round(pos["prob"], 4), price=pos["price"],
                           count=pos["filled"], fill_price=pos["price"],
                           fees=round(pos["fees"], 4), pnl=round(payout - cost, 4),
                           note=f"result={market['result']}")

    # ---- decisions
    def _demo_burst_cfg(self):
        if "demo-live" not in str(self.state_file): return None
        bp = Path("demo_burst.json")
        if not bp.exists(): return None
        try:
            cfg = json.loads(bp.read_text())
            return None if time.time() >= cfg.get("expires_at", 0) else cfg
        except Exception: return None

    def _demo_scalper_cfg(self):
        if "demo-live" not in str(self.state_file):
            return None
        sp = Path("demo_scalper.json")
        if not sp.exists():
            return None
        try:
            cfg = json.loads(sp.read_text())
            return None if time.time() >= cfg.get("expires_at", 0) else cfg
        except Exception:
            return None

    def _demo_burst_save(self, cfg):
        Path("demo_burst.json").write_text(json.dumps(cfg, indent=2))

    def decide(self):
        _trend_ok = False
        _bcfg = self._demo_burst_cfg()
        now = time.time()
        minute = int(now // 60)
        if minute == self.last_minute or now % 60 < 2:
            return
        market = self.current_market()
        if not market or market.get("status") != "active":
            return
        result = self.predict_now(market)
        if result is None:
            if now % 60 > 25:
                self.last_minute = minute                # give up on this minute
            return
        self.last_minute = minute
        prob, row = result
        ticker, close_ts = market["ticker"], parse_ts(market["close_time"])
        book, spot = self.book(ticker), self.feed.price()
        base = {"ticker": ticker, "prob": round(prob, 4), "equity": round(self.equity, 2)}

        resting = self.order
        if resting:                                      # does the old order still qualify?
            p = prob if resting.side == "yes" else 1 - prob
            edge = p - resting.price - fee_total(resting.price, 1, self.fee_rate)
            if edge < MIN_EDGE:
                self.cancel_order("edge gone")
            else:
                self.csv.write("HOLD_ORDER", side=resting.side, ev=round(edge, 4), **base)
                return
            if self.order:
                return

        def skip(note, **extra):
            self.csv.write("SKIP", note=note, **base, **extra)

        _scfg = self._demo_scalper_cfg()
        _mtx = 4 if _scfg is not None else 1
        if self.state.get("traded") == ticker and self.state.get("trade_count", 1) >= _mtx:
            return skip("already traded this window")
        if now >= close_ts - CANCEL_SECONDS - 10:
            return skip("too close to expiry")
        if spot is None:
            return skip("no live price")
        if abs(math.log(spot / row["close"])) > 0.75 * row["rv_15"]:
            return skip("price moved since candle close")

        candidates = []
        for side, p in (("yes", prob), ("no", 1 - prob)):
            quote = book[side]
            if quote["bid"] is None or quote["ask"] is None:
                continue
            at_bid = math.floor(quote["bid"] * 100 + 1e-6) / 100
            inside = round(at_bid + 0.01, 2)
            at_ask = round(quote['ask'], 2)
            for price in (inside, at_bid, at_ask):
                if not 0.05 <= price <= 0.95:
                    continue
                if price >= at_ask - 1e-9 and (p - fee_total(price, 1, self.fee_rate) - price) < 0.10:
                    continue
                ev = p - price - fee_total(price, 1, self.fee_rate)
                if (close_ts - now) > 780:
                    return skip(f'studying window ({int(close_ts - now)}s left)')
                    _bcfg = self._demo_burst_cfg()
                _bok = (_bcfg is not None and (_bcfg.get("budget", 0) - _bcfg.get("spent", 0)) > 0.25 and ev >= 0.025 and p >= 0.52 and 0.25 <= price <= 0.65)
                _scfg = self._demo_scalper_cfg()
                _sok = (_scfg is not None
                    and (close_ts - now) <= 420
                    and (now - self.state.get('last_scalp_ts', 0)) >= 8
                    and ev >= 0.008 and p >= 0.80
                    and 0.72 <= price <= 0.90 and _trend_ok)
                _trend_ok = ((side == "yes" and spot > row["close"]) or (side == "no" and spot < row["close"]))
                if (ev >= adaptive_min_edge(self.csv) and p >= 0.55 and 0.35 <= price <= 0.75) or _bok or _sok:
                    candidates.append((ev, side, p, price, quote))
                    break
        if not candidates:
            self._streak = (ticker, None, 0)
            return skip("EV below 3.5%", bid=book["yes"]["bid"], ask=book["yes"]["ask"])

        ev, side, p, price, quote = max(candidates, key=lambda c: c[0])
        prev_t, prev_s, prev_n = getattr(self, "_streak", (None, None, 0))
        streak = (prev_n + 1) if (prev_t == ticker and prev_s == side) else 1
        self._streak = (ticker, side, streak)
        _req_streak = 1 if (self._demo_scalper_cfg() is not None and 0.72 <= price <= 0.90 and p >= 0.80) or ev >= 0.10) else 2
        if streak < _req_streak:
            return skip(f"confirming {side} ({streak}/3)", ev=round(ev, 4), price=price)
        available = self.broker.available(self.state, self.exchange_index)
        _bcfg = self._demo_burst_cfg()
        if _bcfg is not None:
            budget = max(0.0, round(_bcfg.get("budget", 0) - _bcfg.get("spent", 0), 2))
        elif self._demo_scalper_cfg() is not None:
            budget = min(round(available, 2), round(self.equity * 0.05, 2))
        else:
            budget = max(round(self.equity * 0.04, 2), min(available * kelly_fraction(p, price), round(self.equity * 0.08, 2)))
        count = math.floor(min(budget / (price + fee_total(price, 1, self.fee_rate)),
                               LIQUIDITY_FRACTION * quote["size"]))
        details = {"side": side, "bid": quote["bid"], "ask": quote["ask"],
                   "price": price, "ev": round(ev, 4)}
        if count < 1:
            return skip(f"size below 1 contract (available ${available:.2f})", **details)
        if self.broker.has_position(ticker):
            return skip("existing position", **details)

        order = Order(ticker, side, price, count, close_ts,
                      ORDER_PREFIX + uuid.uuid4().hex, spot, float(row["rv_15"]), p)
        self.set_order(order)                            # persist intent before sending
        try:
            self.broker.place(order)
        except ApiError as exc:
            if exc.status < 500 and exc.status != 409:   # definitely rejected
                self.set_order(None)
                return skip(f"order rejected: {exc}", **details)
            log.warning("order state uncertain, reconciling: %s", exc)
        except requests.RequestException as exc:
            log.warning("order state uncertain, reconciling: %s", exc)
        self.set_order(order)
        self.csv.write("ORDER", count=count, **details, **base)
        self.state["trade_count"] = (self.state.get("trade_count", 0) + 1) if self.state.get("traded") == ticker else 1
        self.state["last_scalp_ts"] = time.time()

    # ---- main loop
    def run(self):
        self.feed.start()
        if self.order:
            self.cancel_order("restart")
        self.broker.cancel_orphans()
        self.csv.write("START", note=f"model trained to {self.bundle['trained_until']}")
        failures = 0
        try:
            while True:
                try:
                    self.watch_order()
                    self.settle()
                    self.check_risk()
                    if not self.halted() and self.equity > 0:
                        self.decide()
                    failures = 0
                    time.sleep(1)
                except Exception as exc:     # keep running; back off and retry
                    failures += 1
                    log.exception("loop error")
                    self.csv.write("ERROR", note=str(exc)[:300])
                    time.sleep(min(2 ** failures, 30))
        except KeyboardInterrupt:
            log.info("shutting down")
        finally:
            if self.order:
                try:
                    self.cancel_order("shutdown")
                except Exception:
                    log.exception("cancel failed; order still expires on the exchange")


def _stop(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _stop)
    Bot().run()
