import json, sys, time
from pathlib import Path

mins = int(sys.argv[1]) if len(sys.argv) > 1 else 60
override_budget = float(sys.argv[2]) if len(sys.argv) > 2 else None

st = json.loads(Path("bot_state_demo-live.json").read_text())
day_start = float(st.get("day_start", 0))
eq = float(st.get("equity", day_start))
profit = round(eq - day_start, 2)

if override_budget is not None:
    budget = round(override_budget, 2)
    label = f"OVERRIDE test budget"
else:
    if profit <= 0:
        print(f"BLOCKED: No demo profit yet today (equity=${eq:.2f}, day_start=${day_start:.2f}, profit=${profit:.2f}).")
        sys.exit(1)
    budget = round(0.25 * profit, 2)
    label = f"25% of ${profit:.2f} today's profit"

cfg = {"expires_at": time.time() + mins * 60, "budget": budget, "spent": 0.0, "tickers": []}
Path("demo_burst.json").write_text(json.dumps(cfg, indent=2))
print(f"POWER HOUR STARTED ({mins}m, demo-live ONLY): ${budget:.2f} budget ({label}).")
