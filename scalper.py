import json, sys, time
from pathlib import Path

mins = int(sys.argv[1]) if len(sys.argv) > 1 else 60
Path("demo_burst.json").unlink(missing_ok=True)
cfg = {"expires_at": time.time() + mins * 60}
Path("demo_scalper.json").write_text(json.dumps(cfg, indent=2))
print(f"SCALPER STARTED ({mins}m, demo-live ONLY): $0.82-$0.93 asks, p>=88%, EV>=1.2%, up to 3 fills/window at 15% equity.")
