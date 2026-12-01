"""What the filed-twelve-months note says for each stock on the published page. Read-only, offline."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import check_run_health as H  # noqa: E402
import sec_crosscheck as X  # noqa: E402
from sec_fundamentals import FACTS_PATH  # noqa: E402

d = H.published_payload_whole("HEAD")
facts = pd.read_parquet(FACTS_PATH)
out = X.filed_twelve_months(d, facts)
pool = [t for t, s in d["stock_detail"].items()
        if (s.get("flags") or {}).get("annual_instead") and not s["flags"].get("q_rejected")]
newer = X.newer_filings(d, facts)
for t, r in out.items():
    print(t, r, {k: f"{r[k][0] / r[k][1] - 1:+.1%}" for k in ("ni", "ocf") if k in r})
print(len(out), "of", len(pool), "stocks; net income", sum("ni" in r for r in out.values()),
      "operating cash flow", sum("ocf" in r for r in out.values()))
print("nothing said for:", [(t, "no newer filing" if t not in newer else "no like-for-like twelve months")
                            for t in pool if t not in out])
