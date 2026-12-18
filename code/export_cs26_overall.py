"""Persist the Overall ATT/SE printed by cs26.R stdout (Table 5) to CSV.

cs26.R prints two `overall ATT: X se: Y` lines (not-yet-treated, never-treated)
but writes only dynamic per-k rows to cs26_*_dynamic.csv, whose last row is
k=+10.  Table 5's Overall row therefore had no CSV landing spot.  This script
parses the exact stdout of the archived cs26.R run and writes those two values,
unchanged, to cs26_overall.csv.  No estimation is re-run and no number is
altered.

Source script (absolute path):
  D:\\D\\我的论文\\新设计全球卫生\\论文P2\\reident_2026-12-04\\cs26.R
Captured stdout (absolute path):
  D:\\D\\我的论文\\新设计全球卫生\\论文P2\\范文\\_work\\cs26_stdout_2026-12-10.txt
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STDOUT = HERE.parent / "范文" / "_work" / "cs26_stdout_2026-12-10.txt"
OUT = HERE / "cs26_overall.csv"


def main():
    text = STDOUT.read_text(encoding="utf-8", errors="replace")
    # Lines look like: `overall ATT: -5.34  se: 150.96`
    found = re.findall(r"overall ATT:\s*(-?\d+\.?\d*)\s+se:\s*(\d+\.?\d*)", text)
    if len(found) != 2:
        raise SystemExit(f"expected 2 overall lines, got {len(found)}: {found}")
    pools = ["notyettreated", "nevertreated"]
    rows = [{"pool": pool, "att": float(att), "se": float(se)}
            for pool, (att, se) in zip(pools, found)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
