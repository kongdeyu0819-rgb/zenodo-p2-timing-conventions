# -*- coding: utf-8 -*-
"""Commitment-to-start gap tabulation (replication package edition, v1.1).

Denominator: AidData GCDF 3.0 projects whose `Sector Name` equals HEALTH after
upper-casing and whose `Actual Implementation Start Date (MM/DD/YYYY)` parses
(2,935 projects; same filter as the audit script).

Gap: diff = start year - commitment year (`Commitment Year`).
Amount column: `Amount (Constant USD 2021)`, missing values counted as 0.
The 26 adopting countries are the `treat == 1` countries in
`results/p2_panel_primary.csv` (identical to the audit file
`panel_main26_treated.csv`).

Usage:
    python code/recompute_commitment_start_gap.py --gcdf <path to GCDF 3.0 xlsx>
    (or set the environment variable P2_GCDF_XLSX)

Output: results/commitment_start_gap.csv (relative to the package root).
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

DATE_COL = "Actual Implementation Start Date (MM/DD/YYYY)"
AMOUNT_COL = "Amount (Constant USD 2021)"
COMMIT_YEAR_COL = "Commitment Year"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcdf", default=os.environ.get("P2_GCDF_XLSX", ""),
                    help="path to AidDatasGlobalChineseDevelopmentFinanceDataset_v3.0.xlsx")
    args = ap.parse_args()
    if not args.gcdf or not Path(args.gcdf).exists():
        raise SystemExit("GCDF 3.0 xlsx not found; pass --gcdf or set P2_GCDF_XLSX")

    d = pd.read_excel(args.gcdf, sheet_name="GCDF_3.0")
    d.columns = [str(c).strip() for c in d.columns]
    h = d[d["Sector Name"].astype(str).str.upper() == "HEALTH"].copy()
    h["start_dt"] = pd.to_datetime(h[DATE_COL], errors="coerce")
    h["start_year"] = h["start_dt"].dt.year
    h["commit_year"] = pd.to_numeric(h[COMMIT_YEAR_COL], errors="coerce")
    h["amount_2021"] = pd.to_numeric(h[AMOUNT_COL], errors="coerce")
    s = h[h["start_dt"].notna()].copy()
    s["diff"] = s["start_year"] - s["commit_year"]

    n = len(s)
    amt = s["amount_2021"].fillna(0.0)
    total_amt = amt.sum()
    miss_amt = int(s["amount_2021"].isna().sum())

    groups = {
        "same_year": s["diff"] == 0,
        "later_ge1": s["diff"] >= 1,
        "later_ge2": s["diff"] >= 2,
        "earlier": s["diff"] < 0,
    }

    rows = []
    for key, mask in groups.items():
        rows.append({
            "universe": "all_start_dated_strict_health",
            "metric": key,
            "numerator_projects": int(mask.sum()),
            "denominator_projects": n,
            "share_projects_pct": round(mask.mean() * 100, 4),
            "numerator_amount_2021usd": round(float(amt[mask].sum()), 2),
            "denominator_amount_2021usd": round(float(total_amt), 2),
            "share_amount_pct": round(float(amt[mask].sum()) / total_amt * 100, 4),
        })

    # 26 adopting countries: treat == 1 in the packaged primary panel
    p = pd.read_csv(ROOT / "results" / "p2_panel_primary.csv")
    c26 = sorted(p.loc[pd.to_numeric(p["treat"], errors="coerce") == 1, "iso3"]
                 .dropna().astype(str).str.strip().unique())
    w = s[s["Recipient ISO-3"].astype(str).str.strip().isin(c26)]
    nw = len(w)
    rows.append({
        "universe": "adopters_26_start_dated_strict_health",
        "metric": "same_year",
        "numerator_projects": int((w["diff"] == 0).sum()),
        "denominator_projects": nw,
        "share_projects_pct": round(float((w["diff"] == 0).mean() * 100), 4),
        "numerator_amount_2021usd": np.nan,
        "denominator_amount_2021usd": np.nan,
        "share_amount_pct": np.nan,
    })

    out = pd.DataFrame(rows)
    # Provenance note kept identical to the audit output (v1.0 audit path named).
    out["notes"] = (
        "GCDF 3.0; strict health = Sector Name upper == HEALTH; start date parseable "
        f"({DATE_COL}); diff = start_year - {COMMIT_YEAR_COL}; amount = {AMOUNT_COL}; "
        f"missing amount counted as 0 (n_missing={miss_amt}); "
        "26-country list from reident_2026-12-04/panel_main26_treated.csv"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "commitment_start_gap.csv", index=False, encoding="utf-8")

    print(out.to_string(index=False))
    print("TOTAL projects", n, "| total amount 2021 USD", round(float(total_amt), 2),
          "| missing amount", miss_amt, "| diff missing", int(s["diff"].isna().sum()))


if __name__ == "__main__":
    main()
