"""Prototype: within-country identification using project-level commitment vs
implementation timing (GCDF 3.0).

Motivation: the cross-country staggered DiD has monotone pre-trends and no
plausible control pool.  A stronger design uses variation *within* a recipient:
the same country has committed money for years before projects actually start,
so spending in "committed but not yet started" years is a natural baseline for
the same country.

Constructed panel (country x year, 2000-2023):
  committed_pc  cumulative committed health aid per capita (constant 2021 USD)
  started_pc    cumulative implemented health aid per capita
  starts_pc     newly started in that year, per capita
  pipeline_pc   committed but not yet started (stock), per capita

Specification:
  y_it = a_i + g_t + b*starts_pc_it + c*committed_pc_it + e_it
with country-clustered SE, and an event-study version around the first start.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import os

# Rebuild the project-level panel from upstream raw data.
# This step REQUIRES external raw files not bundled in the replication package.
# Set P2_DATA_ROOT to the directory that holds the two source folders below.
# Default keeps the original author-machine layout for auditability.
BASE = Path(os.environ.get("P2_DATA_ROOT", r"D:\D\我的论文\新设计全球卫生"))
SRC = BASE / "课题一预研与课题二审计_2026-11-25" / "data_small" / "AidDatasGlobalChineseDevelopmentFinanceDataset_v3.0.xlsx"
OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)

DATE_COL = "Actual Implementation Start Date (MM/DD/YYYY)"


def build_projects():
    d = pd.read_excel(SRC, sheet_name="GCDF_3.0")
    d.columns = [str(c).strip() for c in d.columns]
    d["sector_upper"] = d["Sector Name"].astype(str).str.upper()
    h = d[d["sector_upper"] == "HEALTH"].copy()
    h["start_dt"] = pd.to_datetime(h[DATE_COL], errors="coerce")
    h["start_year"] = h["start_dt"].dt.year
    h["commit_year"] = pd.to_numeric(h["Commitment Year"], errors="coerce")
    amt = [c for c in h.columns if "Adjusted Amount" in c][0]
    h["amount"] = pd.to_numeric(h[amt], errors="coerce").fillna(0)
    h["iso3"] = h["Recipient ISO-3"].astype(str).str.strip()
    print("health projects", len(h), "| with start date", h["start_dt"].notna().sum())
    return h


def main():
    h = build_projects()
    h = h[h["start_year"].between(2000, 2023)]
    h = h[h["commit_year"].between(2000, 2023)]
    print("usable", len(h), "countries", h.iso3.nunique())

    # population for per-capita scaling
    base = pd.read_csv(BASE / "论文P2" / "p2_panel_main_all.csv")  # external raw input; set P2_DATA_ROOT
    pop = base.groupby("iso3").pop.median()

    # year of first start per country
    first = h.groupby("iso3")["start_year"].min().rename("first_start")
    h = h.merge(first, on="iso3")

    rows = []
    for (iso, yr), g in h.groupby(["iso3", "start_year"]):
        rows.append({"iso3": iso, "year": yr, "starts_usd": g.amount.sum(), "n_start": len(g)})
    st = pd.DataFrame(rows)

    rows = []
    for (iso, yr), g in h.groupby(["iso3", "commit_year"]):
        rows.append({"iso3": iso, "year": yr, "commit_usd": g.amount.sum()})
    cm = pd.DataFrame(rows)

    p = base[["iso3", "year", "che_pc", "pop"]].copy()
    p = p.merge(st, on=["iso3", "year"], how="left").merge(cm, on=["iso3", "year"], how="left")
    p[["starts_usd", "commit_usd"]] = p[["starts_usd", "commit_usd"]].fillna(0)
    p["starts_pc"] = p.starts_usd / p["pop"]
    p["commit_pc"] = p.commit_usd / p["pop"]
    p = p.sort_values(["iso3", "year"])
    p["cum_starts_pc"] = p.groupby("iso3").starts_pc.cumsum()
    p["cum_commit_pc"] = p.groupby("iso3").commit_pc.cumsum()
    p["pipeline_pc"] = p.cum_commit_pc - p.cum_starts_pc

    p.to_csv(OUT / "panel_project_level.csv", index=False)
    print("panel", p.shape, "countries with any start",
          p[p.starts_usd > 0].iso3.nunique())

    # descriptive: mean che_pc before vs after first start, within country
    p = p.merge(first, on="iso3", how="left")
    p["post_first"] = (p.year >= p.first_start).astype(float)
    w = p.dropna(subset=["first_start"])
    w = w[w.year.between(w.first_start - 5, w.first_start + 4)]
    print("\nwithin-country means (event window -5..+4):")
    print(w.groupby("post_first").che_pc.agg(["mean", "count"]).round(1).to_string())


if __name__ == "__main__":
    main()
