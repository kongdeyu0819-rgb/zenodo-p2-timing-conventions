"""Prototype estimates for the within-country design.

(1) Dose-response: does per-capita health spending respond to money that has
    actually started (starts_pc) once committed-but-not-yet-started stock
    (pipeline_pc) is held constant?
(2) Event study around the first implementation year, controlling for the
    cumulative committed stock, so the comparison is "committed but not yet
    started" vs "started", not "recipient vs non-recipient".
"""
import numpy as np
import pandas as pd

from pathlib import Path

HERE = Path(__file__).resolve().parent          # reident_2026-12-04 (inside package)
P = HERE / "panel_project_level.csv"            # bundled derived panel, cold-start safe
OUT = str(HERE)


def design(df, unit="iso3", time="year"):
    U = pd.get_dummies(df[unit], drop_first=True).astype(float)
    T = pd.get_dummies(df[time], drop_first=True).astype(float)
    return np.column_stack([np.ones(len(df)), U.values, T.values])


def clus(y, X, g):
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    G = pd.factorize(g)[0]
    n, k = X.shape
    meat = np.zeros((k, k))
    for j in np.unique(G):
        m = G == j
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    ng = len(np.unique(G))
    V = (ng / (ng - 1)) * ((n - 1) / (n - k)) * XtXi @ meat @ XtXi
    return b, np.sqrt(np.diag(V))


def main():
    p = pd.read_csv(P)
    p = p.dropna(subset=["che_pc", "pop"])
    p["lche"] = np.log(p.che_pc.clip(lower=1))

    # restrict to countries that ever receive a health project
    ever = p.groupby("iso3").starts_usd.max()
    p = p[p.iso3.isin(ever[ever > 0].index)].copy()
    p = p.sort_values(["iso3", "year"])
    p["t"] = p.year - 2000

    print("estimation sample:", p.shape, "countries", p.iso3.nunique(),
          "years", p.year.min(), p.year.max())

    X0 = design(p)
    k0 = X0.shape[1]

    for outcome in ("che_pc", "lche"):
        y = p[outcome].values
        X = np.column_stack([X0, p.starts_pc.values, p.pipeline_pc.values])
        b, se = clus(y, X, p.iso3.values)
        print(f"\n[{outcome}] starts_pc = {b[k0]:.3f} (se {se[k0]:.3f}, t={b[k0]/se[k0]:.2f})"
              f" | pipeline_pc = {b[k0+1]:.3f} (se {se[k0+1]:.3f}, t={b[k0+1]/se[k0+1]:.2f})")

    # with country-specific linear trends
    U = pd.get_dummies(p.iso3, drop_first=True).astype(float).values
    trend = U * p.t.values[:, None]
    X = np.column_stack([X0, trend, p.starts_pc.values, p.pipeline_pc.values])
    b, se = clus(p.lche.values, X, p.iso3.values)
    kb = X.shape[1] - 2
    print(f"[lche + country trends] starts_pc = {b[kb]:.4f} (se {se[kb]:.4f}, t={b[kb]/se[kb]:.2f})"
          f" | pipeline = {b[kb+1]:.4f} (se {se[kb+1]:.4f})")

    # event study around first implementation, controlling for cum_commit
    first = p[p.starts_usd > 0].groupby("iso3").year.min().rename("first")
    p = p.merge(first, on="iso3", how="left")
    p["rel"] = p["year"] - p["first"]
    p["rel_c"] = p["rel"].clip(-5, 5)
    ev = [k for k in range(-5, 6) if k != -1]
    D = np.column_stack([((p["rel_c"] == k) & p["first"].notna()).astype(float).values for k in ev])
    X = np.column_stack([X0, p.cum_commit_pc.values, D])
    b, se = clus(p.lche.values, X, p.iso3.values)
    kb = k0 + 1
    out = pd.DataFrame({"k": ev, "att": b[kb:], "se": se[kb:]})
    out["t"] = out.att / out.se
    print("\n[event study around first implementation, controlling cum_commit]")
    print(out.round(3).to_string(index=False))
    out.to_csv(OUT + r"\project_event_study.csv", index=False)


if __name__ == "__main__":
    main()
