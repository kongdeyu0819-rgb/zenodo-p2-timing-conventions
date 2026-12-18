"""A6: persist the project-level dose-response coefficients as a standalone CSV.

The diagnostic note (01_再识别诊断_2026-12-04.md, section 二) reports three
dose-response specifications that project_design_estimates.py prints to stdout
but does not save. This script re-runs exactly that logic and writes the three
rows to project_dose_response.csv so the numbers are auditable on disk.

Spec (within-country, country x year, country-clustered SE):
  y_it = a_i + g_t + b*starts_pc_it + c*pipeline_pc_it + e_it
  y in {che_pc, log(che_pc)}; third row adds country-specific linear trends.
"""
import numpy as np
import pandas as pd

from pathlib import Path

HERE = Path(__file__).resolve().parent          # reident_2026-12-04 (inside package)
P = HERE / "panel_project_level.csv"            # bundled derived panel, cold-start safe
OUT = HERE / "project_dose_response.csv"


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
    ever = p.groupby("iso3").starts_usd.max()
    p = p[p.iso3.isin(ever[ever > 0].index)].copy()
    p = p.sort_values(["iso3", "year"])
    p["t"] = p.year - 2000

    X0 = design(p)
    k0 = X0.shape[1]
    rows = []
    for outcome in ("che_pc", "lche"):
        y = p[outcome].values
        X = np.column_stack([X0, p.starts_pc.values, p.pipeline_pc.values])
        b, se = clus(y, X, p.iso3.values)
        rows.append({
            "spec": outcome, "coef_starts_pc": b[k0], "se_starts_pc": se[k0],
            "t_starts_pc": b[k0] / se[k0],
            "coef_pipeline_pc": b[k0 + 1], "se_pipeline_pc": se[k0 + 1],
            "n": int(len(p)), "n_countries": int(p.iso3.nunique())})

    U = pd.get_dummies(p.iso3, drop_first=True).astype(float).values
    trend = U * p.t.values[:, None]
    X = np.column_stack([X0, trend, p.starts_pc.values, p.pipeline_pc.values])
    b, se = clus(p.lche.values, X, p.iso3.values)
    kb = X.shape[1] - 2
    rows.append({
        "spec": "lche_plus_country_trends", "coef_starts_pc": b[kb],
        "se_starts_pc": se[kb], "t_starts_pc": b[kb] / se[kb],
        "coef_pipeline_pc": b[kb + 1], "se_pipeline_pc": se[kb + 1],
        "n": int(len(p)), "n_countries": int(p.iso3.nunique())})

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.round(4).to_string(index=False))
    print("SAVED", OUT)


if __name__ == "__main__":
    main()
