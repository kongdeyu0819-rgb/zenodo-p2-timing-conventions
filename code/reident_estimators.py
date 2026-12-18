"""Re-identification battery for P2 (2026-12-04, main conversation).

Purpose: test whether the positive TWFE event-study path survives
heterogeneity-robust estimators on the delivered panel
(`p2_panel_primary.csv`, 630 rows, 46 units, 26 adopters, 20 never-treated).

Estimators implemented here (no external deps beyond numpy/pandas):
  1. TWFE event study (replication of 28.70 / 103.82 / 134.82)
  2. Borusyak-Jaravel-Spiess (2021) imputation estimator
  3. Static TWFE DiD (the -245.99 in Table A2)
  4. Subgroup TWFE (high-income vs LMIC adopters) to locate the driver

Callaway-Sant'Anna is run separately in R (`cs26.R`).
Outputs: reident_2026-12-04/*.csv
"""
import numpy as np
import pandas as pd

PANEL = "p2_panel_primary.csv"
OUT = "reident_2026-12-04/"


def load():
    p = pd.read_csv(PANEL)
    p["g"] = p["first_year"].fillna(0).astype(int)
    p["rel"] = np.where(p["treat"] == 1, p["year"] - p["first_year"], np.nan)
    return p


def dummies(df, unit="iso3", time="year"):
    U = pd.get_dummies(df[unit], prefix="u", drop_first=True).astype(float)
    T = pd.get_dummies(df[time], prefix="t", drop_first=True).astype(float)
    return np.column_stack([np.ones(len(df)), U.values, T.values])


def event_dummies(df, rel_set):
    cols = []
    for k in rel_set:
        cols.append(((df["treat"] == 1) & (df["rel"] == k)).astype(float).values)
    return np.column_stack(cols) if cols else np.empty((len(df), 0))


def ols_cluster(y, X, groups):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    G = pd.factorize(groups)[0]
    n, k = X.shape
    ng = G.max() + 1
    meat = np.zeros((k, k))
    for g in range(ng):
        m = G == g
        Xg = X[m]
        eg = e[m]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    adj = (ng / (ng - 1)) * ((n - 1) / (n - k))
    V = adj * XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V))


def twfe_event(df, rel_set=(-5, -4, -3, -2, 0, 1, 2, 3, 4)):
    d = df.copy()
    d["rel_c"] = d["rel"].clip(lower=-5, upper=4)
    keep = (d["treat"] == 0) | (d["rel_c"].between(-5, 4))
    d = d[keep].copy()
    D = event_dummies(d, rel_set)
    X = np.column_stack([dummies(d), D])
    b, se = ols_cluster(d["y"].values, X, d["iso3"].values)
    k0 = dummies(d).shape[1]
    res = pd.DataFrame({"k": rel_set, "att": b[k0:], "se": se[k0:]})
    res["p"] = 2 * (1 - _norm_cdf(np.abs(res.att / res.se)))
    return res, len(d), d["iso3"].nunique()


def _norm_cdf(x):
    from math import erf
    return 0.5 * (1 + np.vectorize(lambda z: erf(z / np.sqrt(2)))(x))


def bjs(df, rel_set=(-5, -4, -3, -2, 0, 1, 2, 3, 4)):
    d = df.copy()
    untr = (d["treat"] == 0) | (d["rel"] < 0)
    Xall = dummies(d)
    b, _ = ols_cluster(d.loc[untr, "y"].values, Xall[untr.values], d.loc[untr, "iso3"].values)
    d["yhat"] = Xall @ b
    t = d[d["treat"] == 1].copy()
    t["tau"] = t["y"] - t["yhat"]
    rows = []
    for k in rel_set:
        s = t.loc[t["rel"] == k, "tau"]
        if len(s) == 0:
            continue
        rows.append({"k": k, "att": s.mean(), "n": len(s), "sd": s.std(ddof=1)})
    return pd.DataFrame(rows)


def static_did(df):
    d = df.copy()
    d["post"] = ((d["treat"] == 1) & (d["rel"] >= 0)).astype(float)
    X = np.column_stack([dummies(d), d["post"].values])
    b, se = ols_cluster(d["y"].values, X, d["iso3"].values)
    k0 = dummies(d).shape[1]
    return b[k0], se[k0]


def main():
    p = load()
    print("panel rows", len(p), "units", p.iso3.nunique())

    ev, n, u = twfe_event(p)
    print("\n[1] TWFE event study  N=%d  units=%d" % (n, u))
    print(ev.round(2).to_string(index=False))
    ev.to_csv(OUT + "twfe_event_main.csv", index=False)

    bj = bjs(p)
    print("\n[2] BJS imputation")
    print(bj.round(2).to_string(index=False))
    bj.to_csv(OUT + "bjs_event.csv", index=False)

    c, s = static_did(p)
    print("\n[3] static TWFE DiD: %.2f (se %.2f)" % (c, s))

    hic = {"ATG", "BHS", "BRB", "CHL", "OMN", "TTO"}
    p2 = p.copy()
    p2["grp"] = np.where(p2.treat == 0, "control", np.where(p2.iso3.isin(hic), "HIC", "LMIC"))
    for g in ("HIC", "LMIC"):
        sub = p2[(p2.grp == g) | (p2.grp == "control")].copy()
        e2, n2, u2 = twfe_event(sub)
        print("\n[4] subgroup %s adopters only (N=%d, units=%d)" % (g, n2, u2))
        print(e2.round(2).to_string(index=False))
        e2.to_csv(OUT + "twfe_event_%s.csv" % g, index=False)


if __name__ == "__main__":
    main()
