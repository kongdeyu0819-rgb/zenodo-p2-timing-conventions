"""Replicate the manuscript's MAIN design exactly, then re-estimate with robust methods.

Manuscript main design: 26 adopting countries only ("cohorts as one another's
controls"), event window k = -5..+4, unit + year FE, k = -1 as reference.
Reported: t0 = 28.70, t2 = 103.82, t4 = 134.82, N = 244.

This script:
  A. replicates that design from p2_panel_primary.csv
  B. static TWFE DiD on the same sample
  C. BJS imputation restricted to the same sample (untreated obs = pre-period of
     not-yet-treated units)
Exports the same sample for R (CS with not-yet-treated controls only).
"""
import numpy as np
import pandas as pd

PANEL = "p2_panel_primary.csv"
OUT = "reident_2026-12-04/"
REL = (-5, -4, -3, -2, 0, 1, 2, 3, 4)


def fe_design(df):
    U = pd.get_dummies(df["iso3"], drop_first=True).astype(float)
    T = pd.get_dummies(df["year"], drop_first=True).astype(float)
    return np.column_stack([np.ones(len(df)), U.values, T.values])


def cluster_ols(y, X, groups):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    G = pd.factorize(groups)[0]
    n, k = X.shape
    meat = np.zeros((k, k))
    for g in np.unique(G):
        m = G == g
        s = X[m].T @ e[m]
        meat += np.outer(s, s)
    ng = len(np.unique(G))
    V = (ng / (ng - 1)) * ((n - 1) / (n - k)) * XtX_inv @ meat @ XtX_inv
    return b, np.sqrt(np.diag(V))


def main():
    p = pd.read_csv(PANEL)
    p["rel"] = p["year"] - p["first_year"]
    d = p[(p.treat == 1) & p.rel.between(-5, 4)].copy()
    print("main sample: N=%d units=%d" % (len(d), d.iso3.nunique()))

    X0 = fe_design(d)
    D = np.column_stack([((d.rel == k).astype(float)).values for k in REL])
    b, se = cluster_ols(d.y.values, np.column_stack([X0, D]), d.iso3.values)
    k0 = X0.shape[1]
    out = pd.DataFrame({"k": REL, "att": b[k0:], "se": se[k0:]})
    print("\n[A] TWFE event study (manuscript design)")
    print(out.round(2).to_string(index=False))
    out.to_csv(OUT + "replicate_main_twfe.csv", index=False)

    d["post"] = (d.rel >= 0).astype(float)
    b2, se2 = cluster_ols(d.y.values, np.column_stack([X0, d.post.values]), d.iso3.values)
    pd.DataFrame({"coef": [b2[k0]], "se": [se2[k0]]}).to_csv(
        OUT + "replicate_static_did.csv", index=False)
    print("\n[B] static TWFE DiD, same sample: %.2f (se %.2f)" % (b2[k0], se2[k0]))

    # C. BJS on the same sample: fit unit+year FE on observations that are
    #    untreated AND not yet treated (k < 0), impute, average by event time.
    Xfull = fe_design(d)
    un = (d.rel < 0).values
    bu, _ = cluster_ols(d.y.values[un], Xfull[un], d.iso3.values[un])
    d["yhat"] = Xfull @ bu
    d["tau"] = d.y - d.yhat
    rows = []
    for k in REL:
        s = d.loc[d.rel == k, "tau"]
        rows.append({"k": k, "att": s.mean(), "n": len(s), "sd": s.std(ddof=1)})
    bj = pd.DataFrame(rows)
    print("\n[C] BJS imputation, same sample")
    print(bj.round(2).to_string(index=False))
    bj.to_csv(OUT + "replicate_main_bjs.csv", index=False)

    d[["iso3", "year", "y", "first_year"]].rename(columns={"iso3": "id"}).to_csv(
        OUT + "panel_main26_treated.csv", index=False)
    print("\nexported %s for R CS (not-yet-treated only)" % (OUT + "panel_main26_treated.csv"))


if __name__ == "__main__":
    main()
