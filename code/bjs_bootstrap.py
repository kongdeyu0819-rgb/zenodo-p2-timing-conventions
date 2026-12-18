"""Country-level bootstrap for the BJS imputation estimator (same main sample).

Resamples adopting countries with replacement (cluster bootstrap), recomputes
unit+year FE on untreated observations, re-imputes, and reports the event-time
ATT distribution. 500 reps.
"""
import numpy as np
import pandas as pd

PANEL = "p2_panel_primary.csv"
OUT = "reident_2026-12-04/"
REL = (-5, -4, -3, -2, 0, 1, 2, 3, 4)
B = 500
rng = np.random.default_rng(20261204)


def fe_design(df):
    U = pd.get_dummies(df["iso3"], drop_first=True).astype(float)
    T = pd.get_dummies(df["year"], drop_first=True).astype(float)
    return np.column_stack([np.ones(len(df)), U.values, T.values])


def bjs_once(d):
    X = fe_design(d)
    un = (d.rel < 0).values
    if un.sum() < X.shape[1]:
        return None
    b = np.linalg.pinv(X[un].T @ X[un]) @ (X[un].T @ d.y.values[un])
    tau = d.y.values - X @ b
    out = {}
    for k in REL:
        m = (d.rel == k).values
        if m.sum() == 0:
            return None
        out[k] = tau[m].mean()
    return out


def main():
    p = pd.read_csv(PANEL)
    p["rel"] = p["year"] - p["first_year"]
    d = p[(p.treat == 1) & p.rel.between(-5, 4)].copy()
    units = d.iso3.unique()

    point = bjs_once(d)
    print("point estimates:", {k: round(v, 2) for k, v in point.items()})

    draws = []
    for b in range(B):
        pick = rng.choice(units, size=len(units), replace=True)
        parts = []
        for j, u in enumerate(pick):
            s = d[d.iso3 == u].copy()
            s["iso3"] = f"{u}_{j}"
            parts.append(s)
        dd = pd.concat(parts, ignore_index=True)
        r = bjs_once(dd)
        if r is not None:
            draws.append(r)

    draws = pd.DataFrame(draws)
    print("successful bootstrap reps:", len(draws))
    rows = []
    for k in REL:
        v = draws[k].values
        rows.append({
            "k": k,
            "att": point[k],
            "boot_se": v.std(ddof=1),
            "lo": np.percentile(v, 2.5),
            "hi": np.percentile(v, 97.5),
            "p_two_sided": 2 * min((v <= 0).mean(), (v >= 0).mean()),
        })
    res = pd.DataFrame(rows)
    print(res.round(2).to_string(index=False))
    res.to_csv(OUT + "bjs_bootstrap_main.csv", index=False)


if __name__ == "__main__":
    main()
