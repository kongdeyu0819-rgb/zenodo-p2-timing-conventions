# -*- coding: utf-8 -*-
"""Commitment-dated cross-country event study (supplementary check, Table A8).

Same 26 adopting countries, same sample rules and same estimation
specification as the main cross-country design (replicate_main_design.py);
the only change is the adoption date g_i: the country's first commitment year
(`Commitment Year`) instead of its first actual implementation start year.

Universe for g_i (same as audit_gcdf_implementation_years.py):
  Sector Name (upper) == HEALTH; Status in {Implementation, Completion,
  Suspended, Cancelled}; Actual Implementation Start Date parses.
  g_start  = min actual start year per Recipient ISO-3
  g_commit = min Commitment Year per Recipient ISO-3

Outputs (script directory; results/ when run from the package code/ folder):
  first_commit_year_26.csv          iso3, g_start, g_commit, diff
  replicate_main_twfe_commit.csv    k, att, se (9 event periods)
  replicate_static_did_commit.csv   coef, se
  res_joint_tests_commit.csv        same columns as res_p2_joint_tests.csv

Usage:
    python commitment_dated_event_study.py --gcdf <path to GCDF 3.0 xlsx>
    (or set the environment variable P2_GCDF_XLSX)
"""
import argparse
import os
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if HERE.name == "code":
    PANEL = ROOT / "results" / "p2_panel_primary.csv"
    OUT = ROOT / "results"
else:
    PANEL = ROOT / "p2_panel_primary.csv"
    OUT = HERE

REL = (-5, -4, -3, -2, 0, 1, 2, 3, 4)
STATUS_KEEP = {"Implementation", "Completion", "Suspended", "Cancelled"}
DATE_COL = "Actual Implementation Start Date (MM/DD/YYYY)"
COMMIT_YEAR_COL = "Commitment Year"
COMMIT_DATE_COL = "Commitment Date (MM/DD/YYYY)"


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
    # collinear dummy columns can have tiny negative numerical variances; event terms are positive
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(V))
    return b, se


def pval(b, se):
    return 2 * (1 - 0.5 * (1 + erf(abs(b / se) / sqrt(2))))


def build_first_years(gcdf_path):
    d = pd.read_excel(gcdf_path, sheet_name="GCDF_3.0")
    d.columns = [str(c).strip() for c in d.columns]
    h = d[d["Sector Name"].astype(str).str.upper() == "HEALTH"].copy()
    h["_start"] = pd.to_datetime(h[DATE_COL], errors="coerce")
    ev = h[h["Status"].isin(STATUS_KEEP) & h["_start"].notna()].copy()
    ev["g_start"] = ev["_start"].dt.year.astype(int)
    ev["g_commit"] = pd.to_numeric(ev[COMMIT_YEAR_COL], errors="coerce")
    if ev["g_commit"].isna().any():
        raise SystemExit("Commitment Year missing in %d usable projects" % int(ev["g_commit"].isna().sum()))
    ev["g_commit"] = ev["g_commit"].astype(int)

    cd = pd.to_datetime(ev[COMMIT_DATE_COL], errors="coerce")
    n_mismatch = int(((cd.dt.year != ev["g_commit"]) & cd.notna()).sum())
    n_date_na = int(cd.isna().sum())

    first = ev.groupby("Recipient ISO-3").agg(
        g_start=("g_start", "min"), g_commit=("g_commit", "min")).reset_index()
    info = {"n_strict_health": int(len(h)), "n_usable": int(len(ev)),
            "n_mismatch_commit_date_vs_year": n_mismatch, "n_commit_date_na": n_date_na}
    return first, info


def run_bjs(d, out_dir, B=500, seed=20261204):
    """Country-level cluster bootstrap for the BJS imputation (same sample)."""
    rng = np.random.default_rng(seed)
    units = d.iso3.unique()

    def bjs_once(dd):
        X = fe_design(dd)
        un = (dd.rel < 0).values
        if un.sum() < X.shape[1]:
            return None
        b = np.linalg.pinv(X[un].T @ X[un]) @ (X[un].T @ dd.y.values[un])
        tau = dd.y.values - X @ b
        out = {}
        for k in REL:
            m = (dd.rel == k).values
            if m.sum() == 0:
                return None
            out[k] = tau[m].mean()
        return out

    point = bjs_once(d)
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
    rows = []
    for k in REL:
        v = draws[k].values
        rows.append({"k": k, "att": point[k], "boot_se": v.std(ddof=1),
                     "lo": np.percentile(v, 2.5), "hi": np.percentile(v, 97.5),
                     "p_two_sided": 2 * min((v <= 0).mean(), (v >= 0).mean())})
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "bjs_bootstrap_commit.csv", index=False)
    print("\n[D] BJS imputation, commitment-dated sample (%d reps)" % len(draws))
    print(res.round(2).to_string(index=False))
    return res


def run_wcb(d, out_dir, B=1999, seed=20261203):
    """Wild cluster bootstrap-t (centered, studentized) for k = 0, +2, +4."""
    evc = [f"ev_{'m' if k < 0 else 'p'}{abs(k)}" for k in range(-5, 5) if k != -1]
    dd = d.copy()
    for k in REL:
        dd[f"ev_{'m' if k < 0 else 'p'}{abs(k)}"] = (dd.rel == k).astype(int)
    m = smf.ols("y ~ " + " + ".join(evc) + " + C(iso3) + C(year)", data=dd).fit(
        cov_type="cluster", cov_kwds={"groups": dd.iso3})
    X = np.asarray(m.model.exog, dtype=float)
    fitted = np.asarray(m.fittedvalues, dtype=float)
    resid = np.asarray(m.resid, dtype=float)
    uniq, gid = np.unique(dd.iso3.values, return_inverse=True)
    n_g = len(uniq)
    n, p = X.shape
    XtX_pinv = np.linalg.pinv(X.T @ X)
    M = XtX_pinv @ X.T
    col = {c: list(m.model.exog_names).index(c) for c in evc}
    beta_chk = M @ dd.y.values
    for c in evc:
        assert abs(beta_chk[col[c]] - m.params[c]) < 1e-6, (c, beta_chk[col[c]], m.params[c])
    order = np.argsort(gid)
    Xs, gs = X[order], gid[order]
    bounds = np.searchsorted(gs, np.arange(n_g + 1))
    slices = [Xs[bounds[g]:bounds[g + 1]] for g in range(n_g)]
    rng = np.random.default_rng(seed)
    tstars = {0: [], 2: [], 4: []}
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=n_g)
        ystar = fitted + w[gid] * resid
        beta = M @ ystar
        ures = ystar - X @ beta
        S = np.zeros((p, p))
        for g in range(n_g):
            sg = slices[g].T @ ures[bounds[g]:bounds[g + 1]]
            S += np.outer(sg, sg)
        V = XtX_pinv @ S @ XtX_pinv
        se = np.sqrt(np.maximum(np.diag(V), 0))
        for k in [0, 2, 4]:
            c = "ev_p0" if k == 0 else f"ev_p{k}"
            ci = col[c]
            tstars[k].append((beta[ci] - m.params[c]) / se[ci] if se[ci] > 0 else np.nan)
    rows = []
    for k in [0, 2, 4]:
        c = "ev_p0" if k == 0 else f"ev_p{k}"
        beta_hat = float(m.params[c])
        se_hat = float(m.bse[c])
        t_hat = beta_hat / se_hat
        arr = np.asarray(tstars[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        pboot = (1 + np.sum(np.abs(arr) >= abs(t_hat))) / (len(arr) + 1)
        rows.append({"k": k, "coef": round(beta_hat, 4), "se_cluster": round(se_hat, 4),
                     "t_hat": round(t_hat, 4), "p_analytic": round(float(m.pvalues[c]), 6),
                     "p_wildboot_t": round(float(pboot), 6), "B": B,
                     "t_star_mean": round(float(arr.mean()), 4),
                     "t_star_sd": round(float(arr.std()), 4),
                     "n": int(m.nobs), "n_clusters": n_g})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "res_p2_wildboot_commit.csv", index=False, encoding="utf-8-sig")
    print("\n[E] wild cluster bootstrap-t, commitment-dated sample (B=%d)" % B)
    print(df.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcdf", default=os.environ.get("P2_GCDF_XLSX", ""),
                    help="path to AidDatasGlobalChineseDevelopmentFinanceDataset_v3.0.xlsx")
    ap.add_argument("--first-start-csv", default="",
                    help="optional audit file gcdf_health_recipient_first_start_year.csv for a cross-check")
    ap.add_argument("--robust", action="store_true",
                    help="also run the BJS bootstrap and the wild cluster bootstrap (optional blocks)")
    args = ap.parse_args()
    if not args.gcdf or not Path(args.gcdf).exists():
        raise SystemExit("GCDF 3.0 xlsx not found; pass --gcdf or set P2_GCDF_XLSX")

    first, info = build_first_years(args.gcdf)
    print("GCDF universe: strict HEALTH %d; usable (status keep + start date) %d" % (
        info["n_strict_health"], info["n_usable"]))
    print("Commitment Date vs Commitment Year: mismatches %d; unparseable dates %d" % (
        info["n_mismatch_commit_date_vs_year"], info["n_commit_date_na"]))
    if args.first_start_csv and Path(args.first_start_csv).exists():
        audit = pd.read_csv(args.first_start_csv)
        n_audit_all = len(audit)
        audit = audit[audit["Recipient ISO-3"].notna()]
        mg = first.merge(audit, on="Recipient ISO-3", how="outer", indicator=True)
        bad = mg[(mg["_merge"] != "both") | (mg["g_start"].astype(float) != mg["first_start_year"].astype(float))]
        print("cross-check vs %s: %d named recipients (%d rows incl. unlabeled), mismatches %d" % (
            Path(args.first_start_csv).name, len(audit), n_audit_all, len(bad)))

    p = pd.read_csv(PANEL)
    iso26 = sorted(p.loc[p["treat"] == 1, "iso3"].dropna().unique())
    fy = first[first["Recipient ISO-3"].isin(iso26)].rename(columns={"Recipient ISO-3": "iso3"})
    missing = sorted(set(iso26) - set(fy["iso3"]))
    if missing:
        raise SystemExit("no first-year record for: %s" % missing)
    fy = fy.sort_values("iso3").reset_index(drop=True)
    fy["diff"] = fy["g_commit"] - fy["g_start"]
    fy.to_csv(OUT / "first_commit_year_26.csv", index=False)
    print("\n[A0] first years for the 26 adopting countries: same %d, changed %d" % (
        int((fy["diff"] == 0).sum()), int((fy["diff"] != 0).sum())))
    print(fy[fy["diff"] != 0].to_string(index=False))

    gmap = dict(zip(fy["iso3"], fy["g_commit"]))
    p["rel"] = p["year"] - p["iso3"].map(gmap)
    d = p[(p.treat == 1) & p.rel.between(-5, 4)].copy()
    print("\nmain sample (commitment-dated): N=%d units=%d" % (len(d), d.iso3.nunique()))

    X0 = fe_design(d)
    D = np.column_stack([((d.rel == k).astype(float)).values for k in REL])
    b, se = cluster_ols(d.y.values, np.column_stack([X0, D]), d.iso3.values)
    k0 = X0.shape[1]
    out = pd.DataFrame({"k": REL, "att": b[k0:], "se": se[k0:]})
    print("\n[A] TWFE event study (commitment-dated)")
    print(out.round(2).to_string(index=False))
    out.to_csv(OUT / "replicate_main_twfe_commit.csv", index=False)

    d["post"] = (d.rel >= 0).astype(float)
    b2, se2 = cluster_ols(d.y.values, np.column_stack([X0, d.post.values]), d.iso3.values)
    pd.DataFrame({"coef": [b2[k0]], "se": [se2[k0]]}).to_csv(
        OUT / "replicate_static_did_commit.csv", index=False)
    print("\n[B] static TWFE DiD, same sample: %.2f (se %.2f)" % (b2[k0], se2[k0]))

    # Joint pre-trend test: same procedure and columns as res_p2_joint_tests.csv
    pre = [f"ev_m{abs(k)}" for k in range(-5, 0) if k != -1]
    evc = [f"ev_{'m' if k < 0 else 'p'}{abs(k)}" for k in range(-5, 5) if k != -1]
    for k in range(-5, 5):
        if k == -1:
            continue
        d[f"ev_{'m' if k < 0 else 'p'}{abs(k)}"] = ((d.rel == k).astype(int))
    m = smf.ols("y ~ " + " + ".join(evc) + " + C(iso3) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.iso3})
    R = np.zeros((len(pre), len(m.params)))
    for i, c in enumerate(pre):
        R[i, list(m.params.index).index(c)] = 1
    chi = m.wald_test(R, scalar=True)
    f = m.wald_test(R, scalar=True, use_f=True)
    df1 = int(f.df_num) if hasattr(f, "df_num") else 4
    df2 = int(f.df_denom) if hasattr(f, "df_denom") else -1
    jt = pd.DataFrame([{
        "setting": "C1_commitment_dated",
        "stat_chi2_4": round(float(chi.statistic), 4),
        "df1": df1, "chi2_p": round(float(chi.pvalue), 6),
        "stat": round(float(f.statistic), 4),
        "df2": df2, "F_p": round(float(f.pvalue), 6),
        "lead_k_minus2": round(float(m.params["ev_m2"]), 4),
        "lead_k_minus2_p": round(pval(m.params["ev_m2"], m.bse["ev_m2"]), 6),
        "t0": round(float(m.params["ev_p0"]), 4), "n": int(m.nobs)}])
    jt.to_csv(OUT / "res_joint_tests_commit.csv", index=False, encoding="utf-8-sig")
    print("\n[C] joint pre-trend test (leads k = -5..-2, chi2(4))")
    print(jt.to_string(index=False))

    if args.robust:
        run_bjs(d[["iso3", "year", "y", "rel"]].copy(), OUT)
        run_wcb(d, OUT)
    print("\nSAVED to %s" % OUT)


if __name__ == "__main__":
    main()
