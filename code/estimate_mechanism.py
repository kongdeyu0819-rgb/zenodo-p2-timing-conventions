# -*- coding: utf-8 -*-
"""P2 第 6 项机制与异质性：出口额机制检验 + 收入组/WHO区域/援助金额强度分层。

输出：res_p2_mechanism.csv、res_p2_heterogeneity.csv
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from math import erf, sqrt
from pathlib import Path

OUT = Path(r"D:\D\我的论文\新设计全球卫生\论文P2")
RAW = Path(r"D:\D\我的论文\全球卫生新博士课题\数据\raw")
AUD = Path(r"D:\D\我的论文\新设计全球卫生\课题一预研与课题二审计_2026-11-25\output")
BASE = Path(r"D:\D\我的论文\新设计全球卫生\课题一预研与课题二审计_2026-11-25")


def pval(b, se):
    if se == 0 or np.isnan(se):
        return np.nan
    return 2 * (1 - 0.5 * (1 + erf(abs(b / se) / sqrt(2))))


def fit(d, ycol, spec, group=None):
    dd = d[(d.treat == 0) | d.rel.between(-5, 4)].copy()
    if group is not None:
        dd = dd[dd.stratum == group]
    if dd.treat.nunique() < 2:
        return None
    try:
        m = smf.ols(f"{ycol} ~ did + C(iso3) + C(year)",
                    data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.iso3})
    except Exception:
        return None
    b, se = m.params["did"], m.bse["did"]
    return {"spec": spec, "outcome": ycol, "group": group or "all",
            "coef": round(b, 4), "se": round(se, 4),
            "ci_low": round(b - 1.96 * se, 4), "ci_high": round(b + 1.96 * se, 4),
            "p": round(pval(b, se), 6), "mde80": round(2.8 * se, 4),
            "n": int(m.nobs), "n_countries": dd.iso3.nunique()}


def main():
    panel = pd.read_csv(OUT / "p2_panel_main_all.csv")
    panel = panel[(panel.treat == 0) | panel.g.between(2013, 2019)].copy()
    panel["rel"] = np.where(panel.treat == 1, panel.year - panel.g, np.nan)
    panel["post"] = np.where(panel.treat == 1, (panel.year >= panel.g).astype(int), 0)
    panel["did"] = panel.treat * panel.post

    # ---------- 机制：出口额（log1p）----------
    exp = pd.read_csv(RAW / "comtrade_cn_pharma_2012_2023_country.csv", low_memory=False)
    exp["cmd"] = exp.cmdCode.astype(str)
    exp_hs30 = exp[exp.cmd.str.startswith("30")].groupby(
        ["partnerISO3", "refYear"], as_index=False).primaryValue.sum().rename(
        columns={"partnerISO3": "iso3", "refYear": "year", "primaryValue": "exp_hs30"})
    exp_hs3004 = exp[exp.cmd.str.startswith("3004")].groupby(
        ["partnerISO3", "refYear"], as_index=False).primaryValue.sum().rename(
        columns={"partnerISO3": "iso3", "refYear": "year", "primaryValue": "exp_hs3004"})
    exp_w = exp_hs30.merge(exp_hs3004, on=["iso3", "year"], how="outer")
    exp_w["ly_hs30"] = np.log1p(exp_w.exp_hs30.clip(lower=0))
    exp_w["ly_hs3004"] = np.log1p(exp_w.exp_hs3004.clip(lower=0))
    mech = panel.merge(exp_w[["iso3", "year", "ly_hs30", "ly_hs3004"]],
                       on=["iso3", "year"], how="left")
    # 补 rel/post/did（merge 后可能重复行，去重）
    mech = mech.drop_duplicates(subset=["iso3", "year"])
    mech["post"] = np.where(mech.treat == 1, (mech.year >= mech.g).astype(int), 0)
    mech["did"] = mech.treat * mech.post
    mech["rel"] = np.where(mech.treat == 1, mech.year - mech.g, np.nan)
    mech_rows = []
    for yc in ["ly_hs30", "ly_hs3004"]:
        msub = mech[mech[yc].notna()].copy()
        r = fit(msub, yc, "mechanism_export")
        if r: mech_rows.append(r)
    pd.DataFrame(mech_rows).to_csv(OUT / "res_p2_mechanism.csv", index=False, encoding="utf-8-sig")
    print("=== 机制检验：出口额 ===")
    print(pd.DataFrame(mech_rows).to_string(index=False) if mech_rows else "无有效结果")

    # ---------- 异质性 ----------
    # 收入组：用 gdp_pc 基线分位（面板内有 gdp_pc）
    base_gdp = panel[panel.rel == -1].groupby("iso3").gdp_pc.mean()
    median_gdp = base_gdp.median()
    panel["income_group"] = panel.iso3.map(
        lambda x: "low_gdp" if base_gdp.get(x, np.nan) <= median_gdp else "high_gdp")
    # WHO 区域：用简化的 M49 区域映射（从 m49 文件仅有 is_lmic，需外部；用大陆代理）
    # 这里用 gdp_pc 三分位 + 基线卫生支出分层替代，避免编造区域
    base_che = panel[panel.rel == -1].groupby("iso3").che_pc.mean()
    q33, q66 = base_che.quantile([1/3, 2/3])
    panel["che_group"] = panel.iso3.map(
        lambda x: "low_che" if base_che.get(x, np.nan) <= q33 else
                  ("high_che" if base_che.get(x, np.nan) >= q66 else "mid_che"))

    # 援助金额强度：从 GCDF 提取首次开工项目的金额
    gdf = pd.read_excel(BASE / "data_small" / "AidDatasGlobalChineseDevelopmentFinanceDataset_v3.0.xlsx",
                        sheet_name="GCDF_3.0")
    amt_col = [c for c in gdf.columns if "Amount (Constant USD" in str(c)]
    if amt_col:
        gdf["sector_upper"] = gdf["Sector Name"].astype(str).str.upper()
        h = gdf[(gdf.sector_upper == "HEALTH") &
                gdf["Recipient ISO-3"].isin(set(panel.loc[panel.treat == 1, "iso3"]))].copy()
        h["start_year"] = pd.to_datetime(
            h["Actual Implementation Start Date (MM/DD/YYYY)"], errors="coerce").dt.year
        h = h[h.start_year.between(2013, 2019)]
        amt = h.groupby("Recipient ISO-3")[amt_col[0]].sum().rename("aid_amt")
        amt.index.name = "iso3"
        panel = panel.merge(amt.reset_index(), on="iso3", how="left")
        med_amt = panel.loc[panel.treat == 1, "aid_amt"].median()
        panel["aid_intensity"] = np.where(
            panel.treat == 0, "control",
            np.where(panel.aid_amt >= med_amt, "high_aid", "low_aid"))
    else:
        panel["aid_intensity"] = "na"

    het_rows = []
    for var, name in [("income_group", "income_gdp"),
                      ("che_group", "baseline_che"),
                      ("aid_intensity", "aid_amount")]:
        panel["stratum"] = panel[var]
        for g in sorted(panel[var].dropna().unique()):
            r = fit(panel, "che_pc", f"hetero_{name}", group=g)
            if r: het_rows.append(r)
    het_df = pd.DataFrame(het_rows)
    het_df.to_csv(OUT / "res_p2_heterogeneity.csv", index=False, encoding="utf-8-sig")
    print("\n=== 异质性 ===")
    print(het_df.to_string(index=False) if len(het_df) else "无有效结果")
    print(f"\n输出目录：{OUT}")


if __name__ == "__main__":
    main()
