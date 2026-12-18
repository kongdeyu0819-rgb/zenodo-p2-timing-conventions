# -*- coding: utf-8 -*-
"""M-1：把联合前趋势检验统计量（χ²(4) 与 F(4,25)，及精确 p）落盘。

diagnose_original_identification.py 用 wald_test 默认 use_f=False 返回 χ²(4)，
正文原写“F=7.60”误标分布；本脚本用同一数据与设定重算，同时输出 χ² 与 F 两种
统计量与精确 p，落盘 res_p2_joint_tests.csv，供正文标注 χ²(4) 使用。
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path
from math import erf, sqrt

OUT = Path(__file__).resolve().parents[1]
BASE = Path(r"D:\D\我的论文\全球卫生新博士课题\WHO协作注册程序与中低收入国家药品注册时滞：2013–2026事件史分析/data")
FIRST = Path(r"D:\D\我的论文\新设计全球卫生\课题一预研与课题二审计_2026-11-25\output\gcdf_health_recipient_first_start_year.csv")


def pval(b, se):
    return 2 * (1 - 0.5 * (1 + erf(abs(b / se) / sqrt(2))))


first = pd.read_csv(FIRST)
fmap = dict(zip(first["Recipient ISO-3"], first.first_start_year))
h = pd.read_csv(BASE / "wb_che_pc.csv")
h["first_year"] = h.iso3.map(fmap)
h["treat"] = np.where(h.first_year.between(2013, 2019), 1,
                      np.where(h.first_year.isna(), 0, np.nan))
h = h[h.treat.notna() & h.year.between(2010, 2023)].rename(
    columns={"value": "y"}).dropna(subset=["y"]).copy()
h["rel"] = np.where(h.treat == 1, h.year - h.first_year, np.nan)

pre = [f"ev_m{abs(k)}" for k in range(-5, 0) if k != -1]
evc = [f"ev_{'m' if k < 0 else 'p'}{abs(k)}" for k in range(-5, 5) if k != -1]
for k in range(-5, 5):
    if k == -1:
        continue
    h[f"ev_{'m' if k < 0 else 'p'}{abs(k)}"] = ((h.treat == 1) & (h.rel == k)).astype(int)

rows = []
for tag, d in [("S1_main", h[h.rel.between(-5, 4)].copy()),
               ("S2_add_never_treated", h[(h.treat == 0) | h.rel.between(-5, 4)].copy())]:
    m = smf.ols("y ~ " + " + ".join(evc) + " + C(iso3) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.iso3})
    R = np.zeros((len(pre), len(m.params)))
    for i, c in enumerate(pre):
        R[i, list(m.params.index).index(c)] = 1
    chi = m.wald_test(R, scalar=True)
    f = m.wald_test(R, scalar=True, use_f=True)
    t0 = m.params["ev_p0"]
    # df1/df2 取 statsmodels wald_test 的实际自由度，不硬编码
    df1 = int(f.df_num) if hasattr(f, "df_num") else 4
    df2 = int(f.df_denom) if hasattr(f, "df_denom") else -1
    rows.append({
        "setting": tag, "stat_chi2_4": round(float(chi.statistic), 4),
        "df1": df1, "chi2_p": round(float(chi.pvalue), 6),
        "stat": round(float(f.statistic), 4),
        "df2": df2,
        "F_p": round(float(f.pvalue), 6),
        "lead_k_minus2": round(float(m.params["ev_m2"]), 4),
        "lead_k_minus2_p": round(pval(m.params["ev_m2"], m.bse["ev_m2"]), 6),
        "t0": round(float(t0), 4), "n": int(m.nobs)})

df = pd.DataFrame(rows)
df.to_csv(OUT / "res_p2_joint_tests.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("SAVED", OUT / "res_p2_joint_tests.csv")
