# -*- coding: utf-8 -*-
"""C-4：用 20 国 LMIC 子样本重跑 S1 事件研究，并把 26 国主面板纳入复现包。

输入（原始口径，与主表 Table 1 完全一致：现价美元、国家/年份双 FE、国家聚类）：
  1) WHO.../data/wb_che_pc.csv                （现价美元，人均卫生支出）
  2) 课题一预研.../output/gcdf_health_recipient_first_start_year.csv
LMIC 20 国名单取自包内 p2_panel_main.csv 的 treat=1 国家（即剔除 6 个高收入国 ATG/BHS/BRB/CHL/OMN/TTO 后的受援国）。

输出：
  p2_panel_primary.csv        现价美元主面板（含 26 处理国 + 对照国），供 Table 1 冷启动重建
  res_p2_lmic_only.csv        20 国 LMIC 事件研究（β_k / SE / CI / p / 联合前趋势 / MDE / n）
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path
from math import erf, sqrt

# OUT = 脚本所在目录的父目录（scripts/ 的上级）；冷启动时脚本复制至干净目录的 scripts/ 下即可独立运行
OUT = Path(__file__).resolve().parent.parent
BASE = Path(r"D:\D\我的论文\全球卫生新博士课题\WHO协作注册程序与中低收入国家药品注册时滞：2013–2026事件史分析/data")
FIRST = Path(r"D:\D\我的论文\新设计全球卫生\课题一预研与课题二审计_2026-11-25\output\gcdf_health_recipient_first_start_year.csv")
HIGH_INCOME = {"ATG", "BHS", "BRB", "CHL", "OMN", "TTO"}
# LMIC 20 国固定名单（26 个处理国剔除 6 个高收入经济体），硬编码以便冷启动不依赖第二份面板
LMIC_20 = {"BFA", "BIH", "BOL", "COL", "CUB", "DOM", "GMB", "KAZ", "LBN", "MNE",
           "PAN", "SLV", "STP", "SUR", "SYR", "TKM", "TUR", "UKR", "VEN", "ZAF"}


def pval(b, se):
    if se == 0 or np.isnan(se):
        return np.nan
    return 2 * (1 - 0.5 * (1 + erf(abs(b / se) / sqrt(2))))


def build():
    first = pd.read_csv(FIRST)
    fmap = dict(zip(first["Recipient ISO-3"], first.first_start_year))
    w = pd.read_csv(BASE / "wb_che_pc.csv").rename(columns={"value": "y"})
    w["first_year"] = w.iso3.map(fmap)
    w["treat"] = np.where(
        w.first_year.between(2013, 2019), 1,
        np.where(w.first_year.isna(), 0, np.nan),
    )
    w = w[w.treat.notna() & w.year.between(2010, 2023)].dropna(subset=["y"]).copy()
    w["rel"] = w.year - w.first_year
    return w


def event_study(h):
    d = h[h.rel.between(-5, 4)].copy()
    ks = [k for k in range(-5, 5) if k != -1]
    cols = []
    for k in ks:
        c = f"ev_m{abs(k)}" if k < 0 else f"ev_p{k}"
        d[c] = ((d.treat == 1) & (d.rel == k)).astype(int)
        cols.append(c)
    pre = [f"ev_m{abs(k)}" for k in range(-5, 0) if k != -1]
    m = smf.ols("y ~ " + " + ".join(cols) + " + C(iso3) + C(year)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d.iso3})
    R = np.zeros((len(pre), len(m.params)))
    for i, c in enumerate(pre):
        R[i, list(m.params.index).index(c)] = 1
    chi = m.wald_test(R, scalar=True)
    f = m.wald_test(R, scalar=True, use_f=True)
    jstat, jp = float(chi.statistic), float(chi.pvalue)
    fstat, fp = float(f.statistic), float(f.pvalue)
    rows = []
    for k, c in zip(ks, cols):
        b, se = m.params[c], m.bse[c]
        rows.append({"k": k, "coef": round(b, 4), "se": round(se, 4),
                     "ci_low": round(b - 1.96 * se, 4), "ci_high": round(b + 1.96 * se, 4),
                     "p": round(pval(b, se), 6), "mde80": round(2.8 * se, 4),
                     "n": int(m.nobs), "n_countries": int(d.iso3[d.treat == 1].nunique()),
                     "joint_chi2_4": round(jstat, 4) if k == ks[0] else None,
                     "joint_chi2_p": round(jp, 6) if k == ks[0] else None,
                     "joint_F_4_N": round(fstat, 4) if k == ks[0] else None,
                     "joint_F_p": round(fp, 6) if k == ks[0] else None})
    return rows


def main():
    primary = OUT / "p2_panel_primary.csv"
    if primary.exists():
        # 冷启动路径：只依赖包内面板，不读包外绝对路径
        w = pd.read_csv(primary)
        print(f"LOAD p2_panel_primary.csv (包内)  shape={w.shape}")
    else:
        # 首次构建：从包外原始数据生成面板（仅当包内面板缺失时）
        w = build()
        w.to_csv(primary, index=False, encoding="utf-8-sig")
        print(f"BUILD p2_panel_primary.csv from source  shape={w.shape}")
    w26 = w[(w.treat == 1) | (w.treat == 0)].copy()
    print(f"主面板 shape={w26.shape}  "
          f"treat_countries={w26.loc[w26.treat == 1, 'iso3'].nunique()}")

    cols = ["k", "coef", "se", "ci_low", "ci_high", "p", "mde80", "n", "n_countries",
            "joint_chi2_4", "joint_chi2_p", "joint_F_4_N", "joint_F_p"]

    # 26 国（主表口径复现核对）
    r26 = event_study(w26)
    df26 = pd.DataFrame(r26)[cols]
    df26.insert(0, "sample", "adopters_26")
    print("\n=== 26 国主表核对（应与 Table 1 一致） ===")
    print(df26[df26.k.isin([0, 2, 4])][["sample", "k", "coef", "se", "p", "n"]].to_string(index=False))

    # 20 国 LMIC
    w20 = w[w.iso3.isin(LMIC_20)].copy()
    r20 = event_study(w20)
    df20 = pd.DataFrame(r20)[cols]
    df20.insert(0, "sample", "lmic_adopters_20")
    print("\n=== 20 国 LMIC 重估 ===")
    print(df20[["k", "coef", "se", "p", "joint_chi2_p", "joint_F_p", "n", "n_countries"]].to_string(index=False))

    out = pd.concat([df26, df20], ignore_index=True)
    out.to_csv(OUT / "res_p2_lmic_only.csv", index=False, encoding="utf-8-sig")
    print(f"\nSAVED {OUT / 'res_p2_lmic_only.csv'}")


if __name__ == "__main__":
    main()
