# -*- coding: utf-8 -*-
"""
原样复现历史对话 line 1448 / 1452 的一次性 python -c 命令。
目的：验证 +28.7 -> +134.8、伪政策 p=0.705 这组数字是否在原始口径下真实可复现。
铁律：本脚本不修改任何口径、不做"改进"，只把当时的命令落盘并输出 CSV。
输入文件（全部为原始路径，未改动）：
  1) WHO.../data/wb_che_pc.csv
  2) 课题一预研与课题二审计_2026-11-25/output/gcdf_health_recipient_first_start_year.csv
  3) 全球卫生新博士课题/数据/processed/dualchain_dest_panel.csv
输出：
  res_p2_ORIGINAL_EXACT_replication.csv
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path
from math import erf, sqrt

B = r"D:\D\我的论文\全球卫生新博士课题"
FIRST = r"D:\D\我的论文\新设计全球卫生\课题一预研与课题二审计_2026-11-25\output\gcdf_health_recipient_first_start_year.csv"
BASE = Path(B) / "WHO协作注册程序与中低收入国家药品注册时滞：2013–2026事件史分析/data"
OUT = Path(__file__).resolve().parents[1]


def pval(b, se):
    return 2 * (1 - 0.5 * (1 + erf(abs(b / se) / sqrt(2))))


def build_h(whitelist=None):
    first = pd.read_csv(FIRST)
    fmap = dict(zip(first["Recipient ISO-3"], first.first_start_year))
    h = pd.read_csv(BASE / "wb_che_pc.csv")
    if whitelist is not None:
        h = h[h.iso3.isin(whitelist)].copy()
    h["first_year"] = h.iso3.map(fmap)
    h["treat"] = np.where(
        h.first_year.between(2013, 2019), 1,
        np.where(h.first_year.isna(), 0, np.nan),
    )
    h = h[h.treat.notna() & h.year.between(2010, 2023)].rename(
        columns={"value": "y"}
    ).dropna(subset=["y"]).copy()
    h["rel"] = h.year - h.first_year
    return h


def event_study(h):
    h2 = h[h.rel.between(-5, 4)].copy()
    for c in range(-5, 5):
        if c == -1:
            continue
        h2[f"ev_m{abs(c)}" if c < 0 else f"ev_p{c}"] = (
            (h2.treat == 1) & (h2.rel == c)
        ).astype(int)
    evc = [(f"ev_m{abs(c)}" if c < 0 else f"ev_p{c}") for c in range(-5, 5) if c != -1]
    m = smf.ols("y ~ " + " + ".join(evc) + " + C(iso3) + C(year)", data=h2).fit(
        cov_type="cluster", cov_kwds={"groups": h2.iso3}
    )
    rows = []
    for c, col in zip([c for c in range(-5, 5) if c != -1], evc):
        b, se = m.params[col], m.bse[col]
        rows.append({"k": c, "coef": b, "se": se, "p": pval(b, se)})
    return rows, len(h2)


def placebo(h):
    pl = h[h.year.between(2010, 2018)].copy()
    pl["fake"] = ((pl.first_year >= 2018) & pl.first_year.notna()).astype(int) * pl.treat
    pl["fake_did"] = pl.fake * (pl.year >= 2016).astype(int)
    if pl["fake_did"].sum() == 0:
        return None
    mm = smf.ols("y ~ fake_did + C(iso3) + C(year)", data=pl).fit(
        cov_type="cluster", cov_kwds={"groups": pl.iso3}
    )
    b, se = mm.params["fake_did"], mm.bse["fake_did"]
    return {"coef": b, "se": se, "p": pval(b, se)}


rows_all = []
# ---- 版本 A：line 1448，无白名单 ----
hA = build_h()
esA, nA = event_study(hA)
plA = placebo(hA)
print("=== A 无白名单 (line 1448) ===")
print("n_events_sample", nA, "treated_countries", hA[hA.treat == 1].iso3.nunique(),
      "control_countries", hA[hA.treat == 0].iso3.nunique())
for r in esA:
    print(f"  t{r['k']:+d}: {r['coef']:+.4f} (se {r['se']:.4f}, p {r['p']:.4f})")
    rows_all.append({"version": "A_no_whitelist", "term": f"t{r['k']:+d}",
                     "coef": r["coef"], "se": r["se"], "p": r["p"]})
print("  placebo2016:", plA)
if plA:
    rows_all.append({"version": "A_no_whitelist", "term": "placebo2016",
                     "coef": plA["coef"], "se": plA["se"], "p": plA["p"]})

# ---- 版本 B：line 1452，204 国白名单净化 ----
panel = pd.read_csv(Path(B) / "数据/processed/dualchain_dest_panel.csv", low_memory=False)
valid = set(panel.dest_iso3.unique())
hB = build_h(valid)
esB, nB = event_study(hB)
plB = placebo(hB)
print("=== B 204国白名单净化 (line 1452) ===")
print("n_events_sample", nB, "treated_countries", hB[hB.treat == 1].iso3.nunique(),
      "control_countries", hB[hB.treat == 0].iso3.nunique(), "panel_n", len(hB))
for r in esB:
    print(f"  t{r['k']:+d}: {r['coef']:+.4f} (se {r['se']:.4f}, p {r['p']:.4f})")
    rows_all.append({"version": "B_204country_whitelist", "term": f"t{r['k']:+d}",
                     "coef": r["coef"], "se": r["se"], "p": r["p"]})
print("  placebo2016:", plB)
if plB:
    rows_all.append({"version": "B_204country_whitelist", "term": "placebo2016",
                     "coef": plB["coef"], "se": plB["se"], "p": plB["p"]})

# ---- 静态 DID（line 1452 的 -246） ----
hB2 = hB.copy()
hB2["post"] = ((hB2.first_year.notna()) & (hB2.year >= hB2.first_year)).astype(int)
hB2["did"] = hB2.treat * hB2.post
mD = smf.ols("y ~ did + C(iso3) + C(year)", data=hB2).fit(
    cov_type="cluster", cov_kwds={"groups": hB2.iso3}
)
b, se = mD.params["did"], mD.bse["did"]
print(f"=== B 静态DID: coef={b:+.4f} se={se:.4f} p={pval(b,se):.6f} ===")
rows_all.append({"version": "B_204country_whitelist", "term": "static_did",
                 "coef": b, "se": se, "p": pval(b, se)})

out = OUT / "res_p2_ORIGINAL_EXACT_replication.csv"
pd.DataFrame(rows_all).to_csv(out, index=False, encoding="utf-8-sig")
print("SAVED", out)
