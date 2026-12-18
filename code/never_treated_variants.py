# -*- coding: utf-8 -*-
"""B-3 / C-2：统一 never-treated 三口径，命名 NT-A / NT-B / NT-C。

三套口径此前都叫 never-treated，但样本与系数不同：
  NT-A：S2 加 never-treated 对照（双 FE，事件研究），N=1711，k=-2 领先 +39.25，
        t0=-21.76，t4=-242.59，联合前趋势 χ²(4)=8.26 p=0.083。
        来源 res_p2_identification_diagnosis.csv（由 diagnose_original_identification.py 产出）。
  NT-B：all-non-main 池（130 国、2785 国年），未受援国作对照的 TWFE DiD，
        DiD=31.81 p=0.235，领先项联合 p=0.477。
        来源 res_p2_robustness.csv / res_p2_twfe.csv（由 estimate_robustness.py 产出）。
        注意：此口径 prep() 未传 treat_iso，130 国全入样，不是主设定的对照池，
        仅作口径对照，不得用其反证主设定。
  NT-C：never-treated 单事件研究（529 行），t0=-12.23，t4=-23.89，
        来源 res_p2_eventstudy.csv / Table A3（由 estimate_main.py 产出）。

输出：res_p2_never_treated_variants.csv，每个口径一行，含定义/样本/国家数/前趋势/处理后系数。
"""
import pandas as pd
from pathlib import Path

OUT = Path(r"D:\D\我的论文\新设计全球卫生\论文P2")


def get(path, filt_col, filt_val, k):
    d = pd.read_csv(OUT / path)
    r = d[(d[filt_col] == filt_val) & (d.k == k)]
    return float(r.coef.iloc[0]), float(r.p.iloc[0]), int(r.n.iloc[0])


rows = []

# NT-A
dA = pd.read_csv(OUT / "res_p2_identification_diagnosis.csv")
leadA = dA[(dA.setting.str.startswith("S2")) & (dA.k == -2)].iloc[0]
t0A, p0A, nA = get("res_p2_identification_diagnosis.csv", "setting",
                   "S2_加never_treated对照_双FE", 0)
t4A, p4A, _ = get("res_p2_identification_diagnosis.csv", "setting",
                  "S2_加never_treated对照_双FE", 4)
rows.append({
    "variant": "NT-A", "definition": "add never-treated recipients, two-way FE event study",
    "n_country_years": nA, "n_countries": "not separately reported",
    "lead_k_minus2": round(float(leadA.coef), 4), "lead_p": round(float(leadA.p), 4),
    "joint_pretrend_stat": "chi2(4)=8.26", "joint_pretrend_p": 0.083,
    "post_t0": round(t0A, 4), "post_t4": round(t4A, 4),
    "source": "res_p2_identification_diagnosis.csv"})

# NT-B
dB = pd.read_csv(OUT / "res_p2_robustness.csv")
jointB = dB[dB.term == "joint_lead_F"].iloc[0]
dT = pd.read_csv(OUT / "res_p2_twfe.csv")
twfeB = dT[dT.pool == "all_nonmain"].iloc[0]
rows.append({
    "variant": "NT-B", "definition": "all non-main pool (never-treated as controls), TWFE DiD",
    "n_country_years": int(jointB.n), "n_countries": int(jointB.n_countries),
    "lead_k_minus2": "not reported", "lead_p": "not reported",
    "joint_pretrend_stat": "joint lead test", "joint_pretrend_p": round(float(jointB.p), 6),
    "post_t0": round(float(twfeB.coef), 4), "post_t4": "not applicable (static DiD)",
    "source": "res_p2_robustness.csv; res_p2_twfe.csv"})

# NT-C
dC = pd.read_csv(OUT / "res_p2_eventstudy.csv")
subC = dC[dC.pool == "never_treated"]
c0 = subC[subC.k == 0].iloc[0]
c4 = subC[subC.k == 4].iloc[0]
leadC2 = subC[subC.k == -2].iloc[0]
nC = int(c0.n)
rows.append({
    "variant": "NT-C", "definition": "never-treated event study (34-country pool, Table A3)",
    "n_country_years": nC, "n_countries": int(c0.n_countries),
    "lead_k_minus2": round(float(leadC2.coef), 4), "lead_p": round(float(leadC2.p), 4),
    "joint_pretrend_stat": "not reported", "joint_pretrend_p": "not reported",
    "post_t0": round(float(c0.coef), 4), "post_t4": round(float(c4.coef), 4),
    "source": "res_p2_eventstudy.csv"})

df = pd.DataFrame(rows)
df.to_csv(OUT / "res_p2_never_treated_variants.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
print("\nSAVED", OUT / "res_p2_never_treated_variants.csv")
