# -*- coding: utf-8 -*-
"""
P2 图件生成（2026-12-18 框架重构版）。
Figure A1：跨国事件研究九期系数（res_p2_ORIGINAL_EXACT_replication.csv）。
Figure A2：比较设计 t0/t4 对照，全部数值从结果 CSV 读取，无硬编码；
           CS 两池取自 cs26.R 输出（cs26_notyettreated_dynamic.csv / cs26_nevertreated_dynamic.csv）。
输出：Figure_A1.png、Figure_A2.png（论文P2 根目录）。
2026-12-18 合规清理：输出 300 dpi，savefig 去 Software 文本块；数据、坐标、配色、标注、figsize 不变。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 9, "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------- Figure A1: cross-country event study ----------
d = pd.read_csv(ROOT / "res_p2_ORIGINAL_EXACT_replication.csv")
d = d[d.version.astype(str).str.startswith("A_no_whitelist")].copy()
d = d[d.term.astype(str).str.match(r"t[+-]?\d+$")].copy()
d["k"] = d.term.astype(str).str.replace("t", "", regex=False).str.replace("+", "", regex=False).astype(int)
d = d[d.k.between(-5, 4)].sort_values("k")
k = d.k.values.astype(float)
co = d.coef.values.astype(float)
lo = co - 1.96 * d.se.values.astype(float)
hi = co + 1.96 * d.se.values.astype(float)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.axhline(0, color="#888888", lw=0.8, ls="--")
ax.axvline(-0.5, color="#888888", lw=0.8, ls=":")
ax.errorbar(k, co, yerr=[co - lo, hi - co], fmt="o", color="#1f4e79",
            ecolor="#7f9fbf", elinewidth=1.4, capsize=3, markersize=4.5)
ax.set_xlim(-5.4, 4.4)
ax.set_xticks(range(-5, 5))
ax.set_xlabel("Years relative to implementation (k)")
ax.set_ylabel("Coefficient (US$ per capita)")
ax.set_title("Figure A1. Main event study (26 countries, 244 country-years)")
ax.annotate("baseline k = −1", xy=(-0.5, ax.get_ylim()[0]), xytext=(-3.4, ax.get_ylim()[0] + 12),
            fontsize=8, color="#666666")
fig.tight_layout()
f1 = ROOT / "Figure_A1.png"
fig.savefig(f1, bbox_inches="tight", metadata={"Software": None})
plt.close(fig)

# ---------- Figure A2: comparison designs at t0/t4 (all values read from CSV) ----------
twfe = pd.read_csv(ROOT / "reident_2026-12-04" / "replicate_main_twfe.csv").set_index("k")
lmic = pd.read_csv(ROOT / "res_p2_lmic_only.csv")
lmic = lmic[lmic["sample"] == "lmic_adopters_20"].set_index("k")
nt = pd.read_csv(ROOT / "res_p2_never_treated_variants.csv").set_index("variant")
cs_nyt = pd.read_csv(ROOT / "reident_2026-12-04" / "cs26_notyettreated_dynamic.csv").set_index("k")
cs_nv = pd.read_csv(ROOT / "reident_2026-12-04" / "cs26_nevertreated_dynamic.csv").set_index("k")
twfe_pool = pd.read_csv(ROOT / "res_p2_twfe.csv")
ntb = float(twfe_pool.loc[twfe_pool["pool"] == "all_nonmain", "coef"].iloc[0])

names = ["S1 Main", "S1 LMIC", "NT-A", "CS not-yet", "CS never-treated", "NT-B (static)"]
t0 = [
    float(twfe.loc[0, "att"]),
    float(lmic.loc[0, "coef"]),
    float(nt.loc["NT-A", "post_t0"]),
    float(cs_nyt.loc[0, "att"]),
    float(cs_nv.loc[0, "att"]),
    ntb,
]
t4 = [
    float(twfe.loc[4, "att"]),
    float(lmic.loc[4, "coef"]),
    float(nt.loc["NT-A", "post_t4"]),
    float(cs_nyt.loc[4, "att"]),
    float(cs_nv.loc[4, "att"]),
    np.nan,
]
print("A2 t0:", [round(v, 2) for v in t0])
print("A2 t4:", [None if np.isnan(v) else round(v, 2) for v in t4])

x = np.arange(len(names))
w = 0.36
fig, ax = plt.subplots(figsize=(7.6, 3.9))
ax.axhline(0, color="#888888", lw=0.8)
ax.bar(x - w / 2, t0, w, label="t0", color="#1f4e79")
ax.bar(x + w / 2, [v if not np.isnan(v) else 0 for v in t4], w,
       label="t4 (NT-B: static DiD, shown at t0)", color="#c0504d")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=18, ha="right")
ax.set_ylabel("Coefficient (US$ per capita)")
ax.set_title("Figure A2. Estimates across comparison designs (Tables 3, 5 and A7)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
f2 = ROOT / "Figure_A2.png"
fig.savefig(f2, bbox_inches="tight", metadata={"Software": None})
plt.close(fig)

print(f"SAVED {f1.name} and {f2.name}")
