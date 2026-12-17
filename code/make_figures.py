# -*- coding: utf-8 -*-
"""
P2 图件生成（2026-12-04 二轮补 Y-7）。
从包内 CSV 生成 Figure A1（主设定事件研究）与 Figure A2（比较设计 t0/t4 对照）。
输出：Figure_A1.png、Figure_A2.png（包内根目录）。
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------- Figure A1: 主设定事件研究 ----------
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
fig.savefig(f1, bbox_inches="tight")
plt.close(fig)

# ---------- Figure A2: 比较设计 t0/t4 ----------
diag = pd.read_csv(ROOT / "res_p2_identification_diagnosis.csv")
cs = pd.read_csv(ROOT / "res_p2_cs_notyettreated_agg.csv")
cs_r = cs[(cs.engine == "R_did_aggte_official") & (cs.t.isin([0, 4]))]

names = ["S1 Main", "S1 LMIC", "NT-A", "CS not-yet", "NT-B"]
t0 = [28.70, 22.79, -21.76, -3.74, 31.81]
t4 = [134.82, 113.46, -242.59, -2.63, np.nan]
x = np.arange(len(names))
w = 0.36
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.axhline(0, color="#888888", lw=0.8)
b1 = ax.bar(x - w/2, t0, w, label="t0", color="#1f4e79")
b2 = ax.bar(x + w/2, [v if not np.isnan(v) else 0 for v in t4], w,
            label="t4 (NT-B: static DiD, shown at t0)", color="#c0504d")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=18, ha="right")
ax.set_ylabel("Coefficient (US$ per capita)")
ax.set_title("Figure A2. Estimates across comparison designs in Table 2")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
f2 = ROOT / "Figure_A2.png"
fig.savefig(f2, bbox_inches="tight")
plt.close(fig)

print(f"SAVED {f1.name} and {f2.name}")
