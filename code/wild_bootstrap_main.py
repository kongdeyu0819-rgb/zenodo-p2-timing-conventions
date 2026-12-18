# -*- coding: utf-8 -*-
"""B-2：S1 主设定的 wild cluster bootstrap-t（cluster = 国家，B = 1999）。

方法说明（为何用 bootstrap-t 而非删列受限残差法）：
本设计是“处理国-only + 双向 FE + 全套事件虚拟变量”，设计矩阵结构性秩亏
（rank 47 < 48：每个国家在每个相对期恰有一个观测，事件虚拟变量之和与
国家/年份 FE 存在精确线性依赖）。因此：
  - 删列施加 beta_k = 0 不改变列空间，受限残差仍含该系数信号；
  - 直接对完整残差做符号翻转后比较 |beta*| 与 0，beta* 的中心是 beta_hat
    而不是 0，得到的 p 值无意义。
故采用 Cameron–Gelbach–Miller 的 wild cluster bootstrap-t（studentized,
centered）版本：

  y*_i = X_i beta_hat + w_g(i) u_hat_i,  w_g ~ Rademacher(+1, -1)
  beta*_k, se*_k 用同一 cluster-robust 估计器重估；
  t*_k = (beta*_k - beta_hat_k) / se*_k,   t_hat_k = beta_hat_k / se_hat_k；
  p = (1 + #{|t*_k| >= |t_hat_k|}) / (B + 1)。

tau* 以 beta_hat 为中心，度量的正是“在聚类扰动下偏离估计值的抽样波动”，
与解析 t 统计量同一标尺，适用于秩亏设计与小聚类数。
输出：res_p2_wildboot.csv；并输出 HonestDiD 主设定所需系数与协方差矩阵。
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from pathlib import Path

OUT = Path(r"D:\D\我的论文\新设计全球卫生\论文P2")
B = 1999
SEED = 20261203
EVC = ["ev_m5", "ev_m4", "ev_m3", "ev_m2", "ev_p0", "ev_p1", "ev_p2", "ev_p3", "ev_p4"]
KS = [-5, -4, -3, -2, 0, 1, 2, 3, 4]


def load():
    d = pd.read_csv(OUT / "p2_panel_primary.csv")
    d = d[(d.treat == 1) & d.rel.between(-5, 4)].copy()
    for k in KS:
        c = f"ev_m{abs(k)}" if k < 0 else f"ev_p{k}"
        d[c] = (d.rel == k).astype(int)
    return d


def main():
    d = load()
    formula = "y ~ " + " + ".join(EVC) + " + C(iso3) + C(year)"
    m = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d.iso3})

    X = np.asarray(m.model.exog, dtype=float)
    fitted = np.asarray(m.fittedvalues, dtype=float)
    resid = np.asarray(m.resid, dtype=float)
    groups = d.iso3.values
    uniq, gid = np.unique(groups, return_inverse=True)
    n_g = len(uniq)
    n, p = X.shape
    XtX_pinv = np.linalg.pinv(X.T @ X)
    M = XtX_pinv @ X.T                      # beta = M @ y
    col = {c: list(m.model.exog_names).index(c) for c in EVC}
    # 校验 numpy 重估与 statsmodels 一致
    beta_chk = M @ d.y.values
    for c in EVC:
        assert abs(beta_chk[col[c]] - m.params[c]) < 1e-6, (c, beta_chk[col[c]], m.params[c])

    # 预存每个聚类的 X 切片（按 gid 排序加速）
    order = np.argsort(gid)
    Xs, gs = X[order], gid[order]
    bounds = np.searchsorted(gs, np.arange(n_g + 1))
    slices = [Xs[bounds[g]:bounds[g + 1]] for g in range(n_g)]

    rng = np.random.default_rng(SEED)
    tstars = {0: [], 2: [], 4: []}
    for b in range(B):
        w = rng.choice([-1.0, 1.0], size=n_g)
        ystar = fitted + w[gid] * resid
        beta = M @ ystar
        ures = ystar - X @ beta
        S = np.zeros((p, p))
        for g in range(n_g):
            sg = slices[g].T @ ures[bounds[g]:bounds[g + 1]]   # X_g' u_g, 形状 p
            S += np.outer(sg, sg)
        V = XtX_pinv @ S @ XtX_pinv                            # cluster-robust p×p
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
        rows.append({"k": k, "coef": round(beta_hat, 4),
                     "se_cluster": round(se_hat, 4), "t_hat": round(t_hat, 4),
                     "p_analytic": round(float(m.pvalues[c]), 6),
                     "p_wildboot_t": round(float(pboot), 6), "B": B,
                     "t_star_mean": round(float(arr.mean()), 4),
                     "t_star_sd": round(float(arr.std()), 4),
                     "n": int(m.nobs), "n_clusters": n_g})
        print(f"k={k:+d}: coef={beta_hat:+.4f} se={se_hat:.4f} t_hat={t_hat:.3f} "
              f"p_analytic={m.pvalues[c]:.4f} p_wildboot_t={pboot:.4f} "
              f"t* mean={arr.mean():+.3f} sd={arr.std():.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "res_p2_wildboot.csv", index=False, encoding="utf-8-sig")
    print("SAVED", OUT / "res_p2_wildboot.csv")

    order_cols = EVC
    V = m.cov_params().loc[order_cols, order_cols].values
    coefs = pd.DataFrame({"k": KS, "betahat": [m.params[c] for c in order_cols]})
    coefs.to_csv(OUT / "_hd_main_coefs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(V, index=order_cols, columns=order_cols).to_csv(
        OUT / "_hd_main_sigma.csv", encoding="utf-8-sig")
    print("SAVED _hd_main_coefs.csv / _hd_main_sigma.csv")


if __name__ == "__main__":
    main()
