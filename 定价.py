"""实践 3：Airline 燃油套保四个方案的蒙特卡洛估值。

口径（报告第 3 节有说明）：
- WTI 在风险中性测度下服从几何布朗运动，漂移为持有成本 b（期货贴水），波动率 sigma。
- b 由案例 p8「买 NYMEX 期货可把成本锁定在 104 美元/桶，时长 18 个月」反推：
  主口径把 104 当作 18 个月逐月均价的平均（strip），备用口径把 104 当作 18 个月后那一份期货的价格。
- 每月 21 个交易日，按日价取月平均价 A；款项在月末支付。
- 折现用案例表 7 的美国国债收益率，按期限线性插值，当连续复利用。
- UMG 的延期权用 Longstaff-Schwartz 最小二乘蒙特卡洛：每个延期决策点回归 UMG 继续合约的价值，为正就延期。
- 所有金额以 Airline 收到为正，单位美元/桶（每月 1 桶名义量）。

运行：conda 环境 ml，python 定价.py。输出写入 结果/。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent / "结果"
OUT.mkdir(exist_ok=True)

S0 = 110.87
DAYS = 21  # 每月交易日
MAX_M = 36
N_PATHS = 40_000
SEED = 20260711

# 案例表 7：2008-07-03 美国国债收益率
TENOR = np.array([1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 30])
YIELD = np.array([1.8577, 1.8534, 2.0895, 2.2749, 2.5371, 2.8898, 3.2892, 3.6897, 3.9905, 4.5358]) / 100


def r_of(t):
    return np.interp(t, TENOR, YIELD)


MONTHS = np.arange(1, MAX_M + 1)
T_PAY = MONTHS / 12
DF = np.exp(-r_of(T_PAY) * T_PAY)  # 月末付款的折现因子


def strip_avg(b, n_months=18):
    """持有成本为 b 时，前 n 个月逐月平均远期价格的平均。"""
    t = np.arange(1, n_months * DAYS + 1) / (12 * DAYS)
    return (S0 * np.exp(b * t)).mean()


B_STRIP = brentq(lambda b: strip_avg(b) - 104, -1, 1)
B_POINT = np.log(104 / S0) / 1.5


def simulate(sigma, b, n=N_PATHS, seed=SEED):
    rng = np.random.default_rng(seed)
    dt = 1 / (12 * DAYS)
    steps = MAX_M * DAYS
    z = rng.standard_normal((n // 2, steps), dtype=np.float32)
    z = np.concatenate([z, -z])  # 对偶变量
    logS = np.log(S0) + np.cumsum((b - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    S = np.exp(logS).reshape(n, MAX_M, DAYS)
    A = S.mean(axis=2)  # 月平均价
    S_end = S[:, :, -1]  # 月末价，作 LSM 回归的状态
    return A, S_end


# ---------- 各方案每月现金流（Airline 收到为正） ----------

def cf_scheme1(A):
    return A - 98


def cf_scheme2(A):
    return np.maximum(A - 110, 0) - np.maximum(100 - A, 0)


def cf_scheme3(A):
    return np.minimum(np.maximum(A - 85, 0), 5) - 2 * np.maximum(73 - A, 0)


def basis(x, extra=None):
    cols = [np.ones_like(x), x, x**2, x**3]
    if extra is not None:
        cols += [extra, extra**2, x * extra]
    return np.column_stack(cols)


def lsm_extendable(cf, S_end, base, max_m, extra_state=None, terminal_extra=None):
    """可延期合约：前 base 个月必然执行，之后每季度由 UMG 决定是否再延 3 个月。

    cf: (n, max_m) 每月现金流（已按路径算好，与是否延期无关的部分）
    extra_state: 决策点上额外的状态变量（方案四的缓冲余额），dict 月份 -> (n,)
    terminal_extra: 合约在某月末终止时额外支付给 Airline 的现金，dict 月份 -> (n,)
    返回：每条路径的现值（Airline 视角）、合约实际月数
    """
    n = cf.shape[0]
    disc = cf[:, :max_m] * DF[:max_m]
    decisions = list(range(base, max_m, 3))  # 在这些月末决定是否延期
    # 从最后一个决策点往回算。Y = 从该决策点之后（含延期部分和终止结算）折现到 0 时刻的价值
    last_end = max_m
    end_month = np.full(n, max_m)
    if terminal_extra is not None:
        Y = terminal_extra[max_m] * DF[max_m - 1]
    else:
        Y = np.zeros(n)
    for d in reversed(decisions):
        quarter = disc[:, d:d + 3].sum(axis=1)
        cont = quarter + Y  # 延期后 Airline 得到的（终止结算已含在 Y 里）
        stop = terminal_extra[d] * DF[d - 1] if terminal_extra is not None else np.zeros(n)
        # UMG 延期的条件：延期后 Airline 的价值 < 立刻终止时 Airline 的价值
        gain_umg = stop - cont
        x = S_end[:, d - 1] / S0
        X = basis(x, None if extra_state is None else extra_state[d])
        coef, *_ = np.linalg.lstsq(X, gain_umg, rcond=None)
        extend = X @ coef > 0
        Y = np.where(extend, cont, stop)
        end_month = np.where(extend, end_month, d)
        # 注意：若在 d 不延期，之后的决策无效，end_month 取最早的停止点
        end_month = np.where(~extend, d, end_month)
    pv = disc[:, :base].sum(axis=1) + Y
    return pv, end_month


def run_scheme4(A, S_end, base=12, max_m=36):
    """方案四：80/90 价差 + 两倍 65 卖权 + 缓冲账目。

    缓冲口径：月均价在 70–80 之间时，(A-70) 计入缓冲，余额上限 10；
    Airline 需支付时先用缓冲抵扣；合约终止时余额付给 Airline。
    """
    n = A.shape[0]
    cf = np.zeros((n, max_m))
    buf = np.zeros(n)
    buf_hist = {}
    for m in range(max_m):
        a = A[:, m]
        recv = np.minimum(np.maximum(a - 80, 0), 10)
        pay = 2 * np.maximum(65 - a, 0)
        use = np.minimum(buf, pay)
        buf = buf - use
        mid = (a > 70) & (a < 80)
        buf = np.where(mid, np.minimum(buf + (a - 70), 10), buf)
        cf[:, m] = recv - (pay - use)
        buf_hist[m + 1] = buf.copy()
    pv, end = lsm_extendable(cf, S_end, base, max_m, extra_state=buf_hist, terminal_extra=buf_hist)
    return pv, end


def run_all(sigma, b, seed=SEED):
    A, S_end = simulate(sigma, b, seed=seed)
    res = {}
    # 方案一
    pv1, end1 = lsm_extendable(cf_scheme1(A), S_end, base=6, max_m=18)
    res["方案一"] = (pv1, end1)
    # 方案二
    pv2 = (cf_scheme2(A[:, :24]) * DF[:24]).sum(axis=1)
    res["方案二"] = (pv2, np.full(len(pv2), 24))
    # 方案三
    pv3, end3 = lsm_extendable(cf_scheme3(A), S_end, base=12, max_m=24)
    res["方案三"] = (pv3, end3)
    # 方案四
    pv4, end4 = run_scheme4(A, S_end)
    res["方案四"] = (pv4, end4)
    return A, res


def no_extension_value(A):
    """不含延期权（只算基础期限）的价值，用来拆出延期权值多少。"""
    return {
        "方案一": (cf_scheme1(A[:, :6]) * DF[:6]).sum(axis=1).mean(),
        "方案三": (cf_scheme3(A[:, :12]) * DF[:12]).sum(axis=1).mean(),
    }


def scheme4_fixed(A, months):
    n = A.shape[0]
    buf = np.zeros(n)
    pv = np.zeros(n)
    for m in range(months):
        a = A[:, m]
        recv = np.minimum(np.maximum(a - 80, 0), 10)
        pay = 2 * np.maximum(65 - a, 0)
        use = np.minimum(buf, pay)
        buf -= use
        mid = (a > 70) & (a < 80)
        buf = np.where(mid, np.minimum(buf + (a - 70), 10), buf)
        pv += (recv - (pay - use)) * DF[m]
    pv += buf * DF[months - 1]
    return pv.mean()


def main():
    print(f"持有成本 b：strip 口径 {B_STRIP:.4f}，单点口径 {B_POINT:.4f}")
    sigma = 0.31
    A, res = run_all(sigma, B_STRIP)

    rows = []
    for k, (pv, end) in res.items():
        rows.append({
            "方案": k,
            "现值均值": pv.mean(),
            "标准误": pv.std() / np.sqrt(len(pv)),
            "5%分位": np.quantile(pv, 0.05),
            "95%分位": np.quantile(pv, 0.95),
            "现值为负的概率": (pv < 0).mean(),
            "平均期限(月)": end.mean(),
            "期限取到最长的概率": (end == end.max()).mean(),
            "期限取到最短的概率": (end == end.min()).mean(),
        })
    base = pd.DataFrame(rows)
    nx = no_extension_value(A)
    nx["方案四"] = scheme4_fixed(A, 12)
    base["不含延期权的现值"] = base["方案"].map(nx)
    base["延期权价值(对UMG)"] = base["不含延期权的现值"] - base["现值均值"]
    base.round(3).to_csv(OUT / "01-方案估值.csv", index=False)
    print(base.round(3).to_string())

    # 跌破概率：月均价低于门槛
    prob = []
    for h in [6, 12, 18, 24, 36]:
        a = A[:, h - 1]
        prob.append({
            "月份": h,
            "当月均价<98": (a < 98).mean(),
            "当月均价<73": (a < 73).mean(),
            "当月均价<65": (a < 65).mean(),
            "此前任一月<73": (A[:, :h] < 73).any(axis=1).mean(),
            "此前任一月<65": (A[:, :h] < 65).any(axis=1).mean(),
        })
    pd.DataFrame(prob).round(3).to_csv(OUT / "02-跌破概率.csv", index=False)
    print(pd.DataFrame(prob).round(3).to_string())

    # 场内参照：按月均价结算的看涨期权（亚式）逐月合计，执行价 104 和 110，18 个月
    calls = []
    for K in [104, 110]:
        c = (np.maximum(A[:, :18] - K, 0) * DF[:18]).mean(axis=0)
        calls.append({"执行价": K, "18个月合计": c.sum(), "每月平均": c.mean()})
    pd.DataFrame(calls).round(3).to_csv(OUT / "03-看涨期权参照.csv", index=False)
    print(pd.DataFrame(calls).round(3).to_string())

    # 敏感性
    sens = []
    for lab, sg, b in [("基准 σ=31% strip", 0.31, B_STRIP),
                       ("σ=34%（6 个月历史）", 0.34, B_STRIP),
                       ("σ=45%（1 个月历史）", 0.45, B_STRIP),
                       ("b 取单点口径", 0.31, B_POINT),
                       ("b=0（无贴水）", 0.31, 0.0)]:
        Ax, r = run_all(sg, b, seed=SEED)
        sens.append({"情形": lab, **{k: v[0].mean() for k, v in r.items()},
                     "24个月内任一月<73": (Ax[:, :24] < 73).any(axis=1).mean(),
                     "36个月内任一月<65": (Ax[:, :36] < 65).any(axis=1).mean()})
    pd.DataFrame(sens).round(2).to_csv(OUT / "04-敏感性.csv", index=False)
    print(pd.DataFrame(sens).round(2).to_string())

    # 期限分布和现值样本，供作图
    np.savez_compressed(OUT / "sim.npz", **{f"pv{i+1}": res[k][0] for i, k in enumerate(res)},
                        **{f"end{i+1}": res[k][1] for i, k in enumerate(res)})


if __name__ == "__main__":
    main()
