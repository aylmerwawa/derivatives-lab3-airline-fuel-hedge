"""实践 3 报告的图：写入 结果/。先跑 定价.py（图 2 要用它存的 sim.npz）。conda 环境 ml。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti SC", "Songti SC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12
OUT = Path(__file__).resolve().parent / "结果"

COLORS = {"方案一": "#2f5d9e", "方案二": "#d08a1f", "方案三": "#3f8f5a", "方案四": "#b2413e"}

A = np.linspace(40, 160, 1201)
cf = {
    "方案一": A - 98,
    "方案二": np.maximum(A - 110, 0) - np.maximum(100 - A, 0),
    "方案三": np.minimum(np.maximum(A - 85, 0), 5) - 2 * np.maximum(73 - A, 0),
    "方案四": np.minimum(np.maximum(A - 80, 0), 10) - 2 * np.maximum(65 - A, 0),
}

# 图 1：每月现金流和套保后的净成本
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
ax = axes[0]
for k, y in cf.items():
    ax.plot(A, y, color=COLORS[k], lw=2, label=k)
ax.axhline(0, color="#888", lw=0.8)
ax.axvline(110.87, color="#888", lw=0.8, ls="--")
ax.text(111.5, -95, "当前 110.87", fontsize=10.5, color="#555")
ax.set_xlabel("WTI 月平均价（美元/桶）")
ax.set_ylabel("Airline 当月收到（美元/桶）")
ax.set_title("（a）每月结算额", fontsize=11)
ax.set_ylim(-100, 65)
ax.legend(frameon=False, fontsize=10.5, loc="upper left")
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(A, A, color="#999", lw=1.4, ls=":", label="不套保")
ax.axhline(104, color="#555", lw=1.2, ls="-.", label="买期货（104）")
for k, y in cf.items():
    ax.plot(A, A - y, color=COLORS[k], lw=2, label=k)
ax.axvline(110.87, color="#888", lw=0.8, ls="--")
ax.set_xlabel("WTI 月平均价（美元/桶）")
ax.set_ylabel("套保后的实际成本（美元/桶）")
ax.set_title("（b）实际成本 = 月均价 - 结算额", fontsize=11)
ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig-01-结算额与实际成本.png", dpi=200)
plt.close(fig)

# 图 2：四个方案现值的分布（Airline 视角，每月 1 桶名义量）
sim = np.load(OUT / "sim.npz")
names = ["方案一", "方案二", "方案三", "方案四"]
data = [sim[f"pv{i+1}"] for i in range(4)]
fig, ax = plt.subplots(figsize=(8, 4.2))
bp = ax.boxplot(data, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.5,
                medianprops=dict(color="black"))
for patch, k in zip(bp["boxes"], names):
    patch.set_facecolor(COLORS[k]); patch.set_alpha(0.35); patch.set_edgecolor(COLORS[k])
for i, d in enumerate(data, start=1):
    ax.scatter(i, d.mean(), marker="D", color=COLORS[names[i - 1]], zorder=3, s=28)
    ax.text(i + 0.28, d.mean(), f"均值 {d.mean():.0f}", va="center", fontsize=11)
ax.set_xticks(range(1, 5), names); ax.set_xlim(0.5, 4.85)
ax.axhline(0, color="#888", lw=0.8)
ax.set_ylabel("合约现值（美元，每月 1 桶）")
ax.set_title("箱体为 25% 至 75% 分位，须为 5% 至 95% 分位；菱形为均值", fontsize=10)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig-02-现值分布.png", dpi=200)
plt.close(fig)
print("done")
