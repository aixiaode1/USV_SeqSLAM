"""汇总各架次的 `purify_*/summary.json` 画六类占比与剔除率。

输入 / 输出 / 可调参数都写成文件顶部的常量（`IN_GLOB` / `OUT_FIG` / `FIG_*`），
无命令行参数，改常量即可。
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r01_purification.semantics.rules import CLASS_NAMES, PURGE_CLASSES   # noqa: E402
from common.utils.plotstyle import apply_cjk_font               # noqa: E402

# ============================ 输入 / 输出（只改这一段） ============================
IN_GLOB = "outputs/purify_*/summary.json"      # 逐个架次的汇总文件（通配符）
OUT_FIG = "outputs/summary_classes.png"        # 汇总图
# ============================ 可调参数（只改这一段） ============================
FIG_DPI = 150
FIG_SIZE = (11.0, 4.6)
DATASETS = None          # None = 全部；也可写成 ["6666", "7777", "8888888"]
PURGE_LABEL = "剔除率"
# ==============================================================================

CLASS_COLOR = {0: "#9e9e9e", 1: "#3373f2", 2: "#a66a33", 3: "#e53333",
               4: "#f2a626", 5: "#33bf4d", 6: "#d940d9"}

def main():
    apply_cjk_font()
    import matplotlib.pyplot as plt

    files = sorted(glob.glob(IN_GLOB))
    if not files:
        print("没有找到 summary.json")
        return
    data = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            data.append(json.load(fh))
    data.sort(key=lambda d: d["dataset"])

    if DATASETS:
        data = [d for d in data if d["dataset"] in DATASETS]
    names = [d["dataset"] for d in data]
    K = len(CLASS_NAMES)
    share = np.zeros((len(data), K))
    for i, d in enumerate(data):
        tot = max(sum(d["class_points"].get(CLASS_NAMES[c], 0) for c in range(K)), 1)
        for c in range(K):
            share[i, c] = d["class_points"].get(CLASS_NAMES[c], 0) / tot * 100

    fig, ax = plt.subplots(1, 2, figsize=FIG_SIZE)
    bottom = np.zeros(len(data))
    for c in range(K):
        ax[0].bar(names, share[:, c], bottom=bottom, color=CLASS_COLOR[c],
                  label=CLASS_NAMES[c], width=0.55)
        bottom += share[:, c]
    ax[0].set_ylabel("点数占比 [%]")
    ax[0].set_title("六类语义占比（逐点）")
    ax[0].legend(fontsize=7, ncol=2, loc="lower right")
    ax[0].set_ylim(0, 105)

    pr = [d["purge_ratio"] * 100 for d in data]
    bars = ax[1].bar(names, pr, color="#4a7ebb", width=0.5)
    for b, p in zip(bars, pr):
        ax[1].text(b.get_x() + b.get_width() / 2, p + 0.6, f"{p:.1f}%", ha="center", fontsize=9)
    ax[1].set_ylabel("剔除比例 [%]")
    ax[1].set_title("净化剔除率（水面+植被+动态漂浮物）")
    ax[1].set_ylim(0, max(pr) * 1.25 + 2)

    fig.tight_layout()
    out = OUT_FIG
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    fig.savefig(out, dpi=FIG_DPI)
    plt.close(fig)
    print("已保存", out)

    print(f"\n{'架次':>6s} {'帧数':>5s} {'总点数':>9s} {'剔除':>9s} {'剔除率':>7s} {'节点':>6s} {'ms/帧':>7s}")
    for d in data:
        print(f"{d['dataset']:>6s} {d['frames']:5d} {d['points_total']:9d} "
              f"{d['points_purged']:9d} {d['purge_ratio']*100:6.1f}% "
              f"{d['avg_nodes']:6.0f} {d['ms_per_frame']:7.1f}")
    print(f"\n{'架次':>6s} " + " ".join(f"{CLASS_NAMES[c][:4]:>6s}" for c in range(K)))
    for i, d in enumerate(data):
        print(f"{names[i]:>6s} " + " ".join(f"{share[i, c]:5.1f}%" for c in range(K)))

if __name__ == "__main__":
    main()