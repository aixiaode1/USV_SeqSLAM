"""matplotlib 中文字体（微软雅黑/黑体），否则图上全是方框。

输入：
  - 无（读系统字体目录）
输出：
  - 修改 matplotlib 全局 rcParams（`apply_cjk_font()`）
可调参数：
  - 字体候选：`msyh.ttc`、`simhei.ttf`
"""

from __future__ import annotations

import os

import numpy as np

def apply_cjk_font() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams

    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhl.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    found = False
    for fp in candidates:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
                found = True
            except Exception:
                pass
    if found:
        rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.dpi"] = 110
    rcParams["savefig.bbox"] = "tight"


# ==== 可调参数 ====
# 六类语义的唯一配色（脚本里不要再各写一份）。改这里，所有图一起变。
CLASS_HEX = {
    0: "#c8c8c8",      # 其他/保留
    1: "#1f5fa8",      # 水面
    2: "#e08a3c",      # 岸壁
    3: "#d62728",      # 桥墩（含桥体）
    4: "#f2a900",      # 泊位构筑物（当前 USE_BERTH=False，一般不出图）
    5: "#2ca02c",      # 植被
    6: "#9467bd",      # 动态漂浮物
}


def class_rgb(c: int) -> tuple[float, float, float]:
    """类别 → matplotlib 的 0~1 三元组。"""
    h = CLASS_HEX[int(c)].lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def water_patch(ax, reg, label: str = "水面带", color: str = "#2f7fd0",
                alpha: float = 0.22) -> bool:
    """把水面**区域**画成蓝色方块（水面几乎没有回波点，画点等于什么都没画）。

    ``reg`` 是 ``water.water_region()`` 的返回；没有区域时什么都不做并返回 False。
    """
    if not reg or not reg.get("n_cells"):
        return False
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    ii, jj = np.nonzero(reg["mask"])
    lo, cl = reg["lo"], reg["cell"]
    ax.add_collection(PatchCollection(
        [Rectangle(((i + lo[0]) * cl, (j + lo[1]) * cl), cl, cl) for i, j in zip(ii, jj)],
        facecolor=color, alpha=alpha, edgecolor="none",
        label="%s %d 格" % (label, reg["n_cells"])))
    return True