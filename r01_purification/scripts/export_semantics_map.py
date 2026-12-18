# -*- coding: utf-8 -*-
"""把语义识别的结果画成图：俯视 + 侧视，按类别上色。

只画"几何判据真实给出"的类别——水面 / 岸壁 / 桥墩（含桥体）/ 植被 / 动态漂浮物。
泊位构筑物当前**暂停使用**（``rules.USE_BERTH = False``），不参与统计也不上色。

用法：
    python r01_purification/scripts/export_semantics_map.py              # DATASETS 里全部架次
    python r01_purification/scripts/export_semantics_map.py 6666 yyy     # 只画指定架次
"""

from __future__ import annotations

import json
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.config import PipelineCfg                      # noqa: E402
from common.io.session import frame_reader, open_session   # noqa: E402
from r01_purification.semantics import bridge as B                   # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES             # noqa: E402
from r01_purification.semantics.water import (                       # noqa: E402
    estimate_water_level, water_region,
)
from common.utils.cli import pick_datasets                 # noqa: E402
from common.utils.plotstyle import CLASS_HEX                     # noqa: E402                 # noqa: E402

# ==== 输入 / 输出 ====
DATASETS = ("6666", "yyy", "7777", "8888888")   # 要画的架次
OUT_ROOT = "outputs"                            # 输出根目录
FRAME_INDEX = 0                                 # 画第几帧
T_START_S = 0.0                                 # 从第几秒开始取帧
# ==== 可调参数 ====
POINT_SIZE = 1.2                                # 散点大小
SHOW_OTHER = False                              # 是否画"其他"类（默认不画，免得压住类别）
CLASS_LABELS = {0: "其他", 1: "水面点", 2: "岸壁", 3: "桥", 5: "植被", 6: "漂浮物"}
CLASS_COLORS = {c: (CLASS_HEX[c], n) for c, n in CLASS_LABELS.items()}
DRAW_ORDER = (0, 2, 3, 1, 5, 6)                 # 先画灰底，再画彩色


def _water_patch(ax, reg, label="水面带"):
    """水面是空洞：画成蓝色方块，而不是画点（实现在 plotstyle，脚本间共用）。"""
    from common.utils.plotstyle import water_patch
    return water_patch(ax, reg, label)


def _panel(ax, x, y, lab, title, xlabel, ylabel):
    for c in DRAW_ORDER:
        m = lab == c
        if c == 0 and not SHOW_OTHER:
            continue
        if not m.any():
            continue
        col, name = CLASS_COLORS[c]
        ax.scatter(x[m], y[m], s=POINT_SIZE, c=col, label="%s %d 点" % (name, int(m.sum())),
                   linewidths=0)
    if not SHOW_OTHER:
        m = lab == 0
        if m.any():
            ax.scatter(x[m], y[m], s=POINT_SIZE * 0.6, c="#dcdcdc", linewidths=0,
                       label="其他 %d 点" % int(m.sum()))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", markerscale=6, framealpha=0.85)


def run(ds: str) -> dict | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cfg = PipelineCfg(dataset=ds)
    cfg.vision.mode = "off"
    if not os.path.exists(cfg.lidar_path()):
        print("  跳过 %s：没有点云" % ds)
        return None
    proc = open_session(cfg, kind="semantic", deskew_check=True)
    frame = None
    for k, f in enumerate(frame_reader(cfg, max_frames=FRAME_INDEX + 1,
                                       start_s=T_START_S).frames()):
        frame = f
        if k >= FRAME_INDEX:
            break
    res = proc.process(frame)
    xyz = res.geom.xyz
    lab = res.point_labels
    wz = estimate_water_level(xyz, res.geom.prior)
    reg = water_region(xyz, wz, res.geom.prior) if wz is not None else None
    bridges = B.detect_bridges(xyz, wz, reg) if (wz is not None and reg) else []

    fig, axs = plt.subplots(1, 2, figsize=(14.0, 6.6))
    _water_patch(axs[0], reg)
    _panel(axs[0], xyz[:, 0], xyz[:, 1], lab,
           "%s 帧%d 俯视（船在原点）" % (ds, frame.idx), "x / m", "y / m")
    axs[0].set_aspect("equal")
    axs[1].set_xlim(axs[0].get_xlim()); axs[1].set_ylim(axs[0].get_ylim())

    _panel(axs[1], xyz[:, 0], xyz[:, 2], lab,
           "%s 帧%d 侧视 x–z（桥面=红，横跨水道）" % (ds, frame.idx), "x / m", "z / m")
    if wz is not None:
        axs[1].axhline(wz, color="#2f7fd0", lw=1.0, ls="--", alpha=0.8)

    pct = {CLASS_NAMES[c]: round(float((lab == c).mean()) * 100, 1)
           for c in range(len(CLASS_NAMES)) if (lab == c).any()}
    purge = float(res.purge.mean())
    fig.suptitle("%s：语义识别结果（净化 %.1f%%）；泊位构筑物暂不使用"
                 % (ds, purge * 100), fontsize=12)
    out = os.path.join(OUT_ROOT, "semantics_map_%s" % ds)
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "semantics_%s_f%02d.png" % (ds, frame.idx)), dpi=130)
    plt.close(fig)

    info = dict(dataset=ds, frame=int(frame.idx), water_z=(round(wz, 3) if wz is not None else None),
                purge_ratio=round(purge, 4), class_share_pct=pct,
                n_points=int(len(lab)),
                bridges=[dict(u0=round(b["u_range"][0], 1), u1=round(b["u_range"][1], 1),
                              z_deck=round(b["z_deck"], 2), span_m=round(b["span"], 1),
                              cover=round(b["cover"], 2), n_points=int(b["n_points"]))
                         for b in bridges])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
    print("  %s 帧%d：净化 %.1f%% | %s | 桥 %d 座 → %s" % (
        ds, frame.idx, purge * 100,
        " ".join("%s %.0f%%" % (k, v) for k, v in pct.items()),
        len(bridges), out))
    return info


def main() -> None:
    for ds in pick_datasets(sys.argv[1:], DATASETS, "export_semantics_map.py"):
        run(ds)


if __name__ == "__main__":
    main()