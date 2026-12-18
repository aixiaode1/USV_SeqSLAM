# -*- coding: utf-8 -*-
"""导出桥梁识别结果：桥面点云 PLY + 俯视/侧视对照图 + summary.json。

判据与实现见 ``r01_purification/semantics/bridge.py``：沿航道切片，找"横向覆盖整条水道、
竖向只有一层"的回波带。

用法：
    python r01_purification/scripts/export_bridge.py             # 导出 DATASETS 里全部架次
    python r01_purification/scripts/export_bridge.py 6666        # 只导出指定架次
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.config import PipelineCfg                     # noqa: E402
from common.io.session import frame_reader, open_session  # noqa: E402
from r01_purification.semantics import bridge as B                  # noqa: E402
from r01_purification.semantics.water import (                      # noqa: E402
    estimate_water_level, water_region,
)
from common.utils.cli import pick_datasets                # noqa: E402

# ==== 输入 / 输出 ====
DATASETS = ("6666", "yyy", "7777", "8888888")   # 要导出的架次（命令行给了就只做它）
OUT_ROOT = "outputs"                            # 输出根目录
EXPORT_FRAMES = 5                               # 每个架次导出前几帧
EXPORT_START_S = 0.0                            # 从第几秒开始
# ==== 可调参数 ====
OVERLAY_FRAME = 0                               # 用第几帧画对照图
POINT_SIZE = 1.0                                # 点云散点大小


def _ply(path: str, xyz: np.ndarray) -> None:
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("element vertex %d\nproperty float x\nproperty float y\nproperty float z\n" % len(xyz))
        f.write("end_header\n")
        for x, y, z in xyz:
            f.write("%.4f %.4f %.4f\n" % (x, y, z))


def _plot(ds: str, out: str, fg, reg: dict, bridges: list[dict], wz: float, t, n) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.4))
    ax = axs[0]
    ax.scatter(fg.xyz[:, 0], fg.xyz[:, 1], s=POINT_SIZE, c="#c9c9c9", label="点云")
    if reg["n_cells"]:
        ii, jj = np.nonzero(reg["mask"])
        lo, cl = reg["lo"], reg["cell"]
        ax.add_collection(PatchCollection(
            [Rectangle(((i + lo[0]) * cl, (j + lo[1]) * cl), cl, cl) for i, j in zip(ii, jj)],
            facecolor="#2f7fd0", alpha=0.22, edgecolor="none", label="水面带"))
    for k, b in enumerate(bridges):
        p = fg.xyz[b["points"]]
        ax.scatter(p[:, 0], p[:, 1], s=4, c="#d62728",
                   label="桥面 %d 点，跨 %.0f m" % (b["n_points"], b["span"]))
    ax.plot(0, 0, "k^", ms=9, label="船")
    ax.set_aspect("equal")
    ax.set_xlabel("x / m"); ax.set_ylabel("y / m")
    ax.set_title("%s：俯视（红=识别到的桥面，蓝=水面带）" % ds)
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)

    ax = axs[1]
    zr = fg.xyz[:, 2] - wz
    ax.scatter(fg.xyz[:, 0], zr, s=POINT_SIZE, c="#c9c9c9", label="点云")
    for b in bridges:
        p = fg.xyz[b["points"]]
        ax.scatter(p[:, 0], p[:, 2] - wz, s=4, c="#d62728", label="桥面")
    ax.axhline(0.0, color="#2f7fd0", lw=1.2, label="水面")
    for b in bridges:
        ax.annotate("桥面高 %.1f m\n跨 %.0f m" % (b["z_deck"], b["span"]),
                    xy=(np.mean(b["u_range"]) * t[0], b["z_deck"]),
                    xytext=(10, 20), textcoords="offset points",
                    fontsize=9, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))
    ax.set_xlabel("x / m"); ax.set_ylabel("离水面高度 / m")
    ax.set_title("%s：侧视（红=桥面，横穿水道的一层回波）" % ds)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "bridge_overlay.png"), dpi=130)
    plt.close(fig)


def run(ds: str) -> dict | None:
    cfg = PipelineCfg(dataset=ds)
    cfg.vision.mode = "off"
    if not os.path.exists(cfg.lidar_path()):
        print("  跳过 %s：没有点云 %s" % (ds, cfg.lidar_path()))
        return None
    gp = open_session(cfg, kind="geometry", deskew_check=True)
    out = os.path.join(OUT_ROOT, "bridge_%s" % ds)
    os.makedirs(out, exist_ok=True)
    rows, prev_deg, overlay = [], None, None
    for k, f in enumerate(frame_reader(cfg, max_frames=EXPORT_FRAMES,
                                       start_s=EXPORT_START_S).frames()):
        fg = gp.process(f)
        wz = estimate_water_level(fg.xyz, fg.prior)
        if wz is None:
            wz = float(fg.water_z)
        reg = water_region(fg.xyz, wz, fg.prior, hint_deg=prev_deg)
        if reg["axis"] is not None:
            prev_deg = reg["axis"]["theta_deg"]
        bridges = B.detect_bridges(fg.xyz, wz, reg)
        for j, b in enumerate(bridges):
            _ply(os.path.join(out, "deck_f%02d_%d.ply" % (f.idx, j)), fg.xyz[b["points"]])
        rows.append(dict(
            frame=int(f.idx), water_cells=int(reg["n_cells"]),
            water_width_m=(round(reg["axis"]["width"], 1) if reg["axis"] else None),
            n_bridges=len(bridges),
            bridges=[dict(u0=round(b["u_range"][0], 1), u1=round(b["u_range"][1], 1),
                          z_deck=round(b["z_deck"], 2), clearance=round(b["clearance"], 2),
                          span_m=round(b["span"], 1), cover=round(b["cover"], 2),
                          flat_m=round(b["flat"], 2), n_points=int(b["n_points"]))
                     for b in bridges]))
        if k == OVERLAY_FRAME:
            if reg["axis"]:
                t, n, _vr, _vl = B._axes(reg)
            else:
                t, n = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            overlay = (fg, reg, bridges, wz, t, n)
        print("  帧%2d 水面 %4d 格 → 桥 %d 座 %s" % (
            f.idx, reg["n_cells"], len(bridges),
            "; ".join("u%.0f..%.0f 高%.1f 跨%.0f 覆盖%.0f%%" % (
                b["u_range"][0], b["u_range"][1], b["z_deck"], b["span"], b["cover"] * 100)
                for b in bridges)))
    if overlay is not None:
        _plot(ds, out, *overlay)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(dataset=ds, frames=rows), fh, ensure_ascii=False, indent=2)
    print("  输出目录 %s" % out)
    return dict(dataset=ds, frames=rows)


def main() -> None:
    want = pick_datasets(sys.argv[1:], DATASETS, "export_bridge.py")
    for ds in want:
        print("==== %s ====" % ds)
        run(ds)


if __name__ == "__main__":
    main()