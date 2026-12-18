# -*- coding: utf-8 -*-
"""把"识别到的水面"导出成可以直接打开的东西。

水面在点云里是**回波空洞**，所以导出的不是"水面点"，而是**水面片**：
    · 1 m 栅格、高度=水面高度的一层薄片（PLY），可叠在原始点云上看它是否正好填住空洞；
    · 俯视图（PNG）：灰色=回波点，蓝色=判为水面的格子；
    · 栅格坐标（CSV）与逐帧统计（JSON）。

输出：<OUT_ROOT>/water_<架次>/{surface/*.ply, water_overlay.png, water_cells.csv, summary.json}
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.config import PipelineCfg
from common.io.session import frame_reader, open_session
from r01_purification.semantics.water import WATER_CELL, estimate_water_level, water_region
from common.utils.cli import pick_datasets

# ==== 输入 / 输出 ====
DATASETS = ("6666", "7777", "8888888", "yyy")
OUT_ROOT = "outputs"
OUT_PLY_DIR = "surface"          # 水面片 PLY
OUT_PNG = "water_overlay.png"    # 俯视图
OUT_CSV = "water_cells.csv"      # 水面栅格
OUT_JSON = "summary.json"        # 逐帧统计

# ==== 可调参数 ====
EXPORT_FRAMES = 3        # 每个架次导出几帧
EXPORT_START_S = None    # 起始相对秒数（None=从头）
EXPORT_CELL = WATER_CELL  # 水面栅格边长
OVERLAY_FRAME = 0        # 俯视图画第几帧（相对导出序号）


def write_surface_ply(path: str, xyz: np.ndarray, water_z: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(xyz))
        for c in ("x", "y", "z"):
            f.write("property float %s\n" % c)
        f.write("end_header\n")
        for a, b, _ in xyz:
            f.write("%.3f %.3f %.3f\n" % (a, b, water_z))


def export_dataset(ds: str) -> dict:
    cfg = PipelineCfg(dataset=ds)
    cfg.vision.mode = "off"
    gp = open_session(cfg, kind="geometry", deskew_check=True)
    out_dir = os.path.join(OUT_ROOT, "water_%s" % ds)
    rows, cells_all, overlay = [], [], None

    reader = frame_reader(cfg, max_frames=EXPORT_FRAMES, start_s=EXPORT_START_S)
    prev_deg = None
    for k, f in enumerate(reader.frames()):
        fg = gp.process(f)
        wz = estimate_water_level(fg.xyz, fg.prior)
        if wz is None or not np.isfinite(wz):
            wz = fg.water_z
        reg = water_region(fg.xyz, wz, fg.prior, hint_deg=prev_deg, cell=EXPORT_CELL)
        if reg["axis"] is not None:
            prev_deg = reg["axis"]["theta_deg"]
        write_surface_ply(os.path.join(out_dir, OUT_PLY_DIR, "s_%04d.ply" % f.idx),
                          reg["center_xyz"], wz)
        if len(reg["center_xyz"]):
            cells_all.append(np.column_stack([np.full(reg["n_cells"], f.idx),
                                              reg["center_xyz"][:, :2]]))
        # 空洞可信度：水面格里有多少格其实带着回波（应该很少：水面不反射）
        share_pts = 0.0
        if reg["n_cells"]:
            m, lo, c = reg["mask"], reg["lo"], reg["cell"]
            ij = np.floor(fg.xyz[:, :2] / c).astype(int) - lo
            ok = ((ij[:, 0] >= 0) & (ij[:, 1] >= 0)
                  & (ij[:, 0] < m.shape[0]) & (ij[:, 1] < m.shape[1]))
            hit = np.zeros(m.shape, bool)
            hit[ij[ok, 0], ij[ok, 1]] = True
            share_pts = float((m & hit).sum() / max(reg["n_cells"], 1))
        ax = reg["axis"]
        rows.append(dict(frame=int(f.idx), water_z=round(float(wz), 3),
                         axis_deg=(round(ax["theta_deg"], 1) if ax else None),
                         width_m=(round(ax["width"], 1) if ax else None),
                         cells=int(reg["n_cells"]), area_m2=round(reg["area"], 1),
                         cells_with_return=round(share_pts, 3),
                         points=int(len(fg.xyz))))
        if k == OVERLAY_FRAME:
            overlay = (fg.xyz, reg, rows[-1]["water_z"])
        del fg

    if overlay is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        xyz, reg, wz = overlay
        m, lo, c = reg["mask"], reg["lo"], reg["cell"]
        fig, ax = plt.subplots(figsize=(8.4, 7.6))
        ax.scatter(xyz[:, 0], xyz[:, 1], s=1.2, c="#b8b8b8", label="回波点")
        if reg["n_cells"]:
            ii, jj = np.nonzero(m)
            ax.add_collection(PatchCollection(
                [Rectangle(((i + lo[0]) * c, (j + lo[1]) * c), c, c)
                 for i, j in zip(ii, jj)],
                facecolor="#2f7fd0", edgecolor="none", alpha=0.45, label="判为水面"))
        ax.plot(0, 0, "r^", ms=9, label="船")
        if reg["axis"] is not None:
            nn = reg["axis"]["normal"]
            tt = np.array([-nn[1], nn[0]])
            uu = np.linspace(-50, 50, 2)
            for vv, nm in ((reg["axis"]["v_left"], "左岸壁线"),
                           (reg["axis"]["v_right"], "右岸壁线")):
                pts = np.array([vv * nn + s_ * tt for s_ in uu])
                ax.plot(pts[:, 0], pts[:, 1], "--", lw=1.2, color="#d04a2f", label=nm)
        ax.set_title("%s：水面=两侧岸壁之间的空洞（%d 格 / %.0f m²，水位 %.2f m）"
                     % (ds, reg["n_cells"], reg["area"], wz))
        ax.set_xlabel("x / m"); ax.set_ylabel("y / m")
        ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, OUT_PNG), dpi=130)
        plt.close(fig)

    os.makedirs(out_dir, exist_ok=True)
    if cells_all:
        np.savetxt(os.path.join(out_dir, OUT_CSV), np.vstack(cells_all), fmt="%.2f",
                   header="frame,x,y", comments="", delimiter=",")
    summary = dict(dataset=ds, cell=EXPORT_CELL, frames=rows)
    with open(os.path.join(out_dir, OUT_JSON), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> int:
    for ds in pick_datasets(sys.argv[1:], DATASETS, "export_water.py"):
        s = export_dataset(ds)
        print("==== %s ====" % ds)
        for r in s["frames"]:
            print("  帧%4d  水面 %5d 格 %7.0f m²  水位 %6.2f m  空洞里夹着回波的格 %.0f%%"
                  % (r["frame"], r["cells"], r["area_m2"], r["water_z"],
                     r["cells_with_return"] * 100))
        print("  输出目录", os.path.join(OUT_ROOT, "water_%s" % ds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())