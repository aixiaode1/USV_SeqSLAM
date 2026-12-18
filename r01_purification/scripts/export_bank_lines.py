# -*- coding: utf-8 -*-
"""把两侧岸壁拟合成两条直线，并把线画出来。

模型：``v = a·u + b``（u 沿航道、v 横跨航道），每个架次、每一侧各一条。
水面就是两条线之间；岸壁就是线附近的那一圈点。

输出：<OUT_ROOT>/bank_<架次>/
    bank_lines.png     俯视图：灰=回波，蓝=水面格，红线/绿线=左右岸壁线
    .../bank_lines.ply 两条线（各拉成一根细带，方便叠在原始点云里看）
    .../bank_lines.csv 逐帧线系数
    .../summary.json   逐帧 RMS / 内点比 / 宽度
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.config import PipelineCfg
from common.io.session import frame_reader, open_session
from r01_purification.semantics.water import estimate_water_level, water_region
from common.utils.cli import pick_datasets

# ==== 输入 / 输出 ====
DATASETS = ("6666", "yyy", "7777", "8888888")
OUT_ROOT = "outputs"
OUT_PNG = "bank_lines.png"
OUT_PLY = "bank_lines.ply"
OUT_CSV = "bank_lines.csv"
OUT_JSON = "summary.json"

# ==== 可调参数 ====
EXPORT_FRAMES = 5        # 每个架次处理几帧
EXPORT_START_S = None    # 起始相对秒数（None=从头）
OVERLAY_FRAME = 0        # 画第几帧（相对导出序号）
POINT_SIZE = 1.0
LINE_WIDTH = 2.0
R_MAX = 45.0             # 俯视图显示半径
COL_LINE = ("#d62728", "#2ca02c")   # 左线红、右线绿
COL_WATER = "#2f7fd0"


def _line_xy(L: dict, r_max: float) -> np.ndarray:
    """把一条线在显示范围内采样成世界坐标点。"""
    u = np.linspace(L["u0"], L["u1"], 60)
    n = np.array([-np.sin(np.radians(L.get("theta_axis", 0.0))), 0.0])
    return u


def export_dataset(ds: str) -> dict:
    cfg = PipelineCfg(dataset=ds)
    cfg.vision.mode = "off"
    gp = open_session(cfg, kind="geometry", deskew_check=True)
    out_dir = os.path.join(OUT_ROOT, "bank_%s" % ds)
    os.makedirs(out_dir, exist_ok=True)

    rows, frames, overlay = [], [], None
    for f in frame_reader(cfg, max_frames=EXPORT_FRAMES,
                          start_s=EXPORT_START_S).frames():
        fg = gp.process(f)
        wz = estimate_water_level(fg.xyz, fg.prior)
        if wz is None:
            continue
        reg = water_region(fg.xyz, wz, fg.prior, hint_deg=frames[-1]["theta"] if frames else None)
        ax = reg.get("axis")
        if not ax:
            rows.append(dict(frame=f.idx, ok=False, why="没有找到两侧墙体"))
            continue
        lines = ax.get("lines") or []
        rec = dict(frame=f.idx, theta=float(ax["theta_deg"]), width=float(ax["width"]),
                   water_area=float(reg["area"]), ok=True)
        for L in lines:
            if not L:
                continue
            k = "L" if L["side"] == "左" else "R"
            rec[k + "_a"] = L["a"]
            rec[k + "_b"] = L["b"]
            rec[k + "_rms"] = L["rms"]
            rec[k + "_inlier"] = L["inlier_ratio"]
            rec[k + "_n"] = L["n"]
            rec[k + "_p0"] = L["p0"]
            rec[k + "_p1"] = L["p1"]
        rows.append(rec)
        frames.append(dict(idx=f.idx, theta=float(ax["theta_deg"]), width=float(ax["width"]),
                           xyz=fg.xyz,
                           lines=lines, mask=reg["mask"], lo=reg["lo"], cell=reg["cell"],
                           n=np.asarray(ax["normal"], float)))
        if overlay is None and len(frames) - 1 == OVERLAY_FRAME:
            overlay = frames[-1]
    if overlay is None and frames:
        overlay = frames[0]

    summary = dict(dataset=ds, frames=[
        {k: (v if not isinstance(v, np.floating) else float(v)) for k, v in r.items()}
        for r in rows])

    if overlay is not None:
        _draw(out_dir, ds, overlay)
        _write_ply(os.path.join(out_dir, OUT_PLY), overlay)

    with open(os.path.join(out_dir, OUT_CSV), "w", encoding="utf-8") as f:
        keys = ["frame", "theta", "width", "water_area",
                "L_a", "L_b", "L_rms", "L_inlier", "L_n", "L_p0", "L_p1",
                "R_a", "R_b", "R_rms", "R_inlier", "R_n", "R_p0", "R_p1"]
        f.write(",".join(keys) + "\n")
        for r in rows:
            if not r.get("ok"):
                continue
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    with open(os.path.join(out_dir, OUT_JSON), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    return summary


def _draw(out_dir: str, ds: str, fr: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    xyz = fr["xyz"]
    fig, ax = plt.subplots(figsize=(8.6, 8.0), dpi=140)
    ax.scatter(xyz[:, 0], xyz[:, 1], s=POINT_SIZE, c="#9a9a9a", alpha=0.6,
               linewidths=0, label="回波点")
    # 水面格
    if fr["mask"] is not None and fr["mask"].any():
        ii, jj = np.nonzero(fr["mask"])
        lo, cl = fr["lo"], fr["cell"]
        ax.scatter((ii + lo[0] + 0.5) * cl, (jj + lo[1] + 0.5) * cl,
                   s=6, c=COL_WATER, alpha=0.25, linewidths=0, label="水面(线之间)")
    # 两条岸壁线
    n = fr["n"]
    t = np.array([-n[1], n[0]])
    for L, c in zip(fr["lines"], COL_LINE):
        if not L:
            continue
        u = np.linspace(L["u0"], L["u1"], 80)
        p = np.outer(u, t) + np.outer(L["a"] * u + L["b"], n)
        ax.plot(p[:, 0], p[:, 1], c=c, lw=LINE_WIDTH,
                label="%s岸壁线 v=%.3f·u%+.2f (RMS %.2f m)" % (L["side"], L["a"], L["b"], L["rms"]))
    ax.plot(0, 0, marker="^", ms=9, c="#000000", label="船")
    lim = R_MAX
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.set_title("%s 帧%d：两侧岸壁拟合直线  θ=%.0f°  宽 %.1f m" % (
        ds, fr["idx"], fr["theta"], fr.get("width", 0.0)), fontsize=10)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, OUT_PNG))
    plt.close(fig)


def _write_ply(path: str, fr: dict) -> None:
    """两条线写成 0.2 m 宽的细带，方便叠加查看。"""
    n = fr["n"]
    t = np.array([-n[1], n[0]])
    pts = []
    for L in fr["lines"]:
        if not L:
            continue
        u = np.linspace(L["u0"], L["u1"], 200)
        v = L["a"] * u + L["b"]
        for du in (-0.1, 0.1):
            p = np.outer(u + du, t) + np.outer(v, n)
            pts.append(np.column_stack([p, np.full(len(p), 0.0)]))
    if not pts:
        return
    P = np.vstack(pts)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(P))
        for c in ("x", "y", "z"):
            f.write("property float %s\n" % c)
        f.write("end_header\n")
        for x, y, z in P:
            f.write("%.3f %.3f %.3f\n" % (x, y, z))


def main() -> int:
    ds_list = pick_datasets(sys.argv[1:], DATASETS, "export_bank_lines.py")
    for ds in ds_list:
        s = export_dataset(ds)
        ok = [r for r in s["frames"] if r.get("ok")]
        if not ok:
            print("  %s：两侧墙线都没找到" % ds)
            continue
        last = ok[-1]
        print("  %-8s %d/%d 帧拟出双线 | 帧%d  宽 %.1f m  左 b=%.2f(RMS %.2f) 右 b=%.2f(RMS %.2f) → %s" % (
            ds, len(ok), len(s["frames"]), last["frame"], last["width"],
            last.get("L_b", float("nan")), last.get("L_rms", float("nan")),
            last.get("R_b", float("nan")), last.get("R_rms", float("nan")),
            os.path.join(OUT_ROOT, "bank_%s" % ds)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())