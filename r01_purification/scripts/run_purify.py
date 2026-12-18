"""六类语义净化主脚本：读点云 → 语义 → 剔除水面/植被/动态 → 统计与图。

输入 / 输出 / 可调参数都写成文件顶部的常量（`IN_*` / `OUT_*` / `PURIFY_*`），
改常量即可，命令行参数只是覆盖默认值。

    python r01_purification/scripts/run_purify.py --dataset 6666 --frames 300 --vision render
    python r01_purification/scripts/run_purify.py --dataset 6666 --weights outputs/semantics_weights.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "8888888"                                            # 架次名
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", f"purify_{DATASET}")      # 结果目录（项目内 outputs）
# 输出目录里的文件（相对 OUT_DIR）
OUT_STATS = "stats.csv"            # 逐帧统计
OUT_SUMMARY = "summary.json"       # 汇总指标
OUT_CONFIG = "config_used.json"    # 本次用的配置
OUT_FRAMES = "frames"              # 若干帧的 PLY（净化前 / 净化后）
OUT_FIGS = "figures"               # 俯视/侧视/类别统计图
# 实际读取的数据文件由 PipelineCfg 按 <DATA_ROOT>/LIDAR|IMU/<架次>_*.csv 拼出来
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
IN_WEIGHTS_TMPL = os.path.join("outputs", "semantics_weights_{dataset}.npz")
# ============================ 可调参数（只改这一段） ============================
PURIFY_FRAMES = 120          # 处理多少帧
PURIFY_START_S = None        # 起始相对秒数（None = 从头）
PURIFY_VISION = "render"     # render | video | off
PURIFY_VIDEO = ""            # 视频路径（vision=video 时用）
PURIFY_VIDEO_OFFSET = None   # 视频第一帧对应的秒数
PURIFY_EXTRINSICS = ""       # 相机-雷达外参 json（vision=video 时用）
PURIFY_WATER_Z = None        # 强制水面高度（None = 自适应）
PURIFY_R_MAX = None          # 最大距离门限（None = 用 cfg.gate.r_max）
PURIFY_CELL = None           # 超体素边长（None = 用 cfg.semantics.cell）
PURIFY_SAVE_PLAYS = 3        # 存几帧 PLY / 图
PURIFY_DESKEW = True         # 是否做 IMU 去畸变（含逐会话自检）
# ==============================================================================

from common.config import PipelineCfg                              # noqa: E402
from common.io.session import (build_processor, frame_reader,        # noqa: E402
                                  load_imu, resolve_deskew)
from common.io.dataset import VideoReader                          # noqa: E402
from r01_purification.semantics.fusion import SemanticNet                    # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES, PURGE_CLASSES      # noqa: E402
from common.utils.ply import write_ply                             # noqa: E402

# 配色来自 common.utils.plotstyle.CLASS_HEX，全工程一份
from common.utils.plotstyle import CLASS_HEX, class_rgb             # noqa: E402

CLASS_COLOR = {c: class_rgb(c) for c in CLASS_HEX}

def render_frame_figure(path: str, res, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from common.utils.plotstyle import apply_cjk_font, water_patch
    apply_cjk_font()
    import matplotlib.pyplot as plt

    xyz = res.xyz
    lab = res.point_labels
    keep = ~res.purge
    region = getattr(res, "region", None)
    fig = plt.figure(figsize=(13, 4.6), dpi=110)
    ax1 = fig.add_subplot(1, 3, 1)
    # 水面先画：它是"两根岸壁线之间的空洞"，几乎没有回波点，只画点等于看不到
    has_water = water_patch(ax1, region, "水面带")
    for c, col in CLASS_COLOR.items():
        m = lab == c
        if m.any():
            ax1.scatter(xyz[m, 0], xyz[m, 1], s=1.0, c=[col], label=f"{c}:{CLASS_NAMES[c]}", linewidths=0)
    if not has_water and not (lab == 1).any():
        ax1.text(0.02, 0.02, "本帧未识别到水面区域", transform=ax1.transAxes,
                 fontsize=8, color="0.4")
    ax1.set_title("top view: 6-class semantics" + (f"（水面 {region['n_cells']} 格）" if has_water else ""))
    ax1.set_xlabel("x [m] (forward)")
    ax1.set_ylabel("y [m] (left)")
    ax1.axis("equal")
    ax1.legend(markerscale=6, fontsize=7, loc="upper right")

    ax2 = fig.add_subplot(1, 3, 2)
    water_patch(ax2, region, "水面带")
    ax2.scatter(xyz[~keep, 0], xyz[~keep, 1], s=1.0, c="0.75", label="purged", linewidths=0)
    ax2.scatter(xyz[keep, 0], xyz[keep, 1], s=1.0, c="0.1", label="kept", linewidths=0)
    ax2.set_title("purified cloud (water/veg/dynamic removed)")
    ax2.set_xlabel("x [m]")
    ax2.axis("equal")
    ax2.legend(markerscale=6, fontsize=7)

    ax3 = fig.add_subplot(1, 3, 3)
    for c, col in CLASS_COLOR.items():
        m = lab == c
        if m.any():
            ax3.scatter(xyz[m, 0], xyz[m, 2], s=1.0, c=[col], linewidths=0)
    wz = float(res.stats.get("water_z_rules", res.geom.water_z))
    ax3.axhline(wz, color="c", lw=0.9, ls="--", label=f"水面 z={wz:+.2f} m")
    ax3.legend(fontsize=7, loc="upper right")
    ax3.set_title("side view (x-z)")
    ax3.set_xlabel("x [m]")
    ax3.set_ylabel("z [m]")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--data-root", default=DATA_ROOT, help="数据根目录（默认用顶部常量）")
    ap.add_argument("--frames", type=int, default=PURIFY_FRAMES)
    ap.add_argument("--start", type=float, default=PURIFY_START_S, help="起始相对时间（秒）")
    ap.add_argument("--vision", default=PURIFY_VISION, choices=["render", "video", "off"])
    ap.add_argument("--video", default=PURIFY_VIDEO)
    ap.add_argument("--video-offset", type=float, default=PURIFY_VIDEO_OFFSET)
    ap.add_argument("--extrinsics", default=PURIFY_EXTRINSICS, help="相机-雷达外参 json")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--water-z", type=float, default=PURIFY_WATER_Z)
    ap.add_argument("--r-max", type=float, default=PURIFY_R_MAX)
    ap.add_argument("--cell", type=float, default=PURIFY_CELL)
    ap.add_argument("--save-plays", type=int, default=PURIFY_SAVE_PLAYS, help="保存几帧 PLY")
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=args.data_root, max_frames=args.frames)
    if args.start is not None:
        cfg.t_start = args.start
    cfg.deskew.enabled = not args.no_deskew
    cfg.vision.mode = args.vision
    cfg.vision.video = args.video
    cfg.vision.video_offset_s = args.video_offset
    cfg.vision.extrinsics = args.extrinsics
    if args.water_z is not None:
        cfg.gate.water_z = args.water_z
    if args.r_max is not None:
        cfg.gate.r_max = args.r_max
    if args.cell is not None:
        cfg.semantics.cell = args.cell

    # 默认写到 OUT_DIR（顶部常量）；换架次或另指定目录时才另算
    if args.out:
        out_dir = args.out
    elif args.dataset == DATASET and OUT_DIR:
        out_dir = OUT_DIR
    else:
        out_dir = os.path.join(cfg.outputs, f"purify_{args.dataset}")
    os.makedirs(os.path.join(out_dir, OUT_FRAMES), exist_ok=True)
    os.makedirs(os.path.join(out_dir, OUT_FIGS), exist_ok=True)

    imu = load_imu(cfg)
    # 逐会话自检：IMU 姿态补偿是否真的让水面更平（不平就退回去，别帮倒忙）
    if imu is not None and cfg.deskew.enabled and not args.no_deskew:
        resolve_deskew(cfg, imu)
    net = None
    if args.weights:
        net = SemanticNet.load(args.weights)
        print(f"[net] 载入权重 {args.weights}")
    video = None
    if args.vision == "video" and args.video:
        video = VideoReader(args.video)

    proc = build_processor(cfg, net=net, imu=imu)
    proc.video = video
    reader = frame_reader(cfg, max_frames=args.frames, start_s=args.start)

    rows = []
    t0 = time.perf_counter()
    save_at = set()
    t_first = None
    for n, frame in enumerate(reader.frames()):
        if t_first is None:
            t_first = frame.t1
        res = proc.process(frame)
        s = res.stats
        row = dict(frame=res.geom.idx, t=round(frame.t1 - t_first, 2),
                   n_raw=s["n_raw"], n_kept=s["n_kept"], n_nodes=s["n_nodes"],
                   n_purged=s["n_purged"], purge_ratio=round(s["purge_ratio"], 4),
                   water_z=round(s["water_z"], 3),
                   wz_rules=round(s.get("water_z_rules", s["water_z"]), 3),
                   rot_deg=round(s["rot_deg"], 2),
                   n_moving=s.get("n_moving", 0), n_smoothed=s.get("n_smoothed", 0),
                   n_matches=s.get("track_n_matches", 0),
                   ego_yaw_deg=round(s.get("track_ego_yaw_deg", 0.0), 3),
                   t_ms=round(s["t_total_ms"], 1))
        for c in range(len(CLASS_NAMES)):
            row[f"cls{c}"] = s.get(f"n_cls{c}", 0)
        rows.append(row)

        if n in (0, args.frames // 2, args.frames - 1) and len(save_at) < max(args.save_plays, 1):
            save_at.add(n)
            tag = f"f{res.geom.idx:04d}"
            write_ply(os.path.join(out_dir, OUT_FRAMES, f"{tag}_all.ply"), res.xyz,
                      dict(cls=res.point_labels, purged=res.purge.astype(np.float64)))
            write_ply(os.path.join(out_dir, OUT_FRAMES, f"{tag}_clean.ply"), res.kept_points)
            render_frame_figure(os.path.join(out_dir, OUT_FIGS, f"{tag}.png"), res,
                                f"{cfg.dataset} frame {res.geom.idx}  purge={s['purge_ratio']*100:.1f}%")
        if (n + 1) % 20 == 0 or n == 0:
            print(f"frame {n+1:4d}/{args.frames}  pts={s['n_kept']:5d} nodes={s['n_nodes']:4d} "
                  f"purge={s['purge_ratio']*100:5.1f}%  {s['t_total_ms']:.0f} ms")

    elapsed = time.perf_counter() - t0
    if video is not None:
        video.release()

    # ---- 落盘 ----
    stats_path = os.path.join(out_dir, OUT_STATS)
    if rows:
        with open(stats_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    tot = int(sum(r["n_kept"] for r in rows))
    purged = int(sum(r["n_purged"] for r in rows))
    counts = {c: int(sum(r.get(f"cls{c}", 0) for r in rows)) for c in range(len(CLASS_NAMES))}
    summary = dict(
        dataset=cfg.dataset, frames=len(rows), vision=cfg.vision.mode,
        weights=args.weights or None, deskew=cfg.deskew.enabled,
        cell=cfg.semantics.cell,
        points_total=tot, points_purged=purged,
        purge_ratio=round(purged / max(tot, 1), 4),
        class_points={CLASS_NAMES[c]: counts[c] for c in counts if counts[c]},
        purged_classes=[CLASS_NAMES[c] for c in PURGE_CLASSES],
        elapsed_s=round(elapsed, 1),
        ms_per_frame=round(elapsed / max(len(rows), 1) * 1e3, 1),
        avg_nodes=round(float(np.mean([r["n_nodes"] for r in rows])), 1) if rows else 0,
        points_moving=int(sum(r.get("n_moving", 0) for r in rows)),
        avg_smoothed_nodes=round(float(np.mean([r.get("n_smoothed", 0) for r in rows])), 1) if rows else 0,
        avg_water_z=round(float(np.mean([r["water_z"] for r in rows])), 3) if rows else 0,
        avg_wz_rules=round(float(np.mean([r.get("wz_rules", r["water_z"]) for r in rows])), 3) if rows else 0,
    )
    with open(os.path.join(out_dir, OUT_SUMMARY), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    cfg.save(os.path.join(out_dir, OUT_CONFIG))

    print("\n=== 汇总 ===")
    print(f"帧数        {summary['frames']}")
    print(f"总点数      {summary['points_total']}")
    print(f"剔除点数    {summary['points_purged']}  ({summary['purge_ratio']*100:.1f}%)")
    for k, v in summary["class_points"].items():
        print(f"  {k:8s} {v:8d}")
    print(f"平均节点数  {summary['avg_nodes']}")
    print(f"耗时        {summary['elapsed_s']} s  ({summary['ms_per_frame']} ms/帧)")
    print(f"输出目录    {out_dir}")

if __name__ == "__main__":
    main()