"""语义置信度加权特征提取：输出逐点角/面特征与可视化。

输入：
  - 点云/IMU 同 run_purify；语义权重 `--weights`
输出：
  - `outputs/features_<dataset>/`：`features.csv`、`per_frame.csv`、`summary.json`、`frames/*.ply`、`figures/*.png`
可调参数：
  - `--dataset 6666`、`--frames 200`、`--start`、`--vision`、`--weights`、`--out`、`--no-deskew`
  - `--hard-conf 0.65`、`--other-weight 0.30`、`--attenuate`
  - `--k-feature 20`、`--radius 0`（0=自适应）、`--corner-quantile 0.90`、`--planar-quantile 0.70`
  - `--corner-min-score 0.02`、`--planar-min-score 0.55`、`--corner-voxel 0.5`、`--planar-voxel 0.7`
  - `--max-corners 600`、`--max-planars 1000`、`--save-plays 3`

典型用法：
    python r02_features/scripts/extract_features.py --dataset 6666 --frames 200
    python r02_features/scripts/extract_features.py --dataset 7777 --attenuate --planar-min-score 0.30
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "6666"
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
IN_WEIGHTS = "outputs/semantics_weights_6666.npz"
OUT_DIR = ""                                                  # "" = outputs/features_<架次>
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
FEAT_FRAMES = 200
FEAT_VISION = "render"    # render | video | off
# ==============================================================================

from common.config import PipelineCfg                          # noqa: E402
from r02_features.features.pipeline import FeatureExtractor           # noqa: E402
from r02_features.features.select import FeatCfg                      # noqa: E402
from r02_features.features.semantic_weight import SemanticWeightCfg   # noqa: E402
from common.io.session import build_processor
from common.io.dataset import LidarReader, VideoReader  # noqa: E402
from r01_purification.semantics.fusion import SemanticNet                 # noqa: E402
from common.utils.ply import write_ply                         # noqa: E402

def render_figure(path: str, sem, fs, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from common.utils.plotstyle import apply_cjk_font
    apply_cjk_font()
    import matplotlib.pyplot as plt

    xyz = sem.geom.xyz
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), dpi=110)
    gray = fs.corner_idx.size + fs.planar_idx.size
    ax[0].scatter(xyz[fs.weights <= 0, 0], xyz[fs.weights <= 0, 1], s=1, c="0.8",
                  linewidths=0, label="硬禁止(水面/植被/动态)")
    m = np.ones(len(xyz), dtype=bool)
    m[fs.corner_idx] = False
    m[fs.planar_idx] = False
    ax[0].scatter(xyz[m, 0], xyz[m, 1], s=1, c="0.35", linewidths=0, label="其他")
    if fs.planar_idx.size:
        ax[0].scatter(xyz[fs.planar_idx, 0], xyz[fs.planar_idx, 1], s=6, c="#2ca02c",
                      linewidths=0, label=f"平面 {fs.planar_idx.size}")
    if fs.corner_idx.size:
        ax[0].scatter(xyz[fs.corner_idx, 0], xyz[fs.corner_idx, 1], s=8, c="#d62728",
                      linewidths=0, label=f"角/边缘 {fs.corner_idx.size}")
    ax[0].set_title("俯视：语义加权特征")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[0].axis("equal")
    ax[0].legend(fontsize=7, markerscale=2)

    order = np.argsort(fs.corner_score + fs.planar_score)
    sc = fs.corner_score + fs.planar_score
    im = ax[1].scatter(xyz[order, 0], xyz[order, 2], s=1.5, c=sc[order], cmap="inferno",
                       linewidths=0)
    ax[1].set_title("得分分布（x-z）")
    ax[1].set_xlabel("x [m]")
    ax[1].set_ylabel("z [m]")
    fig.colorbar(im, ax=ax[1], label="score × w_sem")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=FEAT_FRAMES)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--vision", default=FEAT_VISION, choices=["render", "video", "off"])
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--no-deskew", action="store_true")
    # 语义权重
    ap.add_argument("--hard-conf", type=float, default=None, help="硬禁止阈值 τ_hard")
    ap.add_argument("--other-weight", type=float, default=None, help="其他类的权重")
    ap.add_argument("--attenuate", action="store_true", help="未超阈值也按比例衰减")
    # 特征
    ap.add_argument("--k-feature", type=int, default=None)
    ap.add_argument("--radius", type=float, default=None, help="特征邻域半径上限(m)")
    ap.add_argument("--corner-quantile", type=float, default=None)
    ap.add_argument("--planar-quantile", type=float, default=None)
    ap.add_argument("--max-corners", type=int, default=None)
    ap.add_argument("--max-planars", type=int, default=None)
    ap.add_argument("--corner-voxel", type=float, default=None, help="角点 NMS 体素(m)")
    ap.add_argument("--planar-voxel", type=float, default=None, help="面点 NMS 体素(m)")
    ap.add_argument("--corner-min-score", type=float, default=None)
    ap.add_argument("--planar-min-score", type=float, default=None)
    ap.add_argument("--save-plays", type=int, default=3)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.vision.mode = args.vision
    if args.no_deskew:
        cfg.deskew.enabled = False

    fc = FeatCfg()
    if args.k_feature:
        fc.k_feature = args.k_feature
    if args.radius is not None:
        fc.radius = args.radius
    if args.corner_quantile is not None:
        fc.corner_quantile = args.corner_quantile
    if args.planar_quantile is not None:
        fc.planar_quantile = args.planar_quantile
    if args.max_corners:
        fc.max_corners = args.max_corners
    if args.max_planars:
        fc.max_planars = args.max_planars
    if args.corner_voxel:
        fc.corner_voxel = args.corner_voxel
    if args.planar_voxel:
        fc.planar_voxel = args.planar_voxel
    if args.corner_min_score is not None:
        fc.corner_min_score = args.corner_min_score
    if args.planar_min_score is not None:
        fc.planar_min_score = args.planar_min_score
    sc = SemanticWeightCfg()
    if args.hard_conf is not None:
        sc.hard_conf = args.hard_conf
    if args.other_weight is not None:
        sc.other_weight = args.other_weight
    if args.attenuate:
        sc.attenuate = True

    out_dir = args.out or os.path.join(cfg.outputs, f"features_{args.dataset}")
    os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    net = SemanticNet.load(args.weights) if args.weights and os.path.exists(args.weights) else None
    video = VideoReader(cfg.vision.video) if (args.vision == "video" and cfg.vision.video) else None
    proc = build_processor(cfg, net=net)
    proc.video = video
    fx = FeatureExtractor(cfg, fc, sc)

    f_csv = open(os.path.join(out_dir, "features.csv"), "w", newline="", encoding="utf-8")
    w_csv = csv.writer(f_csv)
    w_csv.writerow(["frame", "x", "y", "z", "type", "score", "w_sem", "curv",
                    "planarity", "linearity", "scattering", "p_static", "p_forbid",
                    "cls"])

    rows = []
    fs_list = []
    t0 = time.perf_counter()
    for n, frame in enumerate(reader_frames(cfg, args)):
        sem = proc.process(frame)
        fs = fx.extract(sem)
        fs_list.append(fs)
        s = fs.stats
        rows.append(dict(frame=sem.geom.idx, n_points=len(sem.geom.xyz),
                         n_corner=s["n_corner"], n_planar=s["n_planar"],
                         corner_thr=s["corner_thr"], planar_thr=s["planar_thr"],
                         corner_w=s["corner_w_mean"], planar_w=s["planar_w_mean"],
                         veto_ratio=s["veto_ratio"], w_mean=s["w_mean"],
                         t_ms=s["t_feat_ms"]))

        xyz = sem.geom.xyz
        d = fs.desc
        pw = fx.weights(sem)
        for typ, idx in ((1, fs.corner_idx), (2, fs.planar_idx)):
            if not len(idx):
                continue
            score = fs.corner_score if typ == 1 else fs.planar_score
            for i in idx:
                w_csv.writerow([sem.geom.idx, f"{xyz[i,0]:.3f}", f"{xyz[i,1]:.3f}",
                                f"{xyz[i,2]:.3f}", typ, f"{score[i]:.4f}",
                                f"{fs.weights[i]:.3f}", f"{d['curvature'][i]:.4f}",
                                f"{d['planarity'][i]:.4f}", f"{d['linearity'][i]:.4f}",
                                f"{d['scattering'][i]:.4f}",
                                f"{pw.p_static[i]:.3f}", f"{pw.p_forbid[i]:.3f}",
                                int(sem.point_labels[i])])

        if n in (0, args.frames // 2, args.frames - 1) and len(os.listdir(os.path.join(out_dir, "frames"))) < 8:
            tag = f"f{sem.geom.idx:04d}"
            typ = np.zeros(len(xyz))
            typ[fs.planar_idx] = 2.0
            typ[fs.corner_idx] = 1.0
            write_ply(os.path.join(out_dir, "frames", f"{tag}.ply"), xyz,
                      dict(type=typ, score=fs.corner_score + fs.planar_score,
                           w_sem=fs.weights, cls=sem.point_labels.astype(float)))
            render_figure(os.path.join(out_dir, "figures", f"{tag}.png"), sem, fs,
                          f"{cfg.dataset} frame {sem.geom.idx}: "
                          f"角 {fs.corner_idx.size} / 面 {fs.planar_idx.size} / "
                          f"禁止 {fs.stats['veto_ratio']*100:.0f}%")
        if (n + 1) % 20 == 0 or n == 0:
            print(f"frame {n+1:4d}/{args.frames}  角 {s['n_corner']:4d}  面 {s['n_planar']:4d}  "
                  f"禁止 {s['veto_ratio']*100:4.1f}%  w_mean={s['w_mean']:.2f}  {s['t_feat_ms']:.0f} ms")

    f_csv.close()
    elapsed = time.perf_counter() - t0
    if video is not None:
        video.release()

    with open(os.path.join(out_dir, "per_frame.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = FeatureExtractor.summary(fs_list)
    summary.update(dataset=cfg.dataset, vision=cfg.vision.mode,
                   weights=args.weights, frames=len(rows),
                   elapsed_s=round(elapsed, 1),
                   ms_per_frame=round(elapsed / max(len(rows), 1) * 1e3, 1),
                   feat_cfg=fc.__dict__, sem_cfg=sc.__dict__)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print("\n=== 汇总 ===")
    print(f"  帧数        {summary['frames']}")
    print(f"  平均角点数  {summary['n_corner']:.1f}")
    print(f"  平均面点数  {summary['n_planar']:.1f}")
    print(f"  角点权重    {summary['corner_w_mean']:.3f}   面点权重 {summary['planar_w_mean']:.3f}")
    print(f"  硬禁止比例  {summary['veto_ratio']*100:.1f}%")
    print(f"  耗时        {summary['elapsed_s']} s ({summary['ms_per_frame']} ms/帧)")
    print(f"  输出        {out_dir}")

def reader_frames(cfg: PipelineCfg, args):
    t_abs = None
    if args.start is not None:
        import pandas as pd
        head = pd.read_csv(cfg.lidar_path(), nrows=1)
        t_abs = float(head["timestamp"].iloc[0]) + float(args.start)
    return LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=args.frames,
                       t_start=t_abs).frames()

if __name__ == "__main__":
    import time
    main()