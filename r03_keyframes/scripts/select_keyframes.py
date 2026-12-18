"""晃动否决关键帧筛选 —— 运行脚本。

输入：
  - 点云/IMU（同 run_purify）；语义权重 `--weights`；位姿复用 `proc.tracker.ego`
输出：
  - `outputs/keyframes_<架次>/`：`frames.csv`、`keyframes.txt`、`summary.json`、`figures/timeline.png`
可调参数：
  - `--dataset 6666`、`--frames 300`、`--start`、`--vision off`、`--weights`、`--out`、`--no-deskew`
  - 判据：`--min-disp 0.6`、`--min-rot 6`、`--static-ratio 0.55`、`--min-cover 0.30`
  - `--sway-max 6.0`、`--votes 2`、`--min-interval 3`、`--max-interval 40`
  - `--adapt-window 5`、`--adapt-max 20`、`--require-motion`（论文 B 默认 off，作消融）

一条命令跑完：语义 → 特征 → 跟踪（取位姿增量）→ 四项判据打分 → 选关键帧 → 出表出图。

    python r03_keyframes/scripts/select_keyframes.py --dataset 6666 --frames 300
    python r03_keyframes/scripts/select_keyframes.py --dataset 7777 --frames 300 --sway-max 8

输出（``outputs/keyframes_<dataset>/``）：
    frames.csv      逐帧：位姿、位移/转角、静态特征占比、构筑物覆盖率、晃动 RMS、票数、是否关键帧、原因
    keyframes.txt   关键帧帧号列表（给后端用）
    summary.json    关键帧比例、间隔分布、否决帧数、自适应阈值统计
    figures/timeline.png  晃动曲线 + 阈值 + 关键帧位置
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
OUT_JSON = ""                                                 # "" = outputs/keyframes_<架次>.json
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
KEY_FRAMES = 300
KEY_VISION = "off"        # off | render | video
KEY_DESKEW = True         # 关掉可用 --no-deskew
# ==============================================================================

from common.config import PipelineCfg                        # noqa: E402
from r02_features.features.pipeline import FeatureExtractor        # noqa: E402
from r02_features.features.select import FeatCfg                   # noqa: E402
from r03_keyframes.frontend.keyframe import (KeyframeCfg, KeyframeSelector, Pose2D,  # noqa: E402
                                        static_feature_ratio, structure_cover, sway_rms)
from common.io.session import build_processor, load_imu
from common.io.dataset import LidarReader        # noqa: E402
from r01_purification.semantics.fusion import SemanticNet             # noqa: E402

def plot_timeline(path: str, rows, thresh_hist, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from common.utils.plotstyle import apply_cjk_font
    apply_cjk_font()
    import matplotlib.pyplot as plt

    idx = [r["idx"] for r in rows]
    sway = [r["sway_rms"] for r in rows]
    kf = [r["idx"] for r in rows if r["kf"]]
    votes = [r["votes"] for r in rows]

    fig, ax = plt.subplots(3, 1, figsize=(10, 6.2), dpi=110, sharex=True)
    ax[0].plot(idx, sway, lw=1, c="#1f77b4", label="晃动角速度 RMS")
    ax[0].plot(idx, thresh_hist, lw=1, ls="--", c="#d62728", label="当前晃动阈值（自适应）")
    for k in kf:
        ax[0].axvline(k, color="0.75", lw=0.6, zorder=0)
    ax[0].set_ylabel("°/s")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].set_title(title)

    ax[1].plot(idx, votes, lw=1, c="#2ca02c")
    ax[1].set_ylabel("满足判据数")
    ax[1].set_yticks([0, 1, 2, 3])

    ax[2].plot(idx, [r["static_ratio"] for r in rows], lw=1, label="静态特征占比", c="#9467bd")
    ax[2].plot(idx, [r["cover"] for r in rows], lw=1, label="构筑物覆盖率", c="#8c564b")
    ax[2].set_ylabel("比例")
    ax[2].set_xlabel("帧号")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=KEY_FRAMES)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--vision", default=KEY_VISION, choices=["render", "video", "off"])
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--no-deskew", action="store_true")
    # 关键帧判据
    ap.add_argument("--min-disp", type=float, default=None)
    ap.add_argument("--min-rot", type=float, default=None, help="转角阈值(°)")
    ap.add_argument("--static-ratio", type=float, default=None)
    ap.add_argument("--min-cover", type=float, default=None)
    ap.add_argument("--sway-max", type=float, default=None, help="晃动 RMS 阈值(°/s)")
    ap.add_argument("--votes", type=int, default=None, help="至少满足几条判据")
    ap.add_argument("--min-interval", type=int, default=None)
    ap.add_argument("--max-interval", type=int, default=None)
    ap.add_argument("--adapt-window", type=int, default=None)
    ap.add_argument("--adapt-max", type=float, default=None)
    ap.add_argument("--require-motion", action="store_true",
                    help="论文 B 默认不要求位移/旋转；加此开关作消融对照")
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.vision.mode = args.vision
    if args.no_deskew:
        cfg.deskew.enabled = False

    kcfg = KeyframeCfg()
    for name, val in (("min_disp", args.min_disp), ("min_rot_deg", args.min_rot),
                      ("min_static_ratio", args.static_ratio), ("min_cover", args.min_cover),
                      ("sway_rms_max", args.sway_max), ("votes_required", args.votes),
                      ("min_interval", args.min_interval), ("max_interval", args.max_interval),
                      ("adapt_window", args.adapt_window), ("adapt_max", args.adapt_max)):
        if val is not None:
            setattr(kcfg, name, val)
    if args.require_motion:
        kcfg.require_motion = True

    out_dir = args.out or os.path.join(cfg.outputs, f"keyframes_{args.dataset}")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)

    net = SemanticNet.load(args.weights) if (args.weights and os.path.exists(args.weights)) else None
    imu = load_imu(cfg)
    proc = build_processor(cfg, net=net, imu=imu)
    fx = FeatureExtractor(cfg, FeatCfg())
    pose = Pose2D()
    sel = KeyframeSelector(kcfg)

    rows = []
    for n, frame in enumerate(LidarReader(cfg.lidar_path(), dt=cfg.frame_dt,
                                          max_frames=args.frames).frames()):
        sem = proc.process(frame)
        fs = fx.extract(sem)

        # 位姿增量来自语义阶段的帧间刚体配准（process() 内部已经做过一次，直接复用）
        R_inc, t_inc = proc.tracker.ego
        pose.update(R_inc, t_inc)

        # ① 位移/旋转在 decide() 里算（相对上一关键帧）
        # ② 有效静态特征占比
        sr = static_feature_ratio(fs, kcfg.static_min_w)
        # ③ 静态构筑物掩码覆盖率（用点级 p_static，与特征权重同源）
        pw = fx.weights(sem)
        cov = structure_cover(sem.geom.xyz, pw.p_static, kcfg)
        # ④ 晃动角速度 RMS（IMU，帧窗口）
        sw = 0.0
        if imu is not None:
            tt = np.linspace(frame.t0, frame.t1, 20)
            sw = sway_rms(imu.gyro_at(tt))

        sc = sel.decide(frame.idx, pose.R, pose.t, sw, sr, cov)
        rows.append(sc.as_row())
        if (n + 1) % 25 == 0 or n == 0:
            print(f"frame {n+1:4d}  sway={sw:5.2f}°/s  votes={sc.votes}  "
                  f"kf={'Y' if sc.is_keyframe else '-'} ({sc.reason})  n_kf={sum(r['kf'] for r in rows)}")

    with open(os.path.join(out_dir, "frames.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    kfs = [r["idx"] for r in rows if r["kf"]]
    with open(os.path.join(out_dir, "keyframes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(str(i) for i in kfs) + "\n")

    summ = sel.summary()
    summ.update(dataset=cfg.dataset, cfg=kcfg.__dict__)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2)

    plot_timeline(os.path.join(out_dir, "figures", "timeline.png"), rows,
                  sel.thresh_history,
                  f"{cfg.dataset}: 关键帧 {summ['n_keyframes']}/{summ['frames']} "
                  f"({summ['kf_ratio']*100:.0f}%)  否决 {summ['veto_frames']} 帧")

    print("\n=== 关键帧汇总 ===")
    print(f"  帧数 {summ['frames']}  关键帧 {summ['n_keyframes']} ({summ['kf_ratio']*100:.1f}%)")
    print(f"  间隔 均值 {summ['interval_mean']:.1f} / 最小 {summ['interval_min']} / 最大 {summ['interval_max']}")
    print(f"  晃动 RMS 均值 {summ['sway_mean']:.2f}°/s 最大 {summ['sway_max']:.2f}°/s")
    print(f"  否决帧 {summ['veto_frames']}  自适应上调 {summ['n_adapt']} 次，"
          f"阈值 {kcfg.sway_rms_max:.1f} → {summ['thresh_final']:.2f}°/s")
    print(f"  原因分布 {summ['by_reason']}")
    print(f"  输出 {out_dir}")

if __name__ == "__main__":
    main()