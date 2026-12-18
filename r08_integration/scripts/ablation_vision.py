"""视觉分支消融：`render` 伪图像 vs `off`，同权重比剔除率与类别占比。

输入：
  - 点云/IMU；权重 `--weights`
输出：
  - `outputs/ablation_vision.json`（两模式的逐类计数与剔除率）
可调参数：
  - `--dataset 6666`、`--frames 120`、`--weights`、`--out`

没有人工标注，就用**同一帧、同一网络权重**下两种输入的输出差异来量化图像分支的作用：
类别占比变化、剔除率变化、以及"两模式标签不一致的节点比例"。

    python r08_integration/scripts/ablation_vision.py --dataset 6666 --frames 120
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "6666"
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
IN_WEIGHTS = "outputs/semantics_weights_6666.npz"
OUT_JSON = "outputs/ablation_vision.json"
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
ABL_FRAMES = 120
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from common.io.session import build_processor               # noqa: E402
from r01_purification.semantics.fusion import SemanticNet             # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES, PURGE_CLASSES  # noqa: E402

def run(cfg: PipelineCfg, imu, net, mode: str, frames: int):
    cfg.vision.mode = mode
    proc = build_processor(cfg, imu=imu, net=net)
    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=frames)
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    tot = 0
    labels_all = []
    nodes = 0
    for f in reader.frames():
        res = proc.process(f)
        counts += np.bincount(res.point_labels, minlength=len(CLASS_NAMES))
        tot += len(res.point_labels)
        nodes += len(res.sv)
        labels_all.append(res.point_labels)
    return counts, tot, nodes / max(len(labels_all), 1), labels_all

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=ABL_FRAMES)
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    imu = ImuSeries(cfg.imu_path()) if os.path.exists(cfg.imu_path()) else None
    net = SemanticNet.load(args.weights)

    res = {}
    for mode in ("render", "off"):
        counts, tot, nodes, _ = run(cfg, imu, net, mode, args.frames)
        purge = float(counts[list(PURGE_CLASSES)].sum() / max(tot, 1))
        res[mode] = dict(counts=counts.tolist(), total=int(tot), purge_ratio=purge,
                         avg_nodes=float(nodes))
        print(f"[{mode:6s}] 剔除率 {purge*100:5.2f}%  节点/帧 {nodes:.0f}  "
              + "  ".join(f"{CLASS_NAMES[c]}:{counts[c]/max(tot,1)*100:.1f}%"
                          for c in range(len(CLASS_NAMES))))

    d_purge = res["render"]["purge_ratio"] - res["off"]["purge_ratio"]
    print(f"\n剔除率差（render − off）= {d_purge*100:+.2f} 个百分点")
    out = dict(dataset=cfg.dataset, frames=args.frames, weights=args.weights,
               variants=res, delta_purge=float(d_purge))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已保存:", args.out)

if __name__ == "__main__":
    main()