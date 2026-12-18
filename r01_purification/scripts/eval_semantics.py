"""无语义真值时的可核查评测：水面带召回、结构误删、规则一致、时序一致、类条件签名。

输入：
  - `outputs/semantics_weights_<dataset>.npz`；点云/IMU
输出：
  - `outputs/eval_semantics_<dataset>.json`、`outputs/eval_semantics_<dataset>_signature.csv`
可调参数：
  - `--dataset 6666`、`--frames 120`、`--weights`、`--vision render`、`--out`（空=默认路径）

指标设计（数据没有人工标注，所以全部用**物理约束**来检验）：

1. **水面带召回**：落在水面带（|z_rel|<0.5、法向近竖直）的点，被剔除的比例 —— 越高越好；
2. **结构误删率**：明显是结构（z_rel>2 m 且面性/线性高）的点，被剔除的比例 —— 越低越好；
3. **类条件几何签名**：每一类的 z_rel、|n_z|、面性、散射度、反射率均值，
   应该自洽（水面 z_rel≈0 且法向竖直；桥墩 z_rel 高；植被散射大）；
4. **与规则一致率**：网络输出与规则伪标签的逐点一致率（规则是教师，但不必 100% 相同）；
5. **时序一致性**：相邻帧同一位置（1 m 内）的节点标签保持不变的比率。

    python r01_purification/scripts/eval_semantics.py --dataset 6666 --frames 120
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
IN_WEIGHTS = "outputs/semantics_weights_6666.npz"             # 训练好的权重
OUT_JSON = ""                                                 # "" = outputs/eval_semantics_<架次>.json
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
EVAL_FRAMES = 120
EVAL_VISION = "render"
# ==============================================================================

from common.config import PipelineCfg                        # noqa: E402
from common.io.session import build_processor
from common.io.dataset import LidarReader         # noqa: E402
from r01_purification.semantics.fusion import SemanticNet              # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES  # noqa: E402
from r01_purification.semantics.supervoxel import NODE_STAT_NAMES       # noqa: E402
from common.utils.knn import GridNN                          # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=EVAL_FRAMES)
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--vision", default=EVAL_VISION)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.vision.mode = args.vision
    net = SemanticNet.load(args.weights) if os.path.exists(args.weights) else None
    proc = build_processor(cfg, net=net)

    idx = {n: i for i, n in enumerate(NODE_STAT_NAMES)}
    rows = []
    water_tot = water_hit = 0
    struct_tot = struct_hit = 0
    agree = agree_tot = 0
    tp = np.zeros(7)
    prev_xy = prev_lab = None
    stable = unstable = 0

    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=args.frames)
    for n, frame in enumerate(reader.frames()):
        res = proc.process(frame)
        xyz, lab, purge = res.geom.xyz, res.point_labels, res.purge
        z_rel = xyz[:, 2] - res.geom.water_z
        nz = np.abs(res.geom.prior[:, 5])
        planar = res.geom.prior[:, 7]
        linear = res.geom.prior[:, 8]
        scat = res.geom.prior[:, 9]

        # ① 水面带召回 / ② 结构误删
        wm = (np.abs(z_rel) < 0.5) & (nz > 0.8) & (np.linalg.norm(xyz[:, :2], axis=1) > 4)
        sm = (z_rel > 2.0) & ((planar > 0.3) | (linear > 0.6)) & (np.linalg.norm(xyz[:, :2], axis=1) > 4)
        water_tot += int(wm.sum())
        water_hit += int((wm & purge).sum())
        struct_tot += int(sm.sum())
        struct_hit += int((sm & purge).sum())

        # ④ 与规则一致率
        rules_lab = res.rules["labels"]
        valid = res.rules["conf"] > 0
        agree += int((res.node_labels[valid] == rules_lab[valid]).sum())
        agree_tot += int(valid.sum())

        # ③ 类条件签名（节点级，按点数加权）
        cnt = res.sv.node_count.astype(np.float64)
        for c in range(7):
            m = res.node_labels == c
            if m.any():
                rows.append(dict(frame=n, cls=c, n=int(cnt[m].sum()),
                                 zrel=float(np.average(res.sv.node_stats[m, idx["zrel_mean"]], weights=cnt[m])),
                                 nz=float(np.average(np.abs(res.sv.node_stats[m, idx["nz"]]), weights=cnt[m])),
                                 planar=float(np.average(res.sv.node_stats[m, idx["planarity"]], weights=cnt[m])),
                                 scatter=float(np.average(res.sv.node_stats[m, idx["scattering"]], weights=cnt[m])),
                                 refl=float(np.average(res.sv.node_stats[m, idx["reflect_mean"]], weights=cnt[m]))))

        # ⑤ 时序一致性
        if prev_xy is not None and len(prev_xy) and len(res.sv.node_xyz):
            j, _ = GridNN(prev_xy, 1.0).query_knn(res.sv.node_xyz, 1, max_r=1.0)
            m = j[:, 0] >= 0
            if m.any():
                stable += int((prev_lab[j[m, 0]] == res.node_labels[m]).sum())
                unstable += int(m.sum())
        prev_xy, prev_lab = res.sv.node_xyz.copy(), res.node_labels.copy()

        if (n + 1) % 30 == 0:
            print(f"  frame {n+1}/{args.frames}")

    import pandas as pd
    df = pd.DataFrame(rows)
    out = args.out or f"outputs/eval_semantics_{args.dataset}.json"
    summary = dict(
        dataset=cfg.dataset, frames=args.frames, vision=cfg.vision.mode,
        water_band_recall=water_hit / max(water_tot, 1),
        struct_false_removal=struct_hit / max(struct_tot, 1),
        rule_agreement=agree / max(agree_tot, 1),
        temporal_consistency=stable / max(unstable, 1),
        n_water_band=water_tot, n_struct=struct_tot,
    )

    print("\n=== 语义净化评测 ===")
    print(f"  水面带召回率      {summary['water_band_recall']*100:5.1f}%  (n={water_tot})")
    print(f"  结构误删率        {summary['struct_false_removal']*100:5.1f}%  (n={struct_tot})")
    print(f"  与规则一致率      {summary['rule_agreement']*100:5.1f}%")
    print(f"  相邻帧标签一致率  {summary['temporal_consistency']*100:5.1f}%")

    print(f"\n{'类别':<10s} {'点数':>8s} {'z_rel':>7s} {'|nz|':>6s} {'面性':>6s} {'散射':>6s} {'反射率':>7s}")
    sig = {}
    for c in range(7):
        d = df[df.cls == c]
        if d.empty:
            continue
        sig[CLASS_NAMES[c]] = dict(
            n=int(d.n.sum()), zrel=float(np.average(d.zrel, weights=d.n)),
            nz=float(np.average(d.nz, weights=d.n)),
            planar=float(np.average(d.planar, weights=d.n)),
            scatter=float(np.average(d.scatter, weights=d.n)),
            refl=float(np.average(d.refl, weights=d.n)))
        s = sig[CLASS_NAMES[c]]
        print(f"{CLASS_NAMES[c]:<10s} {s['n']:8d} {s['zrel']:7.2f} {s['nz']:6.2f} "
              f"{s['planar']:6.2f} {s['scatter']:6.2f} {s['refl']:7.3f}")
    summary["class_signature"] = sig
    summary["purge_ratio"] = float(df.n.sum() and 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    df.to_csv(out.replace(".json", "_signature.csv"), index=False)
    print("\n已保存:", out)

if __name__ == "__main__":
    main()