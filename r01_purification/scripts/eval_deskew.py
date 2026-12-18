"""去畸变对照：按距离分箱统计局部平面残差与水面倾角。

输入：
  - 点云/IMU
输出：
  - `outputs/deskew_eval.json`（+ 同目录 csv）
可调参数：
  - `--dataset 6666`、`--frames 200`、`--k 10`（局部平面邻域）、`--out`

指标定义：对每个点取 k=10 近邻拟合局部平面，``RMS = sqrt(λmin)``（点到平面的均方根距离）。
- 船在摇 → 一帧内被"旋转涂抹" → 同一个物理平面上的点不再共面 → RMS 随距离增大；
- IMU 逐点补偿后 RMS 应该明显下降，尤其是 20 m 以外。

这个量对每个点都算得出，不依赖聚类，也不受"船在动"影响（同帧内比较），
所以 raw / deskew 两组可以直接对照。

    python r01_purification/scripts/eval_deskew.py --dataset 6666 --frames 200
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
OUT_JSON = "outputs/deskew_eval.json"
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
DESKEW_FRAMES = 200
DESKEW_K = 10          # 邻域点数（评估用的)
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from r01_purification.preprocess import filters as F                  # noqa: E402
from r01_purification.preprocess.motion import deskew_frame            # noqa: E402
from common.utils.knn import GridNN                          # noqa: E402

def local_plane_rms(xyz: np.ndarray, k: int = 10, res: float = 1.2) -> np.ndarray:
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(p) < k + 2:
        return np.zeros(len(p))
    idx, _ = GridNN(p, res).query_knn(p, k + 1)
    valid = idx >= 0
    nb = np.where(valid, idx, 0)
    X = p[nb]
    mask = (valid & (nb != np.arange(len(p))[:, None])).astype(np.float64)
    cnt = np.maximum(mask.sum(1), 1)
    m3 = mask[..., None]
    mean = (X * m3).sum(1) / cnt[:, None]
    Xc = (X - mean[:, None, :]) * m3
    C = np.einsum("nki,nkj->nij", Xc, Xc) / cnt[:, None, None]
    w, _ = np.linalg.eigh(C)
    return np.sqrt(np.clip(w[:, 0], 0.0, None))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=DESKEW_FRAMES)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--k", type=int, default=DESKEW_K)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset,
               data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    imu = ImuSeries(cfg.imu_path())
    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=args.frames)
    gate = F.GateConfig(r_min=cfg.gate.r_min, r_max=cfg.gate.r_max,
                        elev_min_deg=cfg.gate.elev_min_deg, elev_max_deg=cfg.gate.elev_max_deg)

    rows = []
    for n, frame in enumerate(reader.frames()):
        d = deskew_frame(frame, imu, velocity_body=cfg.deskew.velocity_body)
        g0 = F.spec_gate(frame.xyz, gate)
        g1 = F.spec_gate(d.xyz, gate, water_z=g0["water_z"])
        for tag, xyz, keep in (("raw", frame.xyz, g0["keep"]), ("deskew", d.xyz, g1["keep"])):
            pts = xyz[keep]
            rms = local_plane_rms(pts, k=args.k)
            r = np.linalg.norm(pts, axis=1)
            rows.append(dict(frame=frame.idx, variant=tag, rot_deg=float(np.degrees(d.rot_displacement)),
                             **{f"b{lo}": float(np.median(rms[(r >= lo) & (r < lo + 5)]))
                                if ((r >= lo) & (r < lo + 5)).sum() > 30 else np.nan
                                for lo in range(0, 60, 5)},
                             rms_all=float(np.median(rms))))
        if (n + 1) % 25 == 0:
            print(f"  frame {n+1}/{args.frames}")

    import pandas as pd
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out.replace(".json", ".csv"), index=False)

    bins = [f"b{lo}" for lo in range(0, 60, 5)]
    summary = {}
    print(f"\n{'距离段':>8s} {'raw RMS':>9s} {'deskew':>9s} {'改善':>8s} {'帧数':>5s}")
    for b in bins:
        a = df[df.variant == "raw"][b].dropna()
        c = df[df.variant == "deskew"][b].dropna()
        if len(a) < 5 or len(c) < 5:
            continue
        lo = int(b[1:])
        ra, rc = float(a.median()), float(c.median())
        print(f"{lo:3d}-{lo+5:<4d} {ra:9.3f} {rc:9.3f} {(ra-rc)/ra*100:7.1f}% {len(a):5d}")
        summary[b] = dict(range_m=[lo, lo + 5], raw=ra, deskew=rc,
                          improve_pct=(ra - rc) / ra * 100, n=int(len(a)))
    a = float(df[df.variant == "raw"].rms_all.median())
    c = float(df[df.variant == "deskew"].rms_all.median())
    print(f"{'全部':>8s} {a:9.3f} {c:9.3f} {(a-c)/a*100:7.1f}%")
    summary["all"] = dict(raw=a, deskew=c, improve_pct=(a - c) / a * 100, n=len(df) // 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(dataset=cfg.dataset, frames=args.frames, k=args.k,
                       summary=summary), f, ensure_ascii=False, indent=2)
    print(f"\n已保存 {args.out}")

if __name__ == "__main__":
    main()