"""IMU↔激光时延搜索：用「水面应更平」当目标函数扫时间偏移。

输入 / 输出 / 可调参数都写成文件顶部的常量（`IN_*` / `OUT_*` / `SYNC_*`）。
**注意**：结果不会自动生效——把 `outputs/imu_offset_<架次>.json` 里的
`best_offset_s` 手工填回 `DeskewCfg.time_offset` 才算用上。

两个传感器各自计时，时延会让"去畸变"补偿到错误的时刻 —— 反而是负作用。
水面在物理上永远是水平的，所以可以这样标定：

对候选时延 ``δ ∈ [−max_offset, +max_offset] s``，用 ``δ`` 补偿姿态后拟合远处水面平面，
``|acos(n_z)|`` 越小说明补偿越准；取使水面最平的那个 ``δ``。

    python r01_purification/scripts/sync_imu.py --dataset 7777 --frames 200

**判读**：最优值贴在搜索边界（±`SYNC_MAX_OFFSET`）时，说明真值在范围外——
放大 `SYNC_MAX_OFFSET` 重跑，别直接采信边界上的数。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "7777"
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
OUT_JSON = ""           # "" = outputs/timeoffset_<架次>.json
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
SYNC_FRAMES = 200
SYNC_STEP = 0.01        # 时延搜索步长（秒）
SYNC_MAX_OFFSET = 0.15  # 搜索范围 ±（秒）
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from r01_purification.preprocess import filters as F                  # noqa: E402
from r01_purification.preprocess.motion import deskew_frame            # noqa: E402
from common.utils.pcd import pca_frame                       # noqa: E402

def water_tilt(points: np.ndarray, water_z: float, rmin=10.0, rmax=40.0,
               band=0.5, iters=3) -> float:
    p = np.asarray(points, dtype=np.float64)
    r = np.linalg.norm(p[:, :2], axis=1)
    sel = (r > rmin) & (r < rmax) & (np.abs(p[:, 2] - water_z) < band)
    if sel.sum() < 80:
        return np.nan
    q = p[sel]
    n = None
    for _ in range(iters):
        c, w, V = pca_frame(q)
        n = V[:, 2]
        if n[2] < 0:
            n = -n
        d = (q - c) @ n
        s = np.median(np.abs(d)) * 1.4826 + 1e-6
        keep = np.abs(d) < max(3 * s, 0.06)
        if keep.sum() < 50:
            break
        q = q[keep]
    if n is None:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(abs(n[2]), 0.0, 1.0))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=SYNC_FRAMES)
    ap.add_argument("--step", type=float, default=SYNC_STEP)
    ap.add_argument("--max-offset", type=float, default=SYNC_MAX_OFFSET)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset,
               data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    imu = ImuSeries(cfg.imu_path())
    gate = F.GateConfig(r_min=cfg.gate.r_min, r_max=cfg.gate.r_max,
                        elev_min_deg=cfg.gate.elev_min_deg, elev_max_deg=cfg.gate.elev_max_deg)

    # 取若干帧（均匀抽样，避免只覆盖某一段）
    frames = []
    for f in LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=args.frames).frames():
        frames.append(f)
    pick = frames[:: max(1, len(frames) // 12)][:12]
    base = []
    for f in pick:
        g0 = F.spec_gate(f.xyz, gate)
        base.append((f, g0["water_z"], g0["keep"]))

    offsets = np.arange(-args.max_offset, args.max_offset + 1e-9, args.step)
    curve = []
    for off in offsets:
        vals = []
        for f, wz, keep in base:
            d = deskew_frame(f, imu, velocity_body=cfg.deskew.velocity_body,
                             time_offset=float(off), mode="world")
            g1 = F.spec_gate(d.xyz, gate, water_z=wz)
            vals.append(water_tilt(d.xyz[g1["keep"]], wz))
        curve.append(float(np.nanmedian(vals)))
        print(f"  δ={off:+.2f}s  水面倾角中位数 {curve[-1]:.3f}°")

    curve = np.array(curve)
    best = float(offsets[int(np.nanargmin(curve))])
    base_v = float(np.nanmedian([water_tilt(f.xyz[keep], wz)
                                 for f, wz, keep in base]))
    print(f"\n最优时延 δ = {best:+.2f} s（水面倾角 {np.nanmin(curve):.3f}°，"
          f"未补偿时 {base_v:.3f}°）")

    out = args.out or os.path.join(cfg.outputs, f"imu_offset_{cfg.dataset}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(dict(dataset=cfg.dataset, best_offset_s=best,
                       tilt_deg=float(np.nanmin(curve)), tilt_deg_raw=base_v,
                       offsets=[float(x) for x in offsets], curve=curve.tolist()),
                  fh, ensure_ascii=False, indent=2)
    print("已保存:", out)

if __name__ == "__main__":
    main()