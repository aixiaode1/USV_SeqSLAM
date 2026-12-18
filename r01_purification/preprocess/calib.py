"""逐会话自检：用「水面应该平」判断去畸变到底帮不帮忙，决定用 `world` 还是 `none`。

输入：
  - `PipelineCfg`；`ImuSeries`；若干帧点云
输出：
  - `dict(mode, tilt_before, tilt_after)`（`probe_deskew`）
  - `water_tilt()` 返回水面法向倾角（度）
可调参数：
  - `n_frames` 10（自检帧数）；`rmin` 10 m（只用远处水面估倾角）
  - `TILT_RATIO_TOL` 1.15、`TILT_ABS_TOL` 0.05°（判定"补偿帮倒忙"的门限）

**门限为什么放宽**：原来只要补偿后比 raw 差 2% 就退回 raw。6666 实测 raw 0.179° /
补偿后 0.187°（差 0.008°，就是几帧中位数的量化噪声），却被判成"补偿帮倒忙"→ 整个会话
关掉去畸变，水位从 −0.53 m 漂到 +0.67 m，`run_purify` 的剔除率因此和语义图差了近一倍。
现在要求**同时**满足"差 15% 以上"和"绝对差 > 0.05°"才退回，噪声不再触发退回；
7777 那种 raw 0.90° → 1.59° 的真·帮倒忙仍然照样退回。
"""

from __future__ import annotations

import numpy as np

from common.config import PipelineCfg
from common.io.dataset import LidarReader
from . import filters as F
from .motion import deskew_frame
from common.utils.pcd import pca_frame

# ==== 可调参数 ====
TILT_RATIO_TOL = 1.15      # 补偿后倾角比 raw 差这么多 → 认为帮倒忙
TILT_ABS_TOL = 0.05        # 但绝对差小于这个（度）就不算，避免噪声触发退回

def water_tilt(points: np.ndarray, water_z: float, rmin: float = 10.0,
               rmax: float = 40.0, band: float = 0.5, iters: int = 3) -> float:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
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

def probe_deskew(cfg: PipelineCfg, imu, n_frames: int = 10) -> dict:
    """返回 ``dict(mode='world'|'none', tilt_raw=..., tilt_deskew=...)``。"""
    if imu is None or not cfg.deskew.enabled:
        return dict(mode="none", tilt_raw=None, tilt_deskew=None, note="no_imu")
    gate = F.GateConfig(r_min=cfg.gate.r_min, r_max=cfg.gate.r_max,
                        elev_min_deg=cfg.gate.elev_min_deg, elev_max_deg=cfg.gate.elev_max_deg)
    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=n_frames)
    raw_vals, dsk_vals = [], []
    for f in reader.frames():
        g0 = F.spec_gate(f.xyz, gate)
        raw_vals.append(water_tilt(f.xyz[g0["keep"]], g0["water_z"]))
        d = deskew_frame(f, imu, velocity_body=cfg.deskew.velocity_body,
                         mode="world", time_offset=cfg.deskew.time_offset)
        g1 = F.spec_gate(d.xyz, gate, water_z=g0["water_z"])
        dsk_vals.append(water_tilt(d.xyz[g1["keep"]], g0["water_z"]))
    a = float(np.nanmedian(raw_vals)) if raw_vals else np.nan
    b = float(np.nanmedian(dsk_vals)) if dsk_vals else np.nan
    if not np.isfinite(a) and not np.isfinite(b):
        return dict(mode="world", tilt_raw=a, tilt_deskew=b, note="no_water")
    if not np.isfinite(a):
        return dict(mode="world", tilt_raw=a, tilt_deskew=b, note="raw_no_water")
    if not np.isfinite(b):
        return dict(mode="none", tilt_raw=a, tilt_deskew=b, note="deskew_no_water")
    worse = (b > a * TILT_RATIO_TOL) and (b - a > TILT_ABS_TOL)
    mode = "none" if worse else "world"
    return dict(mode=mode, tilt_raw=a, tilt_deskew=b,
                note="raw_better" if worse else "deskew_ok")