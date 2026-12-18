"""去畸变合成校验：给定已知旋转/速度，检查残差是否被消掉。

输入：
  - 合成点云 + 合成 IMU
输出：
  - 控制台 PASS/FAIL；退出码 0/1
可调参数：
  - 合成运动学参数写在函数内（15.14 cm → 0.00 cm）

构造静止场景（25 m 外的墙 + 地面 + 立柱），每个点在**自己的采样时刻**被传感器以
已知角速度扫到：``p_meas = R(t_i)ᵀ p_world``。这样一帧点云就不再是刚体变换能描述
的了（每点旋转不同 → 平面被"抹弯"）。用同一套 IMU 喂给 ``deskew_frame`` 后，
点云应重新成为一个刚体，与真值仅差一个整体位姿。

判据：**刚体对齐后的残差**
- 原始点云：怎么刚性对齐，残差都有 0.1~0.3 m（不可消除的涂抹）；
- 去畸变后：残差降到毫米级。

运行：python r01_purification/tests/test_deskew.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.io.dataset import Frame, ImuSeries                   # noqa: E402
from r01_purification.preprocess.motion import deskew_frame                # noqa: E402
from common.utils.se3 import so3_exp                             # noqa: E402

class FakeImu(ImuSeries):
    """不经文件，直接给定角速度（与真实数据的用法完全一致）。"""

    def __init__(self, t: np.ndarray, gyro: np.ndarray):
        self.path = "<synthetic>"
        self.t = np.asarray(t, dtype=np.float64)
        self.gyro = np.asarray(gyro, dtype=np.float64)
        self.accel = np.tile(np.array([0.0, 0.0, 9.8]), (len(self.t), 1))

def make_scene(rng, n=6000):
    parts = []
    y = rng.uniform(-12, 12, n // 3)
    z = rng.uniform(-1, 4, n // 3)
    parts.append(np.column_stack([np.full(len(y), 25.0), y, z]))       # 墙 x=25
    x = rng.uniform(2, 40, n // 3)
    y = rng.uniform(-12, 12, n // 3)
    parts.append(np.column_stack([x, y, np.zeros(len(x))]))            # 地面 z=0
    z = rng.uniform(0, 5, n // 3)
    parts.append(np.column_stack([15 + rng.normal(0, 0.05, len(z)),
                                  5 + rng.normal(0, 0.05, len(z)), z]))  # 立柱
    return np.concatenate(parts, axis=0)

def rigid_residual(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """最优刚体对齐后 a→b 的残差（RMS, 中位数），单位米。"""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    err = np.linalg.norm((a - ca) @ R.T + cb - b, axis=1)
    return float(np.sqrt(np.mean(err ** 2))), float(np.median(err))

def main():
    rng = np.random.default_rng(3)
    p_world = make_scene(rng)
    t0, dur = 1794300000.0, 0.1
    omega = np.deg2rad(np.array([0.0, 6.0, 12.0]))     # 横摇 6°/s + 偏航 12°/s
    t_pt = t0 + rng.uniform(0.0, dur, len(p_world))
    dR = np.stack([so3_exp(omega * (t - t0)) for t in t_pt])
    p_meas = np.einsum("nij,nj->ni", np.transpose(dR, (0, 2, 1)), p_world)

    order = np.argsort(t_pt)
    frame = Frame(idx=0, t0=t0, t1=t0 + dur, xyz=p_meas[order],
                  power=np.full(len(p_world), 100.0), t=t_pt[order], gap_before=0.0)
    grid = np.arange(t0 - 0.2, t0 + dur + 0.2, 0.005)
    imu = FakeImu(grid, np.tile(omega, (len(grid), 1)))
    truth = p_world[order]

    rms0, med0 = rigid_residual(p_meas[order], truth)
    print("=== 合成场景去畸变校验 ===")
    print(f"  角速度 {np.degrees(np.linalg.norm(omega)):.1f} °/s，帧内累计 "
          f"{np.degrees(np.linalg.norm(omega) * dur):.2f}°")
    print(f"  原始点云  刚体残差 RMS {rms0*100:6.2f} cm  中位 {med0*100:6.2f} cm")

    results = {}
    for mode in ("body", "world"):
        res = deskew_frame(frame, imu, velocity_body=(0, 0, 0), mode=mode)
        rms, med = rigid_residual(res.xyz, truth)
        results[mode] = (rms, med)
        print(f"  {mode:5s} 去畸变  刚体残差 RMS {rms*100:6.2f} cm  中位 {med*100:6.2f} cm"
              f"   （改善 {rms0/max(rms,1e-9):.0f}×）")

    ok = rms0 > 0.05 and all(r[0] < 0.01 for r in results.values())
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())