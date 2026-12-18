"""IMU 预积分去运动畸变：0.5 ms 步长陀螺积分 + 加速度反解横滚/俯仰，逐点补偿。

输入：
  - `Frame`（含逐点时间戳）；`ImuSeries`
输出：
  - 去畸变后的 `(N,3)` 点云；`map_sharpness()` 给建图锐度指标
可调参数：
  - `velocity_body` (1.2, 0, 0) m/s（无 GNSS 时的平移补偿）
  - `dt` 0.0005 s（积分步长）；`mode` `world`（重力对齐）/`body`（帧末船体系）/`none`
  - `time_offset` 0.0 s（IMU↔激光时延，用 `r01_purification/scripts/sync_imu.py` 标定）
  - `voxel` 0.5 m、`min_pts` 25（`map_sharpness` 的体素/最少点数）

做法（连续时间近似）：
1. 用窗口内加速度均值反解初始横滚/俯仰，偏航置 0（设备无磁力计）；
2. 以 0.5 ms 步长对陀螺积分，得到窗口内相对姿态 R(t)；
3. 逐点把 ``t_i`` 时刻的测量投到"帧末时刻 t1 的船体系"：
   ``p' = R(t1)^T R(t_i) p_i + v_body * (t1 - t_i)``
   其中 v 为匀速平移模型（论文表 3 平均航速 1.2 m/s）。

一帧 0.1 s、船速 1.2 m/s 时平移项仅 12 cm；而横摇 ±10° 在 40 m 处造成的
畸变可达 7 m —— 旋转项才是主要贡献，这正是"去畸变"要解决的部分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.utils.se3 import (attitude_from_accel, rotation_angle, so3_exp_batch,
                         so3_log_batch)

class AttitudeModel:
    """窗口内相对姿态 R(t)：把 ``t`` 时刻船体系投到世界系（重力对齐，t0 处 yaw=0）。"""

    def __init__(self, t_grid: np.ndarray, R_grid: np.ndarray, dt: float):
        self.t = t_grid
        self.R = R_grid
        self.dt = dt

    @classmethod
    def from_imu(cls, imu, t0: float, t1: float, dt: float = 0.0005,
                 gravity_align: bool = True) -> "AttitudeModel":
        pad = 0.05
        tg = np.arange(t0 - pad, t1 + pad + dt, dt)
        g = imu.gyro_at(tg)
        R = np.empty((len(tg), 3, 3))
        R[0] = np.eye(3)
        # 增量积分（分段常量角速度，0.5 ms 内误差可忽略）
        inc = so3_exp_batch(0.5 * (g[:-1] + g[1:]) * dt)
        for k in range(len(tg) - 1):
            R[k + 1] = R[k] @ inc[k]
        if gravity_align:
            R0 = attitude_from_accel(imu.accel_at(tg).mean(0))
            R = np.einsum("ij,njk->nik", R0, R)
        return cls(tg, R, dt)

    # ------------------------------------------------------------------ #
    def rots_at(self, times: np.ndarray) -> np.ndarray:
        """批量取姿态：``(M,) -> (M,3,3)``，时刻之间做相对旋转向量插值。"""
        t = np.asarray(times, dtype=np.float64).ravel()
        tc = np.clip(t, self.t[0], self.t[-1])
        k = np.clip(np.searchsorted(self.t, tc) - 1, 0, len(self.t) - 2)
        alpha = (tc - self.t[k]) / (self.t[k + 1] - self.t[k])
        rel = so3_log_batch(np.einsum("nij,njk->nik", self.R[k].transpose(0, 2, 1),
                                      self.R[k + 1]))
        return np.einsum("nij,njk->nik", self.R[k], so3_exp_batch(rel * alpha[:, None]))

    def rot_at(self, t: float) -> np.ndarray:
        return self.rots_at(np.array([t]))[0]

@dataclass
class DeskewResult:
    xyz: np.ndarray
    t_rel: np.ndarray            # 每点相对 t1 的时间（<=0，秒）
    mean_angular_rate: float     # rad/s
    rot_displacement: float      # 窗口内姿态变化角（rad）

def deskew_frame(frame, imu, velocity_body=(1.2, 0.0, 0.0), dt: float = 0.0005,
                 t_ref: float | None = None, mode: str = "world",
                 time_offset: float = 0.0) -> DeskewResult:
    """逐点运动补偿。

    两种输出系（``mode``）：
    - ``"world"``（默认）：``p' = R(t) p + v·(t−t0)``。按重力对齐的累积姿态输出，
      帧间横摇/纵摇被抹平 —— 建图/语义都用这个，这也是"去畸变"最直观的收益；
    - ``"body"``：``p' = R(t1)ᵀ R(t) p + v·(t1−t)``，即把整帧压到帧末船体系。
      SLAM 前端用它（位姿由后端估计，帧内只补旋转）。
    """
    t1 = float(t_ref if t_ref is not None else frame.t1)
    if imu is None or len(imu.t) < 3:
        return DeskewResult(frame.xyz, frame.t - t1, 0.0, 0.0)
    # ``time_offset`` 修正 IMU 与激光的时延（两个传感器独立计时，靠标定对齐）
    model = AttitudeModel.from_imu(imu, frame.t0 + time_offset, frame.t1 + time_offset, dt=dt)
    R_pts = model.rots_at(frame.t + time_offset)
    v = np.asarray(velocity_body, dtype=np.float64).reshape(1, 3)
    if mode == "body":
        R_ref = model.rot_at(t1 + time_offset)
        dR = np.einsum("ij,njk->nik", R_ref.T, R_pts)
        out = np.einsum("nij,nj->ni", dR, frame.xyz)
        out = out + v * (t1 - frame.t).reshape(-1, 1)
    else:
        out = np.einsum("nij,nj->ni", R_pts, frame.xyz)
        out = out + v * (frame.t - frame.t0).reshape(-1, 1)
    w = np.abs(imu.gyro_at(np.array([frame.t0, frame.t1])))
    return DeskewResult(
        xyz=out,
        t_rel=frame.t - t1,
        mean_angular_rate=float(np.linalg.norm(w, axis=1).mean()),
        rot_displacement=rotation_angle(model.rot_at(t1 + time_offset).T
                                        @ model.rot_at(frame.t0 + time_offset)),
    )

def map_sharpness(points: np.ndarray, voxel: float = 0.5, min_pts: int = 25) -> dict:
    """地图锐度：体素内点云对局部平面的散度（越小越锐利）。

    没有真值轨迹时这是最实在的去畸变评价：畸变会把同一平面糊成一片。
    """
    from common.utils.pcd import pca_frame, voxel_downsample

    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) < min_pts:
        return dict(n_voxel=0, thickness_median=float("nan"), thickness_mean=float("nan"))
    _, _, inv = voxel_downsample(p, voxel)
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    bounds = np.flatnonzero(np.diff(inv_s)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(inv_s)]])
    thick = []
    for s, e in zip(starts, ends):
        if e - s < min_pts:
            continue
        _, w, _ = pca_frame(p[order[s:e]])
        thick.append(float(np.sqrt(max(w[2], 0.0))))
    if not thick:
        return dict(n_voxel=0, thickness_median=float("nan"), thickness_mean=float("nan"))
    thick = np.asarray(thick)
    return dict(n_voxel=int(len(thick)),
                thickness_median=float(np.median(thick)),
                thickness_mean=float(thick.mean()))