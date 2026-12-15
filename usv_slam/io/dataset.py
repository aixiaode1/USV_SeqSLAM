"""数据读取：激光点云流式分帧、IMU 序列插值、视频按时间取帧。

输入：
  - `<data_root>/LIDAR/<dataset>_radar.csv`（列 x,y,z,power,timestamp）
  - `<data_root>/IMU/<dataset>_imu.csv`（陀螺/加速度）
  - `<data_root>/videoi/*.mp4`（可选，`VideoReader`）
输出：
  - `LidarReader.frames()` 逐帧产出 `Frame(idx,t0,t1,xyz,power,t,gap_before)`
  - `ImuSeries.gyro_at/accel_at(t)` 返回插值后的 3 维向量
  - `VideoReader.frame_at(sec)` 返回 BGR 图像
可调参数：
  - `dt` 0.1 s（10 Hz 分帧，按 `floor((t−t0)/dt)` 切）
  - `max_frames` None（不限）；`t_start`/`t_end` None（不截时段）
  - `chunk_rows` 流式读取的块大小（大文件不全量载入）

CSV 口径（见 docs/数据说明.md）：
    点云 15 列 ``timestamp,range,doppler,azimuth,elevation,power,x,y,z,comp_height,
    comp_velocity,u,v,label,instance``，其中真值只有 ``x, y, z, power, timestamp``；
    坐标系右手系，x 前 / y 左 / z 上，原点在光心。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

LIDAR_COLUMNS = [
    "timestamp", "range", "doppler", "azimuth", "elevation", "power",
    "x", "y", "z", "comp_height", "comp_velocity", "u", "v", "label", "instance",
]

@dataclass
class Frame:
    """一帧点云。``t`` 为逐点时间戳（秒），用于运动畸变校正。"""

    idx: int
    t0: float
    t1: float
    xyz: np.ndarray            # (N,3) float64
    power: np.ndarray          # (N,)
    t: np.ndarray              # (N,)
    gap_before: float = 0.0    # 与上一帧的时间间隔（> 1.5*dt 说明有丢帧）
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.xyz)

class LidarReader:
    """按固定时间窗切帧的流式读取器（10 Hz → ``dt=0.1``）。

    只读 4 个必要列，内存占用与总点数无关，可直接跑 5.7 GB 的 ``w18``。
    """

    def __init__(self, path: str, dt: float = 0.1, max_frames: int | None = None,
                 t_start: float | None = None, t_end: float | None = None,
                 chunk_rows: int = 1_000_000):
        self.path = path
        self.dt = float(dt)
        self.max_frames = max_frames
        self.t_start = t_start
        self.t_end = t_end
        self.chunk_rows = chunk_rows
        head = pd.read_csv(path, nrows=1)
        self.t_origin = float(head["timestamp"].iloc[0])

    # ------------------------------------------------------------------ #
    def frames(self) -> Iterator[Frame]:
        dt = self.dt
        buf_t, buf_p, buf_xyz = [], [], []
        cur_idx = None
        cur_t0 = None
        last_t1 = None
        emitted = 0
        reader = pd.read_csv(
            self.path,
            usecols=["timestamp", "power", "x", "y", "z"],
            dtype={"timestamp": np.float64, "power": np.float32,
                   "x": np.float32, "y": np.float32, "z": np.float32},
            chunksize=self.chunk_rows,
        )
        for chunk in reader:
            ts = chunk["timestamp"].to_numpy()
            pw = chunk["power"].to_numpy()
            xyz = chunk[["x", "y", "z"]].to_numpy(dtype=np.float64)
            if self.t_start is not None or self.t_end is not None:
                m = np.ones(len(ts), dtype=bool)
                if self.t_start is not None:
                    m &= ts >= self.t_start
                if self.t_end is not None:
                    m &= ts <= self.t_end
                if not np.any(m):
                    if self.t_end is not None and len(ts) and ts.min() > self.t_end:
                        return
                    continue
                if not m.all():
                    ts, pw, xyz = ts[m], pw[m], xyz[m]
            fidx = np.floor((ts - self.t_origin) / dt).astype(np.int64)
            if cur_idx is None:
                cur_idx = int(fidx[0])
                cur_t0 = self.t_origin + cur_idx * dt
            # 逐帧边界切分
            boundaries = np.flatnonzero(np.diff(fidx)) + 1
            starts = np.concatenate([[0], boundaries])
            ends = np.concatenate([boundaries, [len(fidx)]])
            for s, e in zip(starts, ends):
                f = int(fidx[s])
                if f == cur_idx:
                    buf_t.append(ts[s:e]); buf_p.append(pw[s:e]); buf_xyz.append(xyz[s:e])
                else:
                    # 先把缓存的帧发出去
                    if buf_xyz and (cur_idx is not None):
                        fr = self._make(cur_idx, cur_t0, buf_t, buf_p, buf_xyz, last_t1)
                        if fr is not None:
                            last_t1 = fr.t1
                            emitted += 1
                            yield fr
                            if self.max_frames and emitted >= self.max_frames:
                                return
                    # 跨过空帧：只跳过，不补空帧（下游用 gap_before 判断）
                    gap = (f - cur_idx - 1) * dt
                    cur_idx = f
                    cur_t0 = self.t_origin + f * dt
                    buf_t = [ts[s:e]]; buf_p = [pw[s:e]]; buf_xyz = [xyz[s:e]]
                    if gap > 0:
                        self._pending_gap = gap
        if buf_xyz:
            fr = self._make(cur_idx, cur_t0, buf_t, buf_p, buf_xyz, last_t1)
            if fr is not None and (not self.max_frames or emitted < self.max_frames):
                yield fr

    def _make(self, idx, t0, buf_t, buf_p, buf_xyz, last_t1) -> Frame | None:
        if not buf_xyz:
            return None
        t = np.concatenate(buf_t)
        p = np.concatenate(buf_p)
        xyz = np.concatenate(buf_xyz)
        keep = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
        t, p, xyz = t[keep], p[keep], xyz[keep]
        if len(t) == 0:
            return None
        order = np.argsort(t, kind="stable")
        gap = 0.0
        if last_t1 is not None:
            gap = max(0.0, float(t[order[0]]) - last_t1 - self.dt)
        return Frame(idx=idx, t0=float(t0), t1=float(t0 + self.dt),
                     xyz=xyz[order], power=p[order], t=t[order], gap_before=gap)

class ImuSeries:
    """IMU 序列（200 Hz，只有 6 个真实物理量：3 角速度 + 3 加速度）。

    ``yaw`` / 磁场在本设备上恒为空，见 docs/数据说明.md。
    """

    def __init__(self, path: str):
        d = pd.read_csv(path)
        self.path = path
        self.t = d["timestamp"].to_numpy(dtype=np.float64)
        self.gyro = d[["angular_velocity_x", "angular_velocity_y",
                       "angular_velocity_z"]].to_numpy(dtype=np.float64)
        self.accel = d[["linear_acceleration_x", "linear_acceleration_y",
                        "linear_acceleration_z"]].to_numpy(dtype=np.float64)
        order = np.argsort(self.t)
        self.t, self.gyro, self.accel = self.t[order], self.gyro[order], self.accel[order]

    def __len__(self) -> str:
        return str(len(self.t))

    @property
    def span(self) -> tuple[float, float]:
        return float(self.t[0]), float(self.t[-1])

    def gyro_at(self, t: np.ndarray) -> np.ndarray:
        """线性插值角速度（超出范围取端点）。"""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        g = np.empty((len(t), 3))
        for j in range(3):
            g[:, j] = np.interp(t, self.t, self.gyro[:, j])
        return g

    def accel_at(self, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        a = np.empty((len(t), 3))
        for j in range(3):
            a[:, j] = np.interp(t, self.t, self.accel[:, j])
        return a

class VideoReader:
    """单个 mp4 读取器；按需 seek 到指定秒数（BGR 帧）。"""

    def __init__(self, path: str):
        import cv2  # 延迟导入，无视频时不必依赖

        self._cv2 = cv2
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"无法打开视频: {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 15.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.n_frames / self.fps if self.fps else 0.0
        self._last_idx = -1

    def frame_at(self, t_sec: float) -> np.ndarray | None:
        if t_sec < 0 or t_sec >= self.duration:
            return None
        idx = int(round(t_sec * self.fps))
        idx = min(max(idx, 0), max(self.n_frames - 1, 0))
        if idx != self._last_idx + 1:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        self._last_idx = idx if ok else -1
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()

def resolve(root: str, rel: str) -> str:
    return os.path.normpath(os.path.join(root, rel))