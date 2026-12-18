"""IMU 反向预积分（论文 B 内容 4：激光-相机时间偏差的预积分补偿）。

输入：
  - IMU 采样：`t (n,)` 秒（**以激光采样时刻为 0**）、`gyro (n,3)` rad/s、
    `accel (n,3)` m/s²（比力；静止时读数≈(0,0,+9.81)，即指向天）
  - 起始状态：激光时刻 `t_L` 的世界位姿 `(R_L, t_L)`、体坐标速度 `v_body_L`
  - 反向积分时长：时间偏差 `tau`（`t_c = t_L − tau`）
输出：
  - `BackwardState`：`R_c, t_c, v_world_c, omega_c, v_body_c`（曝光时刻的位姿/速度）
  - `synthetic_imu_from_twist()`：由等速体旋量合成 IMU（校验/消融用）
可调参数：
  - `dt` 0.5 ms（RK4 步长）、`g_world` (0,0,-9.81) m/s²（z 上，与数据一致）
  - 合成采样率 500 Hz

动力学（前向，体坐标旋量 `ξ=(v_body, omega)`）：

    R_dot = R [omega]×,   v_dot = R f + g,   p_dot = v

反推 `t_c = t_L − tau` 时令 `s = t_L − t`（s 从 0 走到 tau）反向积分，
得到 `T_wb(t_c)` 与 `v_world(t_c)`。预积分量只依赖 IMU 与 `t_L` 处初值，
不依赖地图点；这使"地图点残差 + 三状态雅可比"（论文 B 的三状态重投影）成立。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.utils.se3 import orthonormalize, skew

@dataclass
class ImuSamples:
    """IMU 采样。时间轴零点 = 激光采样时刻，因此 `t` 在 0 附近。"""

    t: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray
    g_world: tuple[float, float, float] = (0.0, 0.0, -9.81)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64).reshape(-1)
        self.gyro = np.asarray(self.gyro, dtype=np.float64).reshape(-1, 3)
        self.accel = np.asarray(self.accel, dtype=np.float64).reshape(-1, 3)
        if len(self.t) < 2:
            raise ValueError("ImuSamples 至少需要 2 个采样")
        order = np.argsort(self.t)
        self.t, self.gyro, self.accel = self.t[order], self.gyro[order], self.accel[order]

    def at(self, tq: float) -> tuple[np.ndarray, np.ndarray]:
        """线性插值取 tq 时刻的 (gyro, accel)；越界按端点保持。"""
        g = np.array([np.interp(tq, self.t, self.gyro[:, i]) for i in range(3)])
        a = np.array([np.interp(tq, self.t, self.accel[:, i]) for i in range(3)])
        return g, a

    @classmethod
    def from_series(cls, series, t0: float = 0.0) -> "ImuSamples":
        """从 `io.dataset.ImuSeries` 构造；`t0` 为 `t` 轴零点（激光采样时刻）。"""
        return cls(series.t - float(t0), series.gyro, series.accel)

@dataclass
class BackwardState:
    R: np.ndarray          # t_c 时刻 体→世界 旋转
    p: np.ndarray          # t_c 时刻 世界位置
    v_world: np.ndarray    # t_c 时刻 世界速度
    omega: np.ndarray      # t_c 时刻 体坐标角速度
    v_body: np.ndarray     # t_c 时刻 体坐标速度

def backward_state(imu: ImuSamples, R_L: np.ndarray, t_L: np.ndarray,
                   v_body_L: np.ndarray, tau: float, dt: float = 5e-4) -> BackwardState:
    """从 `t_L` 反向积分到 `t_c = t_L − tau`（RK4，`tau` 可正可负）。

    注意 `t_L` 是**世界位置**，不是时间戳；IMU 时间轴以激光时刻为 0。
    """
    R = np.array(R_L, dtype=np.float64).reshape(3, 3).copy()
    p = np.array(t_L, dtype=np.float64).reshape(3).copy()
    v = R @ np.asarray(v_body_L, dtype=np.float64).reshape(3)
    g = np.asarray(imu.g_world, dtype=np.float64).reshape(3)
    tau = float(tau)
    if abs(tau) < 1e-15:
        w, _ = imu.at(0.0)
        return BackwardState(R=R, p=p, v_world=v, omega=w, v_body=R.T @ v)

    n = max(1, int(np.ceil(abs(tau) / max(dt, 1e-6))))
    h = tau / n
    # 预先把 RK4 各阶段用到的时刻一次性插值出来（避免循环里反复 np.interp）
    t_nodes = -np.arange(n + 1, dtype=np.float64) * h
    t_mid = -(np.arange(n, dtype=np.float64) + 0.5) * h

    def _interp_arr(tq: np.ndarray):
        w = np.column_stack([np.interp(tq, imu.t, imu.gyro[:, i]) for i in range(3)])
        f = np.column_stack([np.interp(tq, imu.t, imu.accel[:, i]) for i in range(3)])
        return w, f

    w1, f1 = _interp_arr(t_nodes[:-1])
    wm, fm = _interp_arr(t_mid)
    w4, f4 = _interp_arr(t_nodes[1:])

    for i in range(n):
        k1R, k1v, k1p = -R @ skew(w1[i]), -(R @ f1[i] + g), -v
        Rm = R + 0.5 * h * k1R
        vm = v + 0.5 * h * k1v
        k2R, k2v, k2p = -Rm @ skew(wm[i]), -(Rm @ fm[i] + g), -vm
        Rm = R + 0.5 * h * k2R
        vm = v + 0.5 * h * k2v
        k3R, k3v, k3p = -Rm @ skew(wm[i]), -(Rm @ fm[i] + g), -vm
        R4 = R + h * k3R
        v4 = v + h * k3v
        k4R, k4v, k4p = -R4 @ skew(w4[i]), -(R4 @ f4[i] + g), -v4
        R = R + (h / 6.0) * (k1R + 2.0 * k2R + 2.0 * k3R + k4R)
        v = v + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        p = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        R = orthonormalize(R)
    w_c, _ = imu.at(-tau)
    return BackwardState(R=R, p=p, v_world=v, omega=w_c, v_body=R.T @ v)

def synthetic_imu_from_twist(nu, omega, R_L: np.ndarray | None = None,
                             rate: float = 500.0, t_min: float = -0.15,
                             t_max: float = 0.05,
                             g_world: tuple[float, float, float] = (0.0, 0.0, -9.81)) -> ImuSamples:
    """由常体旋量 `(nu, omega)` 合成 IMU（论文消融/自检用）。

    世界速度 `v_world(t) = R(t) nu`，`R(t) = R_L Exp(omega t)`（激光时刻为 0），
    比力 `f(t) = omega × nu − R(t)^T g`。这样反向积分应精确还原
    `T_wb(t_c) = T_L Exp(ξ (−tau))`（连续性模型下的等速旋量）。
    """
    R_L = np.eye(3) if R_L is None else np.asarray(R_L, dtype=np.float64).reshape(3, 3)
    nu = np.asarray(nu, dtype=np.float64).reshape(3)
    omega = np.asarray(omega, dtype=np.float64).reshape(3)
    g = np.asarray(g_world, dtype=np.float64).reshape(3)
    n = max(2, int(round((t_max - t_min) * rate)) + 1)
    t = np.linspace(t_min, t_max, n)
    gyro = np.tile(omega, (n, 1))
    accel = np.zeros((n, 3))
    from common.utils.se3 import so3_exp  # 局部导入避免循环
    for i, ti in enumerate(t):
        R_t = R_L @ so3_exp(omega * ti)
        accel[i] = np.cross(omega, nu) - R_t.T @ g
    return ImuSamples(t=t, gyro=gyro, accel=accel, g_world=tuple(g))
