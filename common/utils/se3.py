"""李群工具：SO(3)/SE(3) 的 exp/log、旋转角、由加速度估计姿态。

输入：
  - 旋转向量/旋转矩阵/四元数（numpy）
输出：
  - 对应矩阵/向量；`rotation_angle()` 返回夹角（度或弧度）
可调参数：
  - 数值 eps（1e-12 量级，防除零）

统一约定（与雷达数据一致，见 docs/数据说明）：
    右手系，x 朝前、y 朝左、z 朝上；旋转矩阵 R 表示 ``p_world = R * p_body + t``。

论文对应：位姿变换 T(t,t+1) 即本文 `se3_compose` 的组合结果。
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12

# --------------------------------------------------------------------------- #
# 基本工具
# --------------------------------------------------------------------------- #
def skew(v: np.ndarray) -> np.ndarray:
    """3 维向量 -> 反对称矩阵 [v]_x。"""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -v[2], v[1]],
         [v[2], 0.0, -v[0]],
         [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )

def hat(xi: np.ndarray) -> np.ndarray:
    """6 维李代数 -> 4x4 矩阵（se(3) 的 hat 算子）。"""
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    m = np.zeros((4, 4), dtype=np.float64)
    m[:3, :3] = skew(xi[:3])
    m[:3, 3] = xi[3:]
    return m

def orthonormalize(R: np.ndarray) -> np.ndarray:
    """用 SVD 把近似旋转矩阵拉回 SO(3)（数值漂移的兜底）。"""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    return U @ D @ Vt

# --------------------------------------------------------------------------- #
# SO(3) 指数/对数（Rodrigues）
# --------------------------------------------------------------------------- #
def so3_exp(w: np.ndarray) -> np.ndarray:
    """旋转向量 -> 旋转矩阵。小角度用二阶泰勒，避免 0/0。"""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta2 = float(w @ w)
    theta = np.sqrt(theta2)
    K = skew(w)
    if theta < 1e-8:
        # exp ≈ I + K + K²/2
        return np.eye(3) + K + 0.5 * (K @ K)
    a = np.sin(theta) / theta
    b = (1.0 - np.cos(theta)) / theta2
    return np.eye(3) + a * K + b * (K @ K)

def so3_log(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 旋转向量（角度 ∈ [0, π]）。"""
    R = np.asarray(R, dtype=np.float64)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if np.pi - theta < 1e-6:
        # 接近 π：从对角线取轴
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] < _EPS:
            return np.zeros(3)
        axis = A[:, k] / axis[k]
        axis = axis / (np.linalg.norm(axis) + _EPS)
        return axis * theta
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )

def so3_exp_batch(w: np.ndarray) -> np.ndarray:
    """批量 SO(3) 指数映射：``(N,3) -> (N,3,3)``（向量化，去畸变用）。"""
    w = np.asarray(w, dtype=np.float64).reshape(-1, 3)
    theta2 = np.einsum("ij,ij->i", w, w)
    theta = np.sqrt(theta2)
    small = theta < 1e-8
    th = np.where(small, 1.0, theta)[:, None, None]
    # K = [w]_x
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1] = -w[:, 2]; K[:, 0, 2] = w[:, 1]
    K[:, 1, 0] = w[:, 2];  K[:, 1, 2] = -w[:, 0]
    K[:, 2, 0] = -w[:, 1]; K[:, 2, 1] = w[:, 0]
    a = np.where(small, 1.0, np.sin(theta) / np.where(small, 1.0, theta))[:, None, None]
    b = np.where(small, 0.5, (1.0 - np.cos(theta)) / np.where(small, 1.0, theta2))[:, None, None]
    R = np.eye(3)[None] + a * K + b * (K @ K)
    return R

def so3_log_batch(R: np.ndarray) -> np.ndarray:
    """批量 SO(3) 对数映射：``(N,3,3) -> (N,3)``。接近 π 的少数样本走标量分支。"""
    R = np.asarray(R, dtype=np.float64)
    cos_t = np.clip((np.einsum("nii->n", R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2],
                  R[:, 0, 2] - R[:, 2, 0],
                  R[:, 1, 0] - R[:, 0, 1]], axis=1)
    out = np.zeros_like(v)
    normal = (theta > 1e-8) & (np.pi - theta > 1e-6)
    out[normal] = v[normal] * (theta[normal] / (2.0 * np.sin(theta[normal])))[:, None]
    tiny = theta <= 1e-8
    out[tiny] = 0.5 * v[tiny]
    risky = np.flatnonzero(~(normal | tiny))
    for i in risky:
        out[i] = so3_log(R[i])
    return out

def so3_left_jacobian(w: np.ndarray) -> np.ndarray:
    """SO(3) 左雅可比 J_l(w)，SE(3) 指数映射与位姿图求导都要用。"""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-8:
        return np.eye(3) + 0.5 * K
    a = (1.0 - np.cos(theta)) / theta ** 2
    b = (theta - np.sin(theta)) / theta ** 3
    return np.eye(3) + a * K + b * (K @ K)

# --------------------------------------------------------------------------- #
# SE(3)
# --------------------------------------------------------------------------- #
def se3_exp(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """6 维 twist [rho; phi] -> (R, t)。"""
    xi = np.asarray(xi, dtype=np.float64).reshape(6)
    rho, phi = xi[:3], xi[3:]
    R = so3_exp(phi)
    J = so3_left_jacobian(phi)
    return R, J @ rho

def se3_log(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(R, t) -> 6 维 twist。"""
    phi = so3_log(R)
    J = so3_left_jacobian(phi)
    rho = np.linalg.solve(J, np.asarray(t, dtype=np.float64).reshape(3))
    return np.concatenate([rho, phi])

def se3_compose(R1, t1, R2, t2) -> tuple[np.ndarray, np.ndarray]:
    return R1 @ R2, R1 @ t2 + t1

def se3_inverse(R, t) -> tuple[np.ndarray, np.ndarray]:
    Rt = R.T
    return Rt, -Rt @ t

# --------------------------------------------------------------------------- #
# 欧拉角 / 姿态
# --------------------------------------------------------------------------- #
def rot_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """ZYX 顺序（先 roll→pitch→yaw），与 IMU 的 pitch/roll 反解口径一致。"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def rpy_from_rot(R: np.ndarray) -> tuple[float, float, float]:
    """旋转矩阵 -> (roll, pitch, yaw)，ZYX 口径。"""
    R = np.asarray(R, dtype=np.float64)
    sp = -R[2, 0]
    sp = float(np.clip(sp, -1.0, 1.0))
    pitch = np.arcsin(sp)
    if abs(sp) < 1 - 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # 万向锁
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    return float(roll), float(pitch), float(yaw)

def attitude_from_accel(accel: np.ndarray) -> np.ndarray:
    """由加速度反解横滚/俯仰（数据集里的 pitch/roll 就是这么来的）。

    静止时加速度计读数 ≈ -g（指向天），故：
        pitch = asin(-ax / |a|),  roll = atan2(ay, az)
    yaw 无法观测，置 0；SLAM 中由扫描匹配估计。
    """
    a = np.asarray(accel, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n < 1e-3:
        return np.eye(3)
    ax, ay, az = a / n
    pitch = np.arcsin(float(np.clip(-ax, -1.0, 1.0)))
    roll = np.arctan2(ay, az)
    return rot_from_rpy(roll, pitch, 0.0)

def slerp(Ra: np.ndarray, Rb: np.ndarray, alpha: float) -> np.ndarray:
    """球面线性插值（用 log/exp，短弧）。"""
    R = Ra.T @ Rb
    w = so3_log(R)
    return orthonormalize(Ra @ so3_exp(alpha * w))

def rotation_angle(R: np.ndarray) -> float:
    """旋转角（弧度）。"""
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_t))

def transform_points(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(R, t) 作用于点集：p' = R p + t。"""
    return pts @ R.T + np.asarray(t, dtype=np.float64).reshape(1, 3)

def apply_inverse(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """p' = R^T (p - t)。"""
    return (pts - np.asarray(t, dtype=np.float64).reshape(1, 3)) @ R