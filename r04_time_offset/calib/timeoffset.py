"""激光-相机采样时间偏差的三状态视觉重投影残差与**解析**雅可比（论文内容 4）。

输入：
  - 地图点 `p_W`、激光时刻位姿 `T_wb(t_L)`、体速度 `nu`、像素观测 `uv`
  - 相机内参 `CameraK`、外参 `T_cb`、激光→体 `T_bL`
  - **IMU 采样** `ImuSamples`（`t` 以激光时刻为 0、`gyro`、`accel`；论文 B 的预积分
    路径）；不给 IMU 时退回旧"等速旋量 `nu, omega`"基线（保留作消融/回归）
输出：
  - `r`、`∂r/∂τ`、`∂r/∂T_wb`、`∂r/∂T_cb`；`estimate_time_offset(imu=...)` 解 τ 与残差统计
可调参数：
  - `tau_init` 0.0 s、`tau_prior_sigma` 0.05 s、`max_iter` 40
  - `robust_delta` 3.0 px（Huber）、`fd_step` 1e-4（仅 numeric 模式）
  - `jac` `analytic`（默认）/`numeric`（消融对照）

三状态：载体位姿 ``T_wb``、相机外参 ``T_cb``（体→相机）、时间偏差 ``τ``。

模型（论文 B 内容 4）：

1. 激光特征点被配准为**地图点** ``p_W``（独立观测目标，不随当前位姿变化）；相机在
   ``t_c = t_L − τ`` 曝光（τ>0 表示相机比激光采样**早**）；
2. 用 IMU 反向预积分（`calib/preint.py`）从 ``t_L`` 推到 ``t_c``：
   ``T_wb(t_c) = T_wb(t_L) · ΔT(τ)``，``ΔT(τ) = T_wb(t_L)⁻¹ T_wb(t_c)`` 由 IMU 测量
   （角速度 + 比力，含重力）积分得到，不再做等速旋量假设；
3. 残差 ``r(τ) = π( T_cb · T_wb(t_c)⁻¹ · p_W ) − uv``。

**解析雅可比**（论文创新点 3）。预积分状态对积分时长 τ 的导数不需要差分：记曝光时刻
体坐标 ``q_c = R(t_c)ᵀ(p_W − t_c)``、体速度 ``v_b(t_c)``、角速度 ``ω(t_c)``，则

    ∂T_wb(t_c)/∂τ = T_wb(t_c) · ξ_b(t_c)^
    ∂q_c/∂τ      = ω(t_c) × q_c + v_b(t_c)
    ∂p_c/∂τ      = R_cb · (ω(t_c) × q_c + v_b(t_c))

即"瞬时 IMU 测量 × 预积分状态"，全程闭式，不需要差分，也不需要 B 样条轨迹。

位姿/外参雅可比按**地图点**三状态模型给出（论文 B："将采样时间偏差、载体位姿与相机
外参作为联合优化状态"）：
``∂q_c/∂t_L = −R(t_c)ᵀ``、``∂q_c/∂δφ_L = R(t_c)ᵀ R_L [q_L]×``（右扰动），
外参 ``∂p_c/∂t_cb = I``、``∂p_c/∂δφ_cb = −R_cb [q_c]×``。
若把点写成"随激光位姿一起动"（``p_W = T_wb(t_L)·T_bL·p_l``），绝对位姿会被消掉
（``∂r/∂T_wb ≡ 0``），那是旧几何解释，不是论文 B 的三状态残差；`residual_lidar`
保留它只做自洽性检查。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.utils.se3 import se3_exp, skew
from .preint import ImuSamples, backward_state

@dataclass
class CameraK:
    fx: float = 1200.0
    fy: float = 1200.0
    cx: float = 960.0
    cy: float = 540.0

@dataclass
class TimeOffsetCfg:
    tau_init: float = 0.0           # 时间偏差初值（秒）
    tau_prior_sigma: float = 0.05   # 初值先验标准差（秒），对应"初值先验因子"
    max_iter: int = 40
    robust_delta: float = 3.0       # Huber 阈值（像素）
    min_points: int = 6

def project(p_c: np.ndarray, K: CameraK) -> tuple[np.ndarray, np.ndarray]:
    """针孔投影：返回 (uv, J_π)，``J_π`` 形状 (N,2,3)。"""
    p_c = np.asarray(p_c, dtype=np.float64).reshape(-1, 3)
    X, Y, Z = p_c[:, 0], p_c[:, 1], p_c[:, 2]
    Zs = np.where(np.abs(Z) < 1e-6, 1e-6, Z)
    uv = np.column_stack([K.fx * X / Zs + K.cx, K.fy * Y / Zs + K.cy])
    n = len(p_c)
    J = np.zeros((n, 2, 3))
    J[:, 0, 0] = K.fx / Zs
    J[:, 0, 2] = -K.fx * X / Zs ** 2
    J[:, 1, 1] = K.fy / Zs
    J[:, 1, 2] = -K.fy * Y / Zs ** 2
    return uv, J

def _inverse_pose_at(R_L, t_L, nu, omega, tau):
    """``A⁻¹ = Exp(ξτ)·T_wb(t_L)⁻¹`` 的 (R_a, t_a)，附带 ``R_e = R(ξτ)``。"""
    Re, te = se3_exp(np.concatenate([nu, omega]) * tau)
    R_Li = R_L.T
    t_Li = -R_L.T @ t_L
    return Re @ R_Li, Re @ t_Li + te, Re

def residual_map(p_W: np.ndarray, R_L: np.ndarray, t_L: np.ndarray, nu: np.ndarray,
                 omega: np.ndarray, uv: np.ndarray, R_cb: np.ndarray, t_cb: np.ndarray,
                 K: CameraK, tau: float, with_pc: bool = False):
    """地图点版本的三状态重投影残差。返回 ``(r, ∂r/∂τ)``。"""
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    R_a, t_a, Re = _inverse_pose_at(R_L, t_L, nu, omega, tau)
    p_c = (p_W @ R_a.T + t_a) @ R_cb.T + t_cb
    uv_hat, J_pi = project(p_c, K)
    r = uv_hat - uv

    p_b = (p_W - t_L) @ R_L                       # 地图点在 t_L 时刻的体坐标
    inner = np.cross(omega.reshape(1, 3), p_b) + nu.reshape(1, 3)
    dpc_dtau = (inner @ Re.T) @ R_cb.T            # R_cb·R_e·(ω×p_b+ν)
    dr_dtau = np.einsum("nij,nj->ni", J_pi, dpc_dtau)
    return (r, dr_dtau, p_c) if with_pc else (r, dr_dtau, None)

def residual(R_L, t_L, nu, omega, p_l, uv, R_bL, t_bL, R_cb, t_cb, K, tau,
             with_pc: bool = False):
    """激光点版本：``p_W = T_wb(t_L)·T_bL·p_l``（点跟随位姿，仅用于自洽校验）。"""
    p_l = np.asarray(p_l, dtype=np.float64).reshape(-1, 3)
    p_b = p_l @ R_bL.T + t_bL
    p_W = p_b @ R_L.T + t_L
    return residual_map(p_W, R_L, t_L, nu, omega, uv, R_cb, t_cb, K, tau, with_pc)

def residual_preint(p_W, R_L, t_L, v_body_L, uv, R_cb, t_cb, K, tau, imu: ImuSamples,
                    with_pc: bool = False):
    """**论文 B 模型**：IMU 反向预积分 + 地图点的三状态重投影残差。

    ``imu.t`` 以激光采样时刻为 0；``v_body_L`` 是 ``t_L`` 处体坐标速度（状态量，此处作参数）。
    返回 ``(r, ∂r/∂τ)``；``with_pc=True`` 时第三个元素是曝光时刻相机坐标 ``p_c``。
    """
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    st = backward_state(imu, R_L, t_L, v_body_L, tau)
    q = (p_W - st.p) @ st.R                                  # 曝光时刻体坐标 q_c
    p_c = q @ R_cb.T + t_cb
    uv_hat, J_pi = project(p_c, K)
    r = uv_hat - uv

    inner = np.cross(st.omega.reshape(1, 3), q) + st.v_body.reshape(1, 3)
    dpc_dtau = inner @ R_cb.T                                # R_cb (ω × q_c + v_b)
    dr_dtau = np.einsum("nij,nj->ni", J_pi, dpc_dtau)
    return (r, dr_dtau, p_c) if with_pc else (r, dr_dtau, None)

def residual_preint_lidar(R_L, t_L, v_body_L, p_l, uv, R_bL, t_bL, R_cb, t_cb, K, tau,
                          imu: ImuSamples, with_pc: bool = False):
    """激光点跟随位姿版本（仅自洽检验：绝对位姿对残差无影响）。"""
    p_l = np.asarray(p_l, dtype=np.float64).reshape(-1, 3)
    p_b = p_l @ R_bL.T + t_bL
    p_W = p_b @ R_L.T + t_L
    return residual_preint(p_W, R_L, t_L, v_body_L, uv, R_cb, t_cb, K, tau, imu, with_pc)

def pose_jacobian_preint(p_W, R_L, t_L, v_body_L, uv, R_cb, t_cb, K, tau,
                         imu: ImuSamples):
    """∂r/∂(t_L, δφ_L)：地图点三状态残差对 ``T_wb(t_L)`` 的雅可比（右扰动旋转）。"""
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    st = backward_state(imu, R_L, t_L, v_body_L, tau)
    q = (p_W - st.p) @ st.R
    p_c = q @ R_cb.T + t_cb
    _, J_pi = project(p_c, K)
    R_a = st.R.T                                             # 世界 → 曝光时刻体
    q_L = (p_W - t_L) @ R_L                                  # 激光时刻体坐标
    n = len(p_W)
    J = np.zeros((n, 2, 6))
    J[:, :, :3] = -np.einsum("nij,jk->nik", J_pi, R_cb @ R_a)
    M = np.einsum("nij,jk->nik", J_pi, R_cb @ R_a @ R_L)
    S = np.stack([skew(x) for x in q_L])
    J[:, :, 3:] = np.einsum("nij,njk->nik", M, S)
    return J

def extrinsic_jacobian_preint(p_W, R_L, t_L, v_body_L, uv, R_cb, t_cb, K, tau,
                              imu: ImuSamples):
    """∂r/∂(t_cb, δφ_cb)：外参右扰动雅可比（相机坐标在体坐标处）。"""
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    st = backward_state(imu, R_L, t_L, v_body_L, tau)
    q = (p_W - st.p) @ st.R
    p_c = q @ R_cb.T + t_cb
    _, J_pi = project(p_c, K)
    n = len(p_W)
    J = np.zeros((n, 2, 6))
    J[:, :, :3] = J_pi
    S = np.stack([skew(x) for x in q])
    J[:, :, 3:] = -np.einsum("nij,jk,nkl->nil", J_pi, R_cb, S)
    return J

def numeric_dr_dtau(fn, args, kw: dict, tau: float, eps: float = 1e-6):
    """中心差分 ∂r/∂τ（只用于校验解析式）。"""
    r1 = fn(*args, **{**kw, "tau": tau + eps})[0]
    r2 = fn(*args, **{**kw, "tau": tau - eps})[0]
    return (r1 - r2) / (2 * eps)

def pose_jacobian(p_W, R_L, t_L, nu, omega, uv, R_cb, t_cb, K, tau):
    """∂r/∂δξ：对 ``T_wb(t_L)`` 的右扰动（平移 3 + 旋转 3），地图点版本。"""
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    R_a, t_a, Re = _inverse_pose_at(R_L, t_L, nu, omega, tau)
    p_c = (p_W @ R_a.T + t_a) @ R_cb.T + t_cb
    _, J_pi = project(p_c, K)
    n = len(p_W)
    M = J_pi @ (R_cb @ R_a)                            # ∂p_c/∂p_W
    u = p_W @ R_L.T                                    # R_wbᵀ · p_W
    J = np.zeros((n, 2, 6))
    J[:, :, :3] = -M                                   # 平移：t_a 随 t_L 反向变化
    J[:, :, 3:] = np.einsum("nij,jk,nkl->nil", J_pi, R_cb @ Re,
                            np.stack([skew(x) for x in u]))  # 旋转
    return J

def extrinsic_jacobian(p_W, R_L, t_L, nu, omega, uv, R_cb, t_cb, K, tau):
    """∂r/∂δξ_cb：对相机外参 ``T_cb`` 的右扰动（平移 3 + 旋转 3）。"""
    p_W = np.asarray(p_W, dtype=np.float64).reshape(-1, 3)
    R_a, t_a, _ = _inverse_pose_at(R_L, t_L, nu, omega, tau)
    p_wc = p_W @ R_a.T + t_a                           # 世界 → 曝光时刻的体
    p_c = p_wc @ R_cb.T + t_cb
    _, J_pi = project(p_c, K)
    n = len(p_W)
    J = np.zeros((n, 2, 6))
    J[:, :, :3] = J_pi                                 # 平移扰动
    J[:, :, 3:] = -J_pi @ np.stack([skew(p) for p in p_wc])
    return J

def estimate_time_offset(p_W, uv, R_L, t_L, nu, omega, R_cb, t_cb,
                         K: CameraK, cfg: TimeOffsetCfg | None = None,
                         jac: str = "analytic", fd_step: float = 1e-4,
                         imu: ImuSamples | None = None) -> dict:
    """一维高斯-牛顿（LM 阻尼 + Huber 权）解时间偏差 τ。

    ``jac="analytic"`` 用本模块的闭式 ``∂r/∂τ``；``jac="numeric"`` 换成中心差分 —— 两者
    共用同一套优化器，正好对应论文消融实验 3 的"数值差分 vs 解析求导"。
    ``imu`` 给出时走**论文 B 的预积分模型**（`residual_preint`），此时 ``omega`` 不使用；
    ``imu=None`` 保留等速旋量基线（`residual_map`）。
    返回里带 ``n_residual``（残差函数调用次数），用来对比计算量。
    """
    cfg = cfg or TimeOffsetCfg()
    tau = float(cfg.tau_init)
    lam = 1e-3
    hist = []
    n_res = 0
    prior_w = 1.0 / cfg.tau_prior_sigma ** 2

    def _r(t):
        nonlocal n_res
        n_res += 1
        if imu is None:
            return residual_map(p_W, R_L, t_L, nu, omega, uv, R_cb, t_cb, K, t)
        return residual_preint(p_W, R_L, t_L, nu, uv, R_cb, t_cb, K, t, imu)

    def _cost_r(t):
        if jac == "analytic":
            r, dr, _ = _r(t)
            return r, dr
        rp = _r(t + fd_step)[0]
        rm = _r(t - fd_step)[0]
        r = _r(t)[0]
        return r, (rp - rm) / (2 * fd_step)

    for it in range(cfg.max_iter):
        r, dr = _cost_r(tau)
        norm = np.linalg.norm(r, axis=1)
        w = np.where(norm <= cfg.robust_delta, 1.0,
                     cfg.robust_delta / np.maximum(norm, 1e-9))
        H = float(np.sum(w[:, None] * dr ** 2)) + prior_w
        g = float(np.sum(w[:, None] * dr * r)) + (tau - cfg.tau_init) * prior_w
        cost = float(np.sum(r ** 2))
        hist.append(dict(iter=it, tau=tau, cost=cost))
        if abs(g) < 1e-10:
            break
        step = -g / (H * (1.0 + lam))
        if abs(step) < 1e-9:
            break
        r_new = _r(tau + step)[0]
        if float(np.sum(r_new ** 2)) <= cost:
            tau = tau + step
            lam = max(lam * 0.5, 1e-7)
        else:
            lam = min(lam * 4.0, 1e3)
    r = _r(tau)[0]
    return dict(tau=float(tau), rmse_px=float(np.sqrt(np.mean(r ** 2))),
                rms_px=float(np.sqrt(np.mean(np.sum(r ** 2, axis=1)))),
                iters=len(hist), n_residual=n_res, jac=jac,
                model=("preint" if imu is not None else "twist"), history=hist)