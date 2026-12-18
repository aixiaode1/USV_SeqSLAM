"""论文 B：IMU 反向预积分 + 地图点三状态重投影的解析雅可比校验。

输入：
  - 无外部数据（合成场景：墙面点 + 常体旋量 1.2 m/s + 15°/s，由它合成 IMU 采样）
输出：
  - 控制台各项 OK/FAIL 与 PASS；退出码 0/1
可调参数：
  - `τ*` 35 ms；预积分步长 0.5 ms；合成 IMU 采样率 500 Hz
  - 解析 vs 差分相对误差门限 1e-4

五件事：
1. **预积分 = 连续旋量**：常体旋量下 `residual_preint` 与 `residual_map` 数值一致；
2. **解析 = 差分**：`∂r/∂τ` 与中心差分一致；
3. **位姿/外参雅可比**做差分校验（地图点三状态模型）；
4. **能解出来**：从 τ=0 出发收敛到 35 ms；
5. **有信号 + 刚性不变性**：20 ms 时差 → >1 px；点跟随位姿时平移位姿不影响残差。

运行：python r04_time_offset/tests/test_timeoffset_preint.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r04_time_offset.calib.preint import synthetic_imu_from_twist  # noqa: E402
from r04_time_offset.calib.timeoffset import (CameraK, TimeOffsetCfg,  # noqa: E402
                                       estimate_time_offset, extrinsic_jacobian_preint,
                                       pose_jacobian_preint, residual_map,
                                       residual_preint, residual_preint_lidar)
from common.utils.se3 import so3_exp  # noqa: E402

def make_scene(n=200, tau_true=0.035, seed=0):
    """相机朝 +z 看前方墙面，载体 1.2 m/s 前进 + 15°/s 偏航；IMU 由同一常体旋量合成。"""
    rng = np.random.default_rng(seed)
    K = CameraK()
    p_W = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n),
                           rng.uniform(6, 20, n)])
    R_L = np.eye(3)
    t_L = np.zeros(3)
    nu = np.array([1.2, 0.0, 0.0])
    omega = np.array([0.0, 0.0, np.radians(15.0)])
    imu = synthetic_imu_from_twist(nu, omega, R_L, rate=500.0, t_min=-0.12, t_max=0.05)
    R_bL, t_bL = so3_exp(np.array([0.0, 0.0, np.radians(180.0)])), np.array([0.0, 0.0, 0.1])
    R_cb, t_cb = np.eye(3), np.array([0.2, 0.0, 0.0])

    # 用真值 τ 逆推得到 uv（保证 τ=τ_true 时残差为 0）
    r0, _, pc = residual_preint(p_W, R_L, t_L, nu, np.zeros((n, 2)), R_cb, t_cb,
                                K, tau_true, imu, with_pc=True)
    ok = pc[:, 2] > 0.5
    return dict(p_W=p_W[ok], uv=r0[ok], R_L=R_L, t_L=t_L, nu=nu, omega=omega,
                imu=imu, R_bL=R_bL, t_bL=t_bL, R_cb=R_cb, t_cb=t_cb, K=K,
                tau_true=tau_true)

def rel_err(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-8)))

def _args(s):
    return (s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"], s["R_cb"], s["t_cb"], s["K"])

def test_equivalence():
    """常体旋量下，预积分模型应还原连续旋量模型（离散误差要小）。"""
    s = make_scene(tau_true=0.035)
    r_p = residual_preint(*_args(s), s["tau_true"], s["imu"])[0]
    r_m = residual_map(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
                       s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
    d = float(np.max(np.abs(r_p - r_m)))
    print(f"  [等价性] τ*=35 ms：预积分 vs 旋量 残差最大差 {d:.2e} px")
    return bool(d < 1e-2)

def test_preint_jacobians():
    s = make_scene()
    args = _args(s)
    r, dr = residual_preint(*args, s["tau_true"], s["imu"])[0:2]
    err0 = float(np.max(np.abs(r)))
    eps = 1e-5
    num_tau = (residual_preint(*args, s["tau_true"] + eps, s["imu"])[0]
               - residual_preint(*args, s["tau_true"] - eps, s["imu"])[0]) / (2 * eps)
    e_tau = rel_err(dr, num_tau)

    # 位姿平移：t_L + eps e_x
    Jp = pose_jacobian_preint(*args, s["tau_true"], s["imu"])
    tp = s["t_L"] + np.array([eps, 0, 0])
    tm = s["t_L"] - np.array([eps, 0, 0])
    num_pt = (residual_preint(s["p_W"], s["R_L"], tp, s["nu"], s["uv"], s["R_cb"],
                              s["t_cb"], s["K"], s["tau_true"], s["imu"])[0]
              - residual_preint(s["p_W"], s["R_L"], tm, s["nu"], s["uv"], s["R_cb"],
                                s["t_cb"], s["K"], s["tau_true"], s["imu"])[0]) / (2 * eps)
    e_pt = rel_err(Jp[:, :, 0], num_pt)

    # 位姿旋转（右扰动轴 z）
    eang = 1e-6
    d = np.array([0.0, 0.0, eang])
    Rp, Rm = s["R_L"] @ so3_exp(d), s["R_L"] @ so3_exp(-d)
    num_pr = (residual_preint(s["p_W"], Rp, s["t_L"], s["nu"], s["uv"], s["R_cb"],
                              s["t_cb"], s["K"], s["tau_true"], s["imu"])[0]
              - residual_preint(s["p_W"], Rm, s["t_L"], s["nu"], s["uv"], s["R_cb"],
                                s["t_cb"], s["K"], s["tau_true"], s["imu"])[0]) / (2 * eang)
    e_pr = rel_err(Jp[:, :, 5], num_pr)

    # 外参平移 / 旋转
    Je = extrinsic_jacobian_preint(*args, s["tau_true"], s["imu"])
    num_et = (residual_preint(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"], s["R_cb"],
                              s["t_cb"] + np.array([eps, 0, 0]), s["K"], s["tau_true"],
                              s["imu"])[0]
              - residual_preint(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"], s["R_cb"],
                                s["t_cb"] - np.array([eps, 0, 0]), s["K"], s["tau_true"],
                                s["imu"])[0]) / (2 * eps)
    e_et = rel_err(Je[:, :, 0], num_et)
    num_er = (residual_preint(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"],
                              s["R_cb"] @ so3_exp(d), s["t_cb"], s["K"], s["tau_true"],
                              s["imu"])[0]
              - residual_preint(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"],
                                s["R_cb"] @ so3_exp(-d), s["t_cb"], s["K"], s["tau_true"],
                                s["imu"])[0]) / (2 * eang)
    e_er = rel_err(Je[:, :, 5], num_er)

    print(f"  [τ 雅可比] 真值处残差 {err0:.2e} px；解析 vs 差分 相对误差 {e_tau:.1e}")
    print(f"  [位姿雅可比] 平移 {e_pt:.1e}，旋转 {e_pr:.1e}")
    print(f"  [外参雅可比] 平移 {e_et:.1e}，旋转 {e_er:.1e}")
    ok = (err0 < 1e-6 and e_tau < 1e-4 and e_pt < 1e-4 and e_pr < 1e-4
          and e_et < 1e-4 and e_er < 1e-4)
    return bool(ok)

def test_estimate():
    s = make_scene(tau_true=0.035)
    res = estimate_time_offset(s["p_W"], s["uv"], s["R_L"], s["t_L"], s["nu"], s["omega"],
                               s["R_cb"], s["t_cb"], s["K"],
                               TimeOffsetCfg(tau_init=0.0, tau_prior_sigma=0.1),
                               imu=s["imu"])
    err_ms = (res["tau"] - s["tau_true"]) * 1e3
    print(f"  [求解] 真值 35.0 ms → 估计 {res['tau']*1e3:.3f} ms（误差 {err_ms:+.3f} ms），"
          f"RMSE {res['rmse_px']:.5f} px，{res['iters']} 次迭代，model={res['model']}")
    return bool(abs(err_ms) < 0.5 and res["rmse_px"] < 0.05)

def test_signal():
    s = make_scene(tau_true=0.0)
    a = residual_preint(*_args(s), 0.0, s["imu"])[0]
    b = residual_preint(*_args(s), 0.020, s["imu"])[0]
    shift = float(np.median(np.linalg.norm(b - a, axis=1)))
    print(f"  [信号] τ 错 20 ms → 重投影偏移中位数 {shift:.2f} px")
    return bool(shift > 1.0)

def test_rigid_invariance():
    s = make_scene()
    p_l = np.array([[0.0, 0.0, 8.0]])
    a = residual_preint_lidar(s["R_L"], s["t_L"], s["nu"], p_l, s["uv"][:1], s["R_bL"],
                              s["t_bL"], s["R_cb"], s["t_cb"], s["K"], s["tau_true"],
                              s["imu"])[0]
    b = residual_preint_lidar(s["R_L"], s["t_L"] + np.array([3.0, 1.0, 2.0]), s["nu"], p_l,
                              s["uv"][:1], s["R_bL"], s["t_bL"], s["R_cb"], s["t_cb"],
                              s["K"], s["tau_true"], s["imu"])[0]
    d = float(np.max(np.abs(a - b)))
    print(f"  [刚性不变性] 点跟随位姿时平移 3.7 m → 残差变化 {d:.2e} px（应为 0）")
    return bool(d < 1e-9)

def main():
    print("=== 预积分时间偏差校验（论文 B）===")
    res = {"预积分等价": test_equivalence(), "雅可比": test_preint_jacobians(),
           "求解": test_estimate(), "信号": test_signal(), "刚性不变性": test_rigid_invariance()}
    for k, v in res.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
    ok = all(res.values())
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
