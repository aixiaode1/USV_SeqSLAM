"""采样时间偏差的解析雅可比校验（论文内容 4）。

输入：
  - 无外部数据（合成场景，相机朝 +z，1.2 m/s + 15°/s）
输出：
  - 控制台各项 OK/FAIL 与 PASS；退出码 0/1
可调参数：
  - `τ*` 35 ms；差分步长 1e-6；解析 vs 差分相对误差门限 1e-5
  - `CameraK` 默认 1200/1200/960/540

四件事：
1. **解析 = 差分**：``∂r/∂τ`` 与中心差分逐元素一致（相对误差 < 1e-6）；
2. **位姿/外参雅可比**也做差分校验（地图点版本）；
3. **能解出来**：用真值 τ* 生成观测，从 τ=0 出发一维高斯-牛顿收敛到 τ*（误差 ≪ 1 ms）；
4. **有信号**：τ 错 20 ms 时重投影偏差应达到几个像素，否则补偿没有意义。

运行：python r04_time_offset/tests/test_timeoffset.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r04_time_offset.calib.timeoffset import (CameraK, TimeOffsetCfg, estimate_time_offset,  # noqa: E402
                                       extrinsic_jacobian, numeric_dr_dtau, pose_jacobian,
                                       residual, residual_map)
from common.utils.se3 import so3_exp  # noqa: E402

def make_scene(n=200, tau_true=0.035, seed=0):
    """相机朝 +z 看前方墙面，载体 1.2 m/s 前进 + 15°/s 偏航。"""
    rng = np.random.default_rng(seed)
    K = CameraK()
    p_c_world = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n),
                                 rng.uniform(6, 20, n)])
    R_L = np.eye(3)
    t_L = np.zeros(3)
    nu = np.array([1.2, 0.0, 0.0])
    omega = np.array([0.0, 0.0, np.radians(15.0)])
    R_bL, t_bL = so3_exp(np.array([0.0, 0.0, np.radians(180.0)])), np.array([0.0, 0.0, 0.1])
    R_cb, t_cb = np.eye(3), np.array([0.2, 0.0, 0.0])

    # 地图点 p_W：用真值 τ 逆推（保证正深度、且 τ=τ_true 时残差为 0）
    p_W = p_c_world
    r0, _, pc = residual_map(p_W, R_L, t_L, nu, omega, np.zeros((n, 2)), R_cb, t_cb,
                             K, tau_true, with_pc=True)
    ok = pc[:, 2] > 0.5
    p_W, uv = p_W[ok], r0[ok]
    return dict(p_W=p_W, uv=uv, R_L=R_L, t_L=t_L, nu=nu, omega=omega,
                R_bL=R_bL, t_bL=t_bL, R_cb=R_cb, t_cb=t_cb, K=K, tau_true=tau_true)

def rel_err(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-8)))

def test_jacobians():
    s = make_scene()
    common = (s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
              s["R_cb"], s["t_cb"], s["K"])
    r, dr, _ = residual_map(*common, s["tau_true"])
    err0 = float(np.max(np.abs(r)))
    num = numeric_dr_dtau(residual_map, common, {}, s["tau_true"])
    e_tau = rel_err(dr, num)

    eps = 1e-6
    # 位姿平移
    Jp = pose_jacobian(*common, s["tau_true"])
    rp = residual_map(s["p_W"], s["R_L"], s["t_L"] + np.array([eps, 0, 0]), s["nu"], s["omega"],
                      s["uv"], s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
    rm = residual_map(s["p_W"], s["R_L"], s["t_L"] - np.array([eps, 0, 0]), s["nu"], s["omega"],
                      s["uv"], s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
    e_pt = rel_err(Jp[:, :, 0], (rp - rm) / (2 * eps))
    # 位姿旋转（右扰动）
    def rot_jac_num(axis=2):
        d = np.zeros(3); d[axis] = eps
        Rp = s["R_L"] @ so3_exp(d)
        Rm = s["R_L"] @ so3_exp(-d)
        a = residual_map(s["p_W"], Rp, s["t_L"], s["nu"], s["omega"], s["uv"],
                         s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
        b = residual_map(s["p_W"], Rm, s["t_L"], s["nu"], s["omega"], s["uv"],
                         s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
        return (a - b) / (2 * eps)
    e_pr = rel_err(Jp[:, :, 5], rot_jac_num(2))
    # 外参平移/旋转
    Je = extrinsic_jacobian(*common, s["tau_true"])
    a = residual_map(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
                     s["R_cb"], s["t_cb"] + np.array([eps, 0, 0]), s["K"], s["tau_true"])[0]
    b = residual_map(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
                     s["R_cb"], s["t_cb"] - np.array([eps, 0, 0]), s["K"], s["tau_true"])[0]
    e_et = rel_err(Je[:, :, 0], (a - b) / (2 * eps))

    print(f"  [τ 雅可比] 真值处残差 {err0:.2e} px；解析 vs 差分 相对误差 {e_tau:.1e}")
    print(f"  [位姿雅可比] 平移 {e_pt:.1e}，旋转 {e_pr:.1e}")
    print(f"  [外参雅可比] 平移 {e_et:.1e}")
    return bool(err0 < 1e-6 and e_tau < 1e-5 and e_pt < 1e-4 and e_pr < 1e-4 and e_et < 1e-4)

def test_estimate():
    s = make_scene(tau_true=0.035)
    res = estimate_time_offset(s["p_W"], s["uv"], s["R_L"], s["t_L"], s["nu"], s["omega"],
                               s["R_cb"], s["t_cb"], s["K"],
                               TimeOffsetCfg(tau_init=0.0, tau_prior_sigma=0.1))
    err_ms = (res["tau"] - s["tau_true"]) * 1e3
    print(f"  [求解] 真值 35.0 ms → 估计 {res['tau']*1e3:.3f} ms（误差 {err_ms:+.3f} ms），"
          f"RMSE {res['rmse_px']:.4f} px，{res['iters']} 次迭代")
    return bool(abs(err_ms) < 0.5 and res["rmse_px"] < 0.05)

def test_signal():
    """τ 错 20 ms 时的重投影偏移（1.2 m/s + 15°/s）。"""
    s = make_scene(tau_true=0.0)
    r0 = residual_map(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
                      s["R_cb"], s["t_cb"], s["K"], 0.0)[0]
    r1 = residual_map(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["omega"], s["uv"],
                      s["R_cb"], s["t_cb"], s["K"], 0.020)[0]
    shift = float(np.median(np.linalg.norm(r1 - r0, axis=1)))
    print(f"  [信号] τ 错 20 ms → 重投影偏移中位数 {shift:.2f} px")
    return bool(shift > 1.0)

def test_rigid_invariance():
    """点贴在载体上时，绝对位姿对残差没有影响（等速旋量模型的固有性质，写进文档）。"""
    s = make_scene()
    a = residual(s["R_L"], s["t_L"], s["nu"], s["omega"],
                 np.array([[0.0, 0.0, 8.0]]), s["uv"][:1], s["R_bL"], s["t_bL"],
                 s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
    b = residual(s["R_L"], s["t_L"] + np.array([3.0, 1.0, 2.0]), s["nu"], s["omega"],
                 np.array([[0.0, 0.0, 8.0]]), s["uv"][:1], s["R_bL"], s["t_bL"],
                 s["R_cb"], s["t_cb"], s["K"], s["tau_true"])[0]
    d = float(np.max(np.abs(a - b)))
    print(f"  [刚性不变性] 平移位姿 3.7 m 后残差变化 {d:.2e} px（应为 0）")
    return bool(d < 1e-9)

def main():
    print("=== 采样时间偏差解析雅可比校验 ===")
    res = {"雅可比": test_jacobians(), "求解": test_estimate(),
           "信号": test_signal(), "刚性不变性": test_rigid_invariance()}
    for k, v in res.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
    ok = all(res.values())
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())