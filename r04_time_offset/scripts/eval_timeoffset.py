"""时间偏差补偿的三种方式对比（论文消融实验 3）。

输入：
  - 无外部数据（合成场景：墙面点 + 等速体旋量运动 + 由同一运动合成的 IMU 采样）；
    预积分路径（论文 B）用 `ImuSamples` 做反向预积分
输出：
  - 控制台表格 + `outputs/timeoffset_ablation.json`
可调参数：
  - `--n 200`（每场景点数，建议 3000 看算力差距）、`--seeds 3`、`--out`
  - τ 真值档位 5/10/20/35/50 ms 写在 `main()` 内（`taus`）
  - 合成 IMU 采样率 500 Hz；预积分步长 0.5 ms（`preint.py`）

- **固定外参投影**：完全忽略 τ，直接投影 → 看重投影偏差有多大（这是"不补偿"的代价）；
- **数值差分**：用中心差分求 ∂r/∂τ 再做同样的高斯-牛顿 → 精度相当，但每次迭代要
  多算 2 次残差，并且差分步长本身是个可调参数；
- **本方法（解析雅可比）**：一次闭式计算，无差分步长。

输出 ``outputs/timeoffset_ablation.json`` 与控制台表格。

    python r04_time_offset/scripts/eval_timeoffset.py
    python r04_time_offset/scripts/eval_timeoffset.py --n 400 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
OUT_JSON = "outputs/timeoffset_ablation.json"
# ============================ 可调参数（只改这一段） ============================
TO_N = 200        # 每档试验取多少帧
TO_SEEDS = 3      # 每档重复几次（不同随机种子）
# ==============================================================================

from r04_time_offset.calib.preint import synthetic_imu_from_twist  # noqa: E402
from r04_time_offset.calib.timeoffset import (CameraK, TimeOffsetCfg, estimate_time_offset,  # noqa: E402
                                       residual_preint)

def scene(n=200, tau_true=0.035, seed=0, speed=1.2, yaw_rate=15.0):
    rng = np.random.default_rng(seed)
    K = CameraK()
    p_W = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-2, 2, n),
                           rng.uniform(6, 25, n)])
    R_L, t_L = np.eye(3), np.zeros(3)
    nu = np.array([speed, 0.0, 0.0])
    omega = np.array([0.0, 0.0, np.radians(yaw_rate)])
    imu = synthetic_imu_from_twist(nu, omega, R_L, rate=500.0, t_min=-0.12, t_max=0.05)
    R_cb, t_cb = np.eye(3), np.array([0.2, 0.0, 0.0])
    r0, _, pc = residual_preint(p_W, R_L, t_L, nu, np.zeros((n, 2)), R_cb, t_cb,
                                K, tau_true, imu, with_pc=True)
    ok = pc[:, 2] > 0.5
    return dict(p_W=p_W[ok], uv=r0[ok], R_L=R_L, t_L=t_L, nu=nu, omega=omega,
                imu=imu, R_cb=R_cb, t_cb=t_cb, K=K, tau_true=tau_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=TO_N)
    ap.add_argument("--seeds", type=int, default=TO_SEEDS)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    taus = [0.005, 0.010, 0.020, 0.035, 0.050]
    rows = []
    for tau_true in taus:
        err_ignore, err_num, err_ana = [], [], []
        t_num = t_ana = 0.0
        ev_num = ev_ana = 0
        for seed in range(args.seeds):
            s = scene(args.n, tau_true, seed)
            # ① 固定外参投影（τ=0）：看像素偏移
            r0 = residual_preint(s["p_W"], s["R_L"], s["t_L"], s["nu"], s["uv"],
                                 s["R_cb"], s["t_cb"], s["K"], 0.0, s["imu"])[0]
            err_ignore.append(float(np.median(np.linalg.norm(r0, axis=1))))
            # ② 数值差分（同一优化器，只把雅可比换成中心差分）
            t0 = time.perf_counter()
            rn = estimate_time_offset(s["p_W"], s["uv"], s["R_L"], s["t_L"], s["nu"],
                                      s["omega"], s["R_cb"], s["t_cb"], s["K"],
                                      TimeOffsetCfg(tau_init=0.0, tau_prior_sigma=0.2),
                                      jac="numeric", imu=s["imu"])
            t_num += time.perf_counter() - t0
            ev_num += rn["n_residual"]
            err_num.append(abs(rn["tau"] - tau_true) * 1e3)
            # ③ 解析
            t0 = time.perf_counter()
            res = estimate_time_offset(s["p_W"], s["uv"], s["R_L"], s["t_L"], s["nu"],
                                       s["omega"], s["R_cb"], s["t_cb"], s["K"],
                                       TimeOffsetCfg(tau_init=0.0, tau_prior_sigma=0.2),
                                       imu=s["imu"])
            t_ana += time.perf_counter() - t0
            ev_ana += res["n_residual"]
            err_ana.append(abs(res["tau"] - tau_true) * 1e3)
        rows.append(dict(
            tau_true_ms=tau_true * 1e3,
            ignore_px=float(np.mean(err_ignore)),
            numeric_err_ms=float(np.mean(err_num)), numeric_ms=1000 * t_num / args.seeds,
            analytic_err_ms=float(np.mean(err_ana)), analytic_ms=1000 * t_ana / args.seeds,
            numeric_evals=ev_num // args.seeds, analytic_evals=ev_ana // args.seeds,
        ))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"\n{'τ真值':>7} {'不补偿':>9} {'数值误差':>10} {'解析误差':>10} "
          f"{'耗时ms 数值/解析':>20} {'残差次数 数值/解析':>20}")
    for r in rows:
        print(f"{r['tau_true_ms']:7.1f} {r['ignore_px']:8.2f}px "
              f"{r['numeric_err_ms']:9.4f}ms {r['analytic_err_ms']:9.4f}ms "
              f"{r['numeric_ms']:9.2f} /{r['analytic_ms']:8.2f} "
              f"{r['numeric_evals']:10d} /{r['analytic_evals']:7d}")
    print(f"\n（1.2 m/s + 15°/s，每档 {args.seeds} 个随机场景，{args.n} 个点）")
    print(f"输出 {args.out}")

if __name__ == "__main__":
    main()