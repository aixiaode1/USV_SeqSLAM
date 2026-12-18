"""无标定在线标定的可行性量化：运动激励 → 时间偏差可观测性（CRLB）。

输入：
  - 点云/IMU（同 run_purify）；语义权重 `--weights`
输出：
  - `outputs/calib_feasibility.json`（激励统计、σ_τ 扫描、外参条件数）
  - `outputs/calib_feasibility.png`（(v, ω) → σ_τ 等值线）
可调参数：
  - `--dataset 6666`、`--frames 60`（量激励用的帧数）、`--weights`、`--out`
  - 扫描网格 `vs`/`ws` 写在 `main()` 内；`sigma_px` 1.0（CRLB 假设的像素噪声）
  - 外参分析：`extrinsic_observability()` 的点数 1500、旋转折算杠杆臂 10 m

回答两个问题：

1. **要多少运动才能把 τ 标到毫秒级？** 用解析雅可比算 Fisher 信息
   ``H = Σ (∂r/∂τ)² / σ_px²``，则 ``σ_τ = 1/√H``（Cramér-Rao 下界）。
2. **我们这批数据够不够？** 从真数据里量出每帧的速度与角速度，代入同一公式。

另外给一条"外参可观测性"的粗指标：静态构筑物法向的方向熵 —— 场景越像单一大平面，
相机-激光外参沿平面方向的自由度越不可观（另用信息矩阵特征值给出最弱方向）。

    python r04_time_offset/scripts/calib_feasibility.py --dataset 6666 --frames 60
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "6666"
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
IN_WEIGHTS = "outputs/semantics_weights_6666.npz"
OUT_JSON = "outputs/calib_feasibility.json"
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
CALIB_FRAMES = 60
# ==============================================================================

from r04_time_offset.calib.timeoffset import CameraK, residual_map       # noqa: E402
from common.config import PipelineCfg                            # noqa: E402
from common.io.session import build_processor
from common.io.dataset import LidarReader             # noqa: E402
from r01_purification.semantics.fusion import SemanticNet                  # noqa: E402


def wall_scene(n: int = 3000, seed: int = 0) -> np.ndarray:
    """相机正前方 6~25 m 的墙面点（无标定场景里最典型的"岸壁"）。"""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(-6, 6, n), rng.uniform(-2.5, 2.5, n),
                            rng.uniform(6, 25, n)])


def info_tau(p_W: np.ndarray, v: float, w_deg: float, sigma_px: float = 1.0,
             K: CameraK | None = None) -> float:
    """Fisher 信息 H（对 τ，单位 1/s²），返回 H。"""
    K = K or CameraK()
    n = len(p_W)
    nu = np.array([v, 0.0, 0.0])
    omega = np.array([0.0, 0.0, np.radians(w_deg)])
    _, dr, _ = residual_map(p_W, np.eye(3), np.zeros(3), nu, omega, np.zeros((n, 2)),
                            np.eye(3), np.array([0.2, 0.0, 0.0]), K, 0.0)
    return float(np.sum(dr ** 2) / sigma_px ** 2)


def sigma_tau_ms(H: float) -> float:
    return 1e3 / np.sqrt(max(H, 1e-30))


def real_excitation(cfg: PipelineCfg, frames: int, weights: str):
    """逐帧量速度与角速度（来自语义阶段的帧间刚体配准），并统计法向多样性。"""
    net = SemanticNet.load(weights) if (weights and os.path.exists(weights)) else None
    proc = build_processor(cfg, net=net)

    vs, ws, ents = [], [], []
    for n, frame in enumerate(LidarReader(cfg.lidar_path(), dt=cfg.frame_dt,
                                          max_frames=frames).frames()):
        sem = proc.process(frame)
        st = proc.tracker.last_stats
        vs.append(float(np.hypot(st.get("ego_x", 0.0), st.get("ego_y", 0.0))) / cfg.frame_dt)
        ws.append(abs(float(st.get("ego_yaw_deg", 0.0))) / cfg.frame_dt)

        # 外参可观测性代理：静态构筑物（p_static ≥ 0.5）法向的方向熵
        try:
            from r02_features.features.semantic_weight import point_weights
            pw = point_weights(sem)
            m = pw.p_static >= 0.5
            if m.sum() > 50:
                nz = sem.geom.prior[:, 4:7][m]           # 法向三分量（见 priors/build.py）
                nz = nz / np.maximum(np.linalg.norm(nz, axis=1, keepdims=True), 1e-9)
                bins = np.floor((nz + 1.0) / 0.25).astype(int)   # 8×8×8 方向直方图
                key = bins[:, 0] * 64 + bins[:, 1] * 8 + bins[:, 2]
                _, cnt = np.unique(key, return_counts=True)
                p = cnt / cnt.sum()
                ents.append(float(-(p * np.log(p)).sum() / np.log(512)))  # 归一化熵 0~1
        except Exception:
            pass
        if (n + 1) % 20 == 0 or n == 0:
            print(f"  frame {n+1:3d}  v={vs[-1]:.3f} m/s  ω={ws[-1]:.2f} °/s")

    return dict(v_mean=float(np.mean(vs)), v_median=float(np.median(vs)),
                v_p90=float(np.percentile(vs, 90)), v_max=float(np.max(vs)),
                w_mean=float(np.mean(ws)), w_median=float(np.median(ws)),
                w_p90=float(np.percentile(ws, 90)), w_max=float(np.max(ws)),
                normal_entropy=float(np.mean(ents)) if ents else 0.0,
                frames=len(vs))




def extrinsic_observability(n: int = 1500, seed: int = 0) -> dict:
    """相机-激光外参 6 DOF 的信息矩阵特征分析：哪种场景会退化。

    统一量纲：旋转列的雅可比乘 10 m 杠杆臂，使 6 个方向的 H 都以"米"为单位，
    这样特征值/条件数/σ 才有可比性。方向向量顺序 = [t_x, t_y, t_z, r_x, r_y, r_z]。
    """
    from r04_time_offset.calib.timeoffset import extrinsic_jacobian
    rng = np.random.default_rng(seed)
    K = CameraK()
    R_cb, t_cb = np.eye(3), np.array([0.2, 0.0, 0.0])

    def hessian(p_W):
        n_ = len(p_W)
        J = extrinsic_jacobian(p_W, np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3),
                               np.zeros((n_, 2)), R_cb, t_cb, K, 0.0)
        J = J.copy()
        J[:, :, 3:] *= 10.0                      # 旋转 → 10 m 处的等价平移
        return np.einsum("nij,nik->jk", J, J)

    # ① 单一远处岸壁：正对相机、深度几乎相同（经典 dolly-zoom 退化）
    wall = np.column_stack([rng.uniform(-8, 8, n), rng.uniform(-3, 3, n),
                            rng.normal(22.0, 0.4, n)])
    # ② 岸壁 + 水面 + 侧壁：典型河道
    ground = np.column_stack([rng.uniform(-8, 8, n // 2), rng.uniform(-8, 8, n // 2),
                              np.full(n // 2, 1.5)])
    side = np.column_stack([np.full(n // 3, -6.0), rng.uniform(-8, 8, n // 3),
                            rng.uniform(6, 30, n // 3)])
    p_W = np.vstack([wall, ground, side])

    out = {}
    for name, pts in (("单一远处岸壁（等深）", wall), ("岸壁+水面+侧壁", p_W)):
        Hb = hessian(pts)
        ev, vec = np.linalg.eigh(Hb)
        ev = np.maximum(ev, 1e-12)
        out[name] = dict(
            cond=float(ev[-1] / ev[0]),
            weakest=np.round(vec[:, 0], 2).tolist(),
            weakest_eig=float(ev[0]),
            sigma_weak_mm=float(1e3 / np.sqrt(ev[0])),
            sigma_all_mm=[float(1e3 / np.sqrt(x)) for x in ev],
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=CALIB_FRAMES)
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.vision.mode = "off"
    print(f"[1/2] 量真数据激励（{args.dataset}，{args.frames} 帧）")
    ex = real_excitation(cfg, args.frames, args.weights)
    print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in ex.items()))

    print("[2/2] 扫 (v, ω) → σ_τ（Cramér-Rao 下界，1 px 噪声，3000 点）")
    p_W = wall_scene(3000)
    vs = [0.05, 0.2, 0.5, 1.0, 2.0, 3.0]
    ws = [0.5, 2.0, 5.0, 10.0, 20.0, 40.0]
    table = {}
    for v in vs:
        for w in ws:
            H = info_tau(p_W, v, w)
            table[f"v={v},w={w}"] = float(sigma_tau_ms(H))

    # 按真数据的激励水平预测
    H_real = info_tau(p_W, ex["v_median"], ex["w_median"])
    H_real_p90 = info_tau(p_W, ex["v_p90"], ex["w_p90"])
    pred = dict(sigma_tau_ms_median=float(sigma_tau_ms(H_real)),
                sigma_tau_ms_p90=float(sigma_tau_ms(H_real_p90)))

    # 参考：机动航段（1 m/s + 20°/s）与"标定专用 S 弯"（1.5 m/s + 30°/s）
    ref = {"cruise(1.0,20)": float(sigma_tau_ms(info_tau(p_W, 1.0, 20.0))),
           "calib_run(1.5,30)": float(sigma_tau_ms(info_tau(p_W, 1.5, 30.0))),
           "N=300_3000pts": float(sigma_tau_ms(info_tau(p_W[:300], 1.0, 20.0)))}

    print("[3/3] 相机-激光外参可观测性（信息矩阵特征值）")
    obs = extrinsic_observability()
    for k, vv in obs.items():
        print(f"  {k}: 条件数 {vv['cond']:.2e}，最弱方向 {vv['weakest']}，"
              f"σ_最弱 {vv['sigma_weak_mm']:.1f} mm")
    out = dict(dataset=args.dataset, excitation=ex, sweep=table, extrinsic=obs,
               predicted_from_real=pred, reference=ref,
               n_points=3000, sigma_px=1.0)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n  真数据激励：v≈{ex['v_median']:.3f} m/s，ω≈{ex['w_median']:.2f} °/s")
    print(f"  → 预测 σ_τ ≈ {pred['sigma_tau_ms_median']:.2f} ms（中位工况）"
          f"，{pred['sigma_tau_ms_p90']:.2f} ms（P90 工况）")
    print(f"  参考：匀速 1 m/s+20°/s → {ref['cruise(1.0,20)']:.2f} ms；"
          f"S 弯 1.5 m/s+30°/s → {ref['calib_run(1.5,30)']:.2f} ms")
    print(f"  点云稀疏（300 点）时 → {ref['N=300_3000pts']:.2f} ms")
    print(f"  法向方向熵（0=单一大平面，1=各向同性）≈ {ex['normal_entropy']:.3f}")
    print(f"输出 {args.out}")

    # 画图：σ_τ 等值线 + 真数据位置
    try:
        import matplotlib
        matplotlib.use("Agg")
        from common.utils.plotstyle import apply_cjk_font
        apply_cjk_font()
        import matplotlib.pyplot as plt

        Z = np.array([[np.log10(sigma_tau_ms(info_tau(p_W, v, w))) for w in ws] for v in vs])
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=130)
        cs = ax.contourf(ws, vs, Z, levels=16, cmap="viridis_r")
        cb = fig.colorbar(cs)
        cb.set_label("log10 σ_τ (ms)，1 px 噪声、3000 点")
        ax.plot([ex["w_median"]], [ex["v_median"]], "r*", ms=14,
                label=f"本数据中位工况 ({ex['v_median']:.2f} m/s, {ex['w_median']:.1f}°/s)")
        ax.plot([20], [1.0], "wo", ms=7, label="匀速巡航 1 m/s, 20°/s")
        ax.plot([30], [1.5], "w^", ms=7, label="标定 S 弯 1.5 m/s, 30°/s")
        ax.set_xlabel("角速度 ω (°/s)")
        ax.set_ylabel("线速度 v (m/s)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{args.dataset}：τ 可观测性（σ_τ 越小越好）")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        png = os.path.splitext(args.out)[0] + ".png"
        fig.savefig(png)
        plt.close(fig)
        print(f"图 {png}")
    except Exception as e:      # 画图失败不影响数据
        print("画图跳过:", e)


if __name__ == "__main__":
    main()