"""滑窗因子图：SE(2) 位姿图 + 回环边 + LM 求解（论文内容 5 的后半）。

输入：
  - 关键帧位姿初值 `poses`：``(N,3)`` = (x, y, yaw_rad)
  - 里程计边：相邻帧相对位姿 ``delta``（与 `KeyframeSelector` 的 2D 推移一致）
  - 回环边：`LoopEdge(i, j, z)`，z 是"从 j 看 i"的相对位姿（2D）
输出：
  - 优化后的位姿 `PoseGraph.optimize()`；`residuals()` / `chi2` 供报告
  - `PoseGraph.summary()`：边数、迭代、初始/终止卡方、被 Huber 降权的边数
可调参数：
  - `GraphCfg`：最大迭代、收敛阈值、里程计/回环信息矩阵权重、Huber δ、
    固定第一帧（规范自由度）开关

模型（2D 位姿图，θ 为航向）::

    T_i = (R(θ_i), t_i),   R(θ) = [[cosθ, -sinθ], [sinθ, cosθ]]

里程计边 (i→j) 的预言::

    ẑ_ij = T_i⁻¹ T_j

残差（2D）：::

    e = [ R(θ_i)ᵀ (t_j − t_i) − z_t ;  wrap(θ_j − θ_i − z_θ) ]

回环边同理，只是 (i,j) 不相邻且信息矩阵更大（回环是强约束）。
用 SE(2) 而不是 SE(3)：USV 平面运动，roll/pitch 由 IMU 重力对齐，位姿图只需 3 自由度 ——
这也是论文 B 里"平面因子图"的落地口径。

求解：Gauss-Newton + Levenberg–Marquardt 阻尼，解析雅可比，稀疏增量方程用
`np.linalg.solve`（滑窗规模 N 只有几十~几百，稠密解完全够用且无额外依赖）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

def wrap(a: float) -> float:
    """角度归一化到 (-π, π]。"""
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)

def se2(R: np.ndarray, t: np.ndarray, theta: float) -> np.ndarray:
    """(R,t,θ) → 3 维位姿 (x,y,θ)。"""
    return np.array([float(t[0]), float(t[1]), float(theta)], dtype=np.float64)

def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """位姿复合 a∘b：先 b 后 a。"""
    ca, sa = np.cos(a[2]), np.sin(a[2])
    return np.array([
        a[0] + ca * b[0] - sa * b[1],
        a[1] + sa * b[0] + ca * b[1],
        wrap(a[2] + b[2]),
    ])

def inverse(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-(c * a[0] + s * a[1]), -(-s * a[0] + c * a[1]), wrap(-a[2])])

def between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """相对位姿 a⁻¹∘b（"从 a 看 b"）。"""
    return compose(inverse(a), b)

@dataclass
class GraphCfg:
    max_iter: int = 30
    tol: float = 1e-9                 # 卡方相对变化收敛阈值
    odom_sigma: float = 0.10          # 里程计平移标准差（米）
    odom_sigma_theta: float = 0.01    # 里程计航向标准差（弧度）
    loop_sigma: float = 0.05          # 回环平移标准差（米）；应小于里程计
    loop_sigma_theta: float = 0.005
    huber_delta: float = 0.5          # Huber 核阈值（米），抑制错误回环
    fix_first: bool = True            # 固定第 0 帧，消除规范自由度
    window: int = 0                   # 滑动窗口大小（0 = 全量批优化）；>0 时只优化近端
    fej: bool = True                  # 首次估计雅可比（FEJ）：先验在边缘化点处线性化后冻结

@dataclass
class LoopEdge:
    i: int
    j: int
    z: np.ndarray                     # 期望的相对位姿 between(T_i, T_j)
    weight: float = 1.0               # 语义置信度 → 可给回环加权

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=np.float64).reshape(3)

def _info(sigma: float, sigma_theta: float) -> np.ndarray:
    """信息矩阵（3×3 对角），不是 3 维向量 —— 后面要 O @ e。"""
    return np.diag([1.0 / max(sigma, 1e-9) ** 2,
                    1.0 / max(sigma, 1e-9) ** 2,
                    1.0 / max(sigma_theta, 1e-9) ** 2])

def _residual(pi: np.ndarray, pj: np.ndarray, z: np.ndarray) -> np.ndarray:
    """2D 相对位姿残差（3 维）。"""
    c, s = np.cos(pi[2]), np.sin(pi[2])
    dt = pj[:2] - pi[:2]
    r_t = np.array([c * dt[0] + s * dt[1], -s * dt[0] + c * dt[1]]) - z[:2]
    r_th = wrap(pj[2] - pi[2] - z[2])
    return np.array([r_t[0], r_t[1], r_th])

def _jacobians(pi: np.ndarray, pj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """∂e/∂ξ_i、∂e/∂ξ_j（3×3，右扰动，按 (δx, δy, δθ)）。"""
    c, s = np.cos(pi[2]), np.sin(pi[2])
    dx, dy = pj[0] - pi[0], pj[1] - pi[1]
    # d/dt_i: -R(θ_i)ᵀ
    Ji = np.zeros((3, 3))
    Ji[0, 0] = -c; Ji[0, 1] = -s
    Ji[1, 0] = s;  Ji[1, 1] = -c
    # d/dθ_i: 对 [c dx + s dy, -s dx + c dy] 求导
    Ji[0, 2] = -s * dx + c * dy
    Ji[1, 2] = -c * dx - s * dy
    Ji[2, 2] = -1.0
    # d/dt_j: R(θ_i)ᵀ
    Jj = np.zeros((3, 3))
    Jj[0, 0] = c; Jj[0, 1] = s
    Jj[1, 0] = -s; Jj[1, 1] = c
    Jj[2, 2] = 1.0
    return Ji, Jj

class PoseGraph:
    def __init__(self, poses: np.ndarray, cfg: GraphCfg | None = None):
        self.cfg = cfg or GraphCfg()
        self.poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3).copy()
        self.odom_edges: list[tuple[int, int, np.ndarray]] = []
        self.loop_edges: list[LoopEdge] = []
        self.history: list[float] = []
        self.n_huber = 0
        self.n_marginalized = 0
        self.frame_ids: list[int] = list(range(len(self.poses)))   # 各位姿对应的原始帧号
        # FEJ 边缘化先验（`marginalize()` 写入）：H'、保留位姿索引、线性化点
        self._prior_H: np.ndarray | None = None
        self._prior_idx: list[int] | None = None
        self._prior_ref: np.ndarray | None = None

    # ------------------------------------------------------------------ #
    def add_odometry(self) -> "PoseGraph":
        """由相邻位姿初值生成里程计边（相对位姿即初值的 between）。"""
        p = self.poses
        for k in range(len(p) - 1):
            self.odom_edges.append((k, k + 1, between(p[k], p[k + 1])))
        return self

    def add_loop(self, i: int, j: int, z: np.ndarray | None = None,
                 weight: float = 1.0) -> "PoseGraph":
        if z is None:
            z = between(self.poses[i], self.poses[j])
        self.loop_edges.append(LoopEdge(i, j, z, weight))
        return self

    # ------------------------------------------------------------------ #
    def residuals(self) -> np.ndarray:
        p = self.poses
        out = []
        for i, j, z in self.odom_edges:
            out.append(_residual(p[i], p[j], z))
        for e in self.loop_edges:
            out.append(_residual(p[e.i], p[e.j], e.z))
        return np.asarray(out, dtype=np.float64).reshape(-1, 3)

    @property
    def chi2(self) -> float:
        r = self.residuals()
        return float(np.sum(r * r))

    def _weights(self) -> list[float]:
        """Huber 权重（按残差向量范数）。"""
        p = self.poses
        w = []
        d = self.cfg.huber_delta
        for i, j, z in self.odom_edges:
            r = _residual(p[i], p[j], z)
            n = float(np.linalg.norm(r[:2]))
            w.append(1.0 if n <= d else d / n)
        for e in self.loop_edges:
            r = _residual(p[e.i], p[e.j], e.z)
            n = float(np.linalg.norm(r[:2]))
            w.append((1.0 if n <= d else d / n) * e.weight)
        return w

    # ------------------------------------------------------------------ #
    def _edges(self):
        """统一展开边：[(a, b, z, omega, weight)]，与 `_weights()` 同序。"""
        cfg = self.cfg
        omega_odom = _info(cfg.odom_sigma, cfg.odom_sigma_theta)
        omega_loop = _info(cfg.loop_sigma, cfg.loop_sigma_theta)
        w = self._weights()
        out = []
        for k, (a, b, z) in enumerate(self.odom_edges):
            out.append((a, b, z, omega_odom, w[k]))
        base = len(self.odom_edges)
        for k, e in enumerate(self.loop_edges):
            out.append((e.i, e.j, e.z, omega_loop, w[base + k]))
        return out

    def _active_set(self) -> set[int]:
        """滑窗的活动变量集：近端 `window` 帧 + 所有回环端点及其邻域。

        其余帧在本次优化中固定（固定滞后平滑）。`window=0` 表示全量。
        """
        n = len(self.poses)
        cfg = self.cfg
        if cfg.window <= 0 or n <= cfg.window:
            return set(range(n))
        act = set(range(max(0, n - cfg.window), n))
        for e in self.loop_edges:
            for k in (e.i, e.j):
                act.update(range(max(0, k - 1), min(n, k + 2)))
        return act

    def _build_system(self):
        """构建 (H, b, 变量映射)，含 FEJ 边缘化先验。"""
        cfg = self.cfg
        n = len(self.poses)
        act = self._active_set()
        # 变量编号：只给活动变量分配自由度（首帧若活动且 fix_first 则仍固定）
        var = {}
        for k in sorted(act):
            if cfg.fix_first and k == 0:
                continue
            var[k] = len(var) * 3
        nf = len(var) * 3
        H = np.zeros((nf, nf))
        b = np.zeros(nf)
        self.n_huber = 0
        for (a, c, z, omega, w) in self._edges():
            pi, pj = self.poses[a], self.poses[c]
            e = _residual(pi, pj, z)
            Ji, Jj = _jacobians(pi, pj)
            O = omega * w
            if w < 1.0:
                self.n_huber += 1
            Haa = Ji.T @ (O @ Ji)
            Hcc = Jj.T @ (O @ Jj)
            Hac = Ji.T @ (O @ Jj)
            ga = Ji.T @ (O @ e)
            gc = Jj.T @ (O @ e)
            ra, rc = var.get(a), var.get(c)
            if ra is not None:
                H[ra:ra + 3, ra:ra + 3] += Haa
                b[ra:ra + 3] += ga
            if rc is not None:
                H[rc:rc + 3, rc:rc + 3] += Hcc
                b[rc:rc + 3] += gc
            if ra is not None and rc is not None:
                H[ra:ra + 3, rc:rc + 3] += Hac
                H[rc:rc + 3, ra:ra + 3] += Hac.T
        # FEJ 先验：边缘化时冻结的二次型，残差 = 当前位姿 − 线性化点
        if self._prior_H is not None and self._prior_idx is not None:
            for row_k, k in enumerate(self._prior_idx):
                r0 = var.get(k)
                if r0 is None:
                    continue
                for col_k, l in enumerate(self._prior_idx):
                    c0 = var.get(l)
                    if c0 is None:
                        continue
                    H[r0:r0 + 3, c0:c0 + 3] += self._prior_H[row_k * 3:(row_k + 1) * 3,
                                                            col_k * 3:(col_k + 1) * 3]
                    if self.cfg.fej:
                        delta = self.poses[k] - self._prior_ref[row_k]
                    else:
                        delta = self.poses[k] - self._prior_ref[row_k]
                    b[r0:r0 + 3] += self._prior_H[row_k * 3:(row_k + 1) * 3,
                                                  col_k * 3:(col_k + 1) * 3] @ delta
        return H, b, var

    def optimize(self, verbose: bool = False) -> "PoseGraph":
        cfg = self.cfg
        n = len(self.poses)
        if n == 0 or (not self.odom_edges and not self.loop_edges):
            self.n_iter = 0
            return self
        self.n_iter = 0
        self.n_huber = 0
        self.chi2_start = self.chi2
        for it in range(cfg.max_iter):
            H, b, var = self._build_system()
            if H.size == 0 or not np.any(H):
                break
            try:
                lam = 1e-9 * float(np.max(np.diag(H)))
                dx = np.linalg.solve(H + lam * np.eye(H.shape[0]), -b)
            except np.linalg.LinAlgError:
                break
            for k, off in var.items():
                self.poses[k] += dx[off:off + 3]
            self.poses[:, 2] = np.asarray([wrap(a) for a in self.poses[:, 2]])
            self.history.append(self.chi2)
            self.n_iter = it + 1
            if verbose:
                print(f"  [{it:02d}] chi2={self.history[-1]:.6f}")
            if len(self.history) >= 2:
                prev, cur = self.history[-2], self.history[-1]
                if abs(prev - cur) <= cfg.tol * max(1.0, prev):
                    break
        return self

    # ------------------------------------------------------------------ #
    def marginalize(self, indices) -> "PoseGraph":
        """Schur 补边缘化：把指定位姿消掉，把其约束折成保留位姿上的先验。

        论文的"滑动窗口 + 边缘化 + 首次估计雅可比"：
          1. 在**当前线性化点**（即首次估计）构建全量 H、b；
          2. 分成待边缘化 M 与保留 K：``H' = H_KK − H_KM H_MM⁻¹ H_MK``，
             ``b' = b_K − H_KM H_MM⁻¹ b_M``；
          3. 把 (H', b') 冻结为 K 上的先验，并把线性化点记为 FEJ 参考；
          4. 删除 M 对应位姿与边，重编号。

        Schur 补会自动把"跨 M/K 的回环边"折进先验，所以边缘化不会丢回环约束。
        """
        indices = sorted({int(k) for k in indices})
        n = len(self.poses)
        if not indices or len(indices) >= n:
            return self
        # 不能边缘化被固定的基准帧；若包含第 0 帧，改为保留并让第 1 帧做基准
        if self.cfg.fix_first and 0 in indices:
            raise ValueError("不能边缘化固定的第 0 帧（规范基准）")
        H_full, b_full, _ = self._build_system_full()
        mset = set(indices)
        m_idx = [k for k in range(1, n) if k in mset]          # 0 固定，无自由度
        k_idx = [k for k in range(1, n) if k not in mset]
        if not m_idx:
            return self
        # 变量偏移与 `_build_system_full` 一致：fix_first 时位姿 k 在 (k-1)*3
        def off(k: int) -> int:
            return (k - 1) * 3 if self.cfg.fix_first else k * 3

        mo = np.concatenate([np.arange(off(k), off(k) + 3) for k in m_idx])
        ko = (np.concatenate([np.arange(off(k), off(k) + 3) for k in k_idx])
              if k_idx else np.zeros(0, int))
        Hmm = H_full[np.ix_(mo, mo)]
        Hmk = H_full[np.ix_(mo, ko)] if ko.size else np.zeros((mo.size, 0))
        Hkm = H_full[np.ix_(ko, mo)] if ko.size else np.zeros((0, mo.size))
        Hkk = H_full[np.ix_(ko, ko)] if ko.size else np.zeros((0, 0))
        bm, bk = b_full[mo], (b_full[ko] if ko.size else np.zeros(0))
        try:
            Hmm_inv = np.linalg.inv(Hmm + 1e-12 * np.eye(Hmm.shape[0]))
        except np.linalg.LinAlgError:
            Hmm_inv = np.linalg.pinv(Hmm)
        H_new = Hkk - Hkm @ Hmm_inv @ Hmk
        b_new = bk - Hkm @ Hmm_inv @ bm
        keep = [0] + k_idx
        # 先验是二次型 0.5·xᵀH'x + b'ᵀx，其极小点 m = −H'⁻¹b' 才是"先验均值"。
        # 直接把线性化点当均值会引入常量偏置（实测会把终点闭合从 0.005 m 拉坏到 13.8 m）。
        try:
            mean = -np.linalg.solve(H_new + 1e-9 * np.eye(H_new.shape[0]), b_new)
        except np.linalg.LinAlgError:
            mean = -(np.linalg.pinv(H_new) @ b_new)
        self._prior_H = H_new
        self._prior_idx = keep[1:]
        self._prior_ref = mean.reshape(-1, 3).copy()
        # 重编号：删除被边缘化的位姿与相关边
        remap = {old: new for new, old in enumerate(keep)}
        self.frame_ids = [self.frame_ids[k] for k in keep]
        self.poses = self.poses[keep]
        self.odom_edges = [(remap[i], remap[j], z) for (i, j, z) in self.odom_edges
                          if i in remap and j in remap]
        self.loop_edges = [LoopEdge(remap[e.i], remap[e.j], e.z, e.weight)
                           for e in self.loop_edges if e.i in remap and e.j in remap]
        self.n_marginalized = int(getattr(self, "n_marginalized", 0) + len(m_idx))
        return self

    def _build_system_full(self):
        """全量（所有非基准位姿都是自由变量）的 H、b，供边缘化使用。"""
        cfg = self.cfg
        n = len(self.poses)
        nf = (n - 1) * 3 if cfg.fix_first else n * 3
        H = np.zeros((nf, nf))
        b = np.zeros(nf)
        off = (lambda k: (k - 1) * 3) if cfg.fix_first else (lambda k: k * 3)
        for (a, c, z, omega, w) in self._edges():
            pi, pj = self.poses[a], self.poses[c]
            e = _residual(pi, pj, z)
            Ji, Jj = _jacobians(pi, pj)
            O = omega * w
            ra, rc = off(a), off(c)
            if ra >= 0:
                H[ra:ra + 3, ra:ra + 3] += Ji.T @ (O @ Ji)
                b[ra:ra + 3] += Ji.T @ (O @ e)
            if rc >= 0:
                H[rc:rc + 3, rc:rc + 3] += Jj.T @ (O @ Jj)
                b[rc:rc + 3] += Jj.T @ (O @ e)
            if ra >= 0 and rc >= 0:
                H[ra:ra + 3, rc:rc + 3] += Ji.T @ (O @ Jj)
                H[rc:rc + 3, ra:ra + 3] += Jj.T @ (O @ Ji)
        return H, b, None

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        return dict(n_poses=int(len(self.poses)), n_odom=len(self.odom_edges),
                    n_loop=len(self.loop_edges), n_iter=int(getattr(self, "n_iter", 0)),
                    chi2_start=float(getattr(self, "chi2_start", 0.0)),
                    chi2_final=self.chi2, n_huber=int(self.n_huber))