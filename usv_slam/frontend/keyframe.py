"""晃动否决关键帧筛选（论文内容 3）。

输入：
  - `FrameSemantics`（静态特征占比/覆盖率所需）+ 2D 位姿增量 + IMU 陀螺 RMS
输出：
  - `FrameScore`（四项判据、票数、是否关键帧、原因）；`KeyframeSelector.summary()`
可调参数：
  - `min_disp` 0.6 m、`min_rot_deg` 6.0°、`min_static_ratio` 0.55、`min_cover` 0.30
  - `sway_rms_max` 6.0 °/s（一票否决）、`votes_required` 2、`require_motion` True
  - `static_min_w` 0.50、`cover_radius` 30 m、`cover_cell` 2 m
  - `min_interval` 3 帧、`max_interval` 40 帧
  - `adapt_window` 5、`adapt_gain` 1.15、`adapt_decay` 0.98、`adapt_max` 20 °/s

四项判据（论文原文）：

1. **位移或旋转**：相对上一个关键帧的平移 / 转角足够大（否则重复观测，进了后端也只是冗余）；
2. **有效静态特征占比**：本帧选出的角点/面点里，语义权重达标的占多数（说明这帧"看得见结构"）；
3. **静态构筑物掩码覆盖率**：以自船为中心的 BEV 网格里，有构筑物落格的占比（说明"结构铺得开"）；
4. **船体晃动角速度均方根**：IMU 陀螺在帧窗口内的 RMS —— **一票否决**。

决策：前 3 条至少满足 `votes_required` 条，且第 4 条未超阈值 → 选为关键帧。

另外两条工程约束（论文里"避免持续否决导致关键帧缺失"的落地）：

- `min_interval`：两个关键帧之间至少隔几帧，避免刷屏；
- `max_interval`：连续这么多帧都没选出关键帧（例如一直晃），**强制**选一帧，防止后端断粮；
- **自适应阈值**：连续 `adapt_window` 帧因晃动被否决 → 阈值按 `adapt_gain` 上调（封顶
  `adapt_max`）；一旦有帧通过 → 阈值按 `adapt_decay` 往回落。这对应论文的
  "连续高扰动下自适应调整晃动阈值"。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

@dataclass
class KeyframeCfg:
    min_disp: float = 0.6            # 相对上一关键帧的位移阈值 (m)
    min_rot_deg: float = 6.0         # 相对上一关键帧的转角阈值 (°)
    min_static_ratio: float = 0.55   # 有效静态特征占比阈值
    min_cover: float = 0.30          # 静态构筑物 BEV 覆盖率阈值
    sway_rms_max: float = 6.0        # 晃动角速度 RMS 上限 (°/s)，一票否决
    votes_required: int = 2          # 前 3 条判据至少满足几条
    require_motion: bool = True      # 位移/旋转必须是其中一条（否则静止时会刷关键帧）
    min_interval: int = 3            # 关键帧最小间隔（帧）
    max_interval: int = 40           # 超过则强制选帧
    static_min_w: float = 0.50       # 特征算"有效静态"的最小语义权重（0.2 会让该判据恒为 1）
    cover_radius: float = 30.0       # BEV 覆盖统计半径 (m)
    cover_cell: float = 2.0          # BEV 网格边长 (m)
    adapt_window: int = 5            # 连续多少帧超阈值触发自适应
    adapt_gain: float = 1.15         # 每次上调比例
    adapt_decay: float = 0.98        # 通过后回落比例
    adapt_max: float = 20.0          # 自适应上限 (°/s)

@dataclass
class FrameScore:
    idx: int = 0
    disp: float = 0.0
    rot_deg: float = 0.0
    static_ratio: float = 0.0
    cover: float = 0.0
    sway_rms: float = 0.0
    votes: int = 0
    veto: bool = False
    is_keyframe: bool = False
    thresh: float = 0.0
    reason: str = ""
    pose: tuple = (0.0, 0.0, 0.0)      # (x, y, yaw_deg)

    def as_row(self) -> dict:
        return dict(idx=self.idx, x=round(self.pose[0], 3), y=round(self.pose[1], 3),
                    yaw_deg=round(self.pose[2], 2), disp=round(self.disp, 3),
                    rot_deg=round(self.rot_deg, 2), static_ratio=round(self.static_ratio, 3),
                    cover=round(self.cover, 3), sway_rms=round(self.sway_rms, 2),
                    votes=self.votes, veto=int(self.veto), kf=int(self.is_keyframe),
                    thresh=round(self.thresh, 2), reason=self.reason)

def sway_rms(gyro: np.ndarray) -> float:
    """陀螺角速度模的 RMS，单位 °/s。``gyro`` 形状 (n,3)，单位 rad/s。"""
    g = np.asarray(gyro, dtype=np.float64).reshape(-1, 3)
    if len(g) == 0:
        return 0.0
    w = np.linalg.norm(g, axis=1)                 # rad/s
    return float(np.sqrt(np.mean(w ** 2)) * 180.0 / np.pi)

def structure_cover(xyz: np.ndarray, p_static: np.ndarray, cfg: KeyframeCfg,
                    origin: tuple[float, float] = (0.0, 0.0)) -> float:
    """静态构筑物在 BEV 网格上的覆盖率。

    分子 = 含"构筑物点"(p_static ≥ 0.5) 的格子数；分母 = 含任意点的格子数。
    只用 `cover_radius` 以内的点，避免远处稀疏点稀释。
    """
    if len(xyz) == 0:
        return 0.0
    d = xyz[:, :2] - np.asarray(origin, dtype=np.float64).reshape(1, 2)
    m = np.linalg.norm(d, axis=1) <= cfg.cover_radius
    if m.sum() < 8:
        return 0.0
    cell = np.floor(d[m] / max(cfg.cover_cell, 1e-3)).astype(np.int64)
    key = (cell[:, 0] + 10000) * 100000 + (cell[:, 1] + 10000)
    occ = np.unique(key)
    struc = np.unique(key[p_static[m] >= 0.5])
    return float(len(struc) / max(len(occ), 1))

def static_feature_ratio(fs, min_w: float = 0.20) -> float:
    """有效静态特征占比：本帧选出的特征里语义权重 ≥ ``min_w`` 的比例。"""
    idx = np.concatenate([fs.corner_idx, fs.planar_idx]) if len(fs.corner_idx) + len(fs.planar_idx) else None
    if idx is None or len(idx) == 0:
        return 0.0
    return float(np.mean(fs.weights[idx] >= min_w))

class Pose2D:
    """二维位姿累加器（航迹推算）。``update(R, t)`` 里的 (R,t) 是"上一帧 → 本帧"的增量。"""

    def __init__(self):
        self.R = np.eye(2)
        self.t = np.zeros(2)

    def update(self, R: np.ndarray, t: np.ndarray) -> None:
        self.t = self.R @ np.asarray(t, dtype=np.float64).reshape(2) + self.t
        self.R = self.R @ np.asarray(R, dtype=np.float64).reshape(2, 2)

    @property
    def yaw_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.R[1, 0], self.R[0, 0])))

class KeyframeSelector:
    def __init__(self, cfg: KeyframeCfg | None = None):
        self.cfg = cfg or KeyframeCfg()
        self.thresh = self.cfg.sway_rms_max
        self.kf_pose: tuple[np.ndarray, np.ndarray] | None = None
        self.last_kf_idx: int | None = None
        self.n_since_veto = 0            # 连续被晃动否决的帧数
        self.records: list[FrameScore] = []
        self.thresh_history: list[float] = []

    # ------------------------------------------------------------------ #
    def decide(self, idx: int, R: np.ndarray, t: np.ndarray, sway: float,
               static_ratio: float, cover: float) -> FrameScore:
        cfg = self.cfg
        sc = FrameScore(idx=idx, sway_rms=sway, static_ratio=static_ratio,
                        cover=cover, thresh=self.thresh,
                        pose=(float(t[0]), float(t[1]), float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))))

        if self.kf_pose is None:
            sc.is_keyframe = True
            sc.votes = 3
            sc.reason = "first"
            self._accept(idx, R, t)
            self.records.append(sc)
            self.thresh_history.append(self.thresh)
            return sc

        Rk, tk = self.kf_pose
        sc.disp = float(np.linalg.norm(np.asarray(t).reshape(2) - tk))
        dR = np.asarray(R).reshape(2, 2) @ Rk.T
        sc.rot_deg = float(abs(np.degrees(np.arctan2(dR[1, 0], dR[0, 0]))))

        motion_ok = bool(sc.disp >= cfg.min_disp or sc.rot_deg >= cfg.min_rot_deg)
        quality = int(static_ratio >= cfg.min_static_ratio) + int(cover >= cfg.min_cover)
        votes = int(motion_ok) + quality
        sc.votes = votes
        sc.veto = sway > self.thresh

        gap = idx - (self.last_kf_idx if self.last_kf_idx is not None else 0)
        if sc.veto:
            self.n_since_veto += 1
            sc.reason = "sway"
            # 连续高扰动 → 抬高阈值，避免关键帧断流
            if self.n_since_veto >= cfg.adapt_window:
                # 光按比例涨太慢：把阈值直接抬到覆盖当前晃动的水平，立刻能出帧
                self.thresh = min(max(self.thresh * cfg.adapt_gain, sway * 1.05), cfg.adapt_max)
                self.n_since_veto = 0
        else:
            self.n_since_veto = 0
            need = cfg.votes_required if not cfg.require_motion else max(cfg.votes_required, 1)
            has_motion = (votes >= 1)
            if votes >= need and (motion_ok or not cfg.require_motion) and gap >= cfg.min_interval:
                sc.is_keyframe = True
                sc.reason = "votes"
            elif gap >= cfg.max_interval:
                sc.is_keyframe = True
                sc.reason = "max_interval"
            else:
                sc.reason = "few_votes" if gap >= cfg.min_interval else "interval"
            if sc.is_keyframe:
                self._accept(idx, R, t)
            else:
                self.thresh = max(cfg.sway_rms_max, self.thresh * cfg.adapt_decay)

        self.records.append(sc)
        self.thresh_history.append(self.thresh)
        return sc

    def _accept(self, idx: int, R: np.ndarray, t: np.ndarray) -> None:
        self.kf_pose = (np.asarray(R, dtype=np.float64).reshape(2, 2).copy(),
                        np.asarray(t, dtype=np.float64).reshape(2).copy())
        self.last_kf_idx = idx

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        recs = self.records
        kfs = [r for r in recs if r.is_keyframe]
        gaps = np.diff([r.idx for r in kfs]) if len(kfs) > 1 else np.zeros(0)
        return dict(
            frames=len(recs), n_keyframes=len(kfs),
            kf_ratio=float(len(kfs) / max(len(recs), 1)),
            interval_mean=float(gaps.mean()) if len(gaps) else 0.0,
            interval_min=int(gaps.min()) if len(gaps) else 0,
            interval_max=int(gaps.max()) if len(gaps) else 0,
            veto_frames=int(sum(r.veto for r in recs)),
            votes_mean=float(np.mean([r.votes for r in recs])) if recs else 0.0,
            sway_mean=float(np.mean([r.sway_rms for r in recs])) if recs else 0.0,
            sway_max=float(np.max([r.sway_rms for r in recs])) if recs else 0.0,
            thresh_final=float(self.thresh),
            thresh_max=float(max(self.thresh_history)) if self.thresh_history else 0.0,
            n_adapt=int(sum(1 for a, b in zip(self.thresh_history, self.thresh_history[1:]) if b > a + 1e-9)),
            by_reason={k: int(sum(1 for r in kfs if r.reason == k))
                       for k in sorted({r.reason for r in kfs})},
        )