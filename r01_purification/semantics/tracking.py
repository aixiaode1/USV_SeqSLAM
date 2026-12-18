"""帧间刚体配准 + 残差：判动态漂浮物（「动」是时序属性，单帧几何判不了）。

输入（数组，不是文件）：
  - 连续帧的 `node_xyz (M,3)`、`node_count (M,)`、`z_rel (M,)`
  - 语义先验掩码 `allowed (M,) bool`：只有"其他"类且非平面片的节点才可能是漂浮物
输出（数组）：
  - `moving (M,) bool`：确认后的动态节点
  - `NodeTracker.last_stats`：`n_matches / n_candidate / moving_ratio / gated / ego_x / ego_y / ego_yaw_deg`

可调参数见文件顶部的 `TRACK_*` 常量（`TrackCfg` 的默认值全部取自那里）。

几何孤立地看，"贴水面的小物体"和"漂浮物"没有区别（可能只是桥墩脚、水草、
或者水面碎波的回波）。动态是**时序属性**，必须靠帧间一致性判：

1. 当前帧节点与上一帧节点做最近邻匹配；
2. 用匹配点对做 2D Kabsch，估计船的刚体运动 (R(θ), t)（鲁棒：多轮剔除离群）；
3. 残差 ``|R·p_prev + t − p_cur|`` 超阈值、贴水面、体量小 **且语义允许** → 进"候选"；
4. 候选要**连续 `confirm_frames` 帧**都成立才确认（单帧异常不给 6）；
5. **位姿门控**：本帧转角超过门限时整帧不判动态（实测静止航次里原来误报
   2.0–5.7% 的动态点，主要就是残差没门控）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.utils.knn import GridNN

# ============================ 可调参数（只改这一段） ============================
TRACK_MATCH_RADIUS = 3.0        # 帧间最近邻匹配半径（米）
TRACK_MOVING_THRESH = 0.35      # 残差阈值（米/帧；0.1 s 一帧时 ≈3.5 m/s）
TRACK_MIN_MATCHES = 30          # 匹配点对少于此数就不做刚体估计
TRACK_CONFIRM_FRAMES = 3        # 连续多少帧命中才确认（单帧异常不给 6）
TRACK_FLOATER_MAX_H = 0.8       # 距水面多高以内算"漂浮物"（米）
TRACK_FLOATER_MAX_PTS = 300     # 体量：节点点数上限
TRACK_MAX_EGO_YAW_DEG = 4.0     # 本帧转角超过它就整帧不判动态（防转弯误删结构）
TRACK_YAW_THR_GAIN = 6.0        # 残差阈值随转角放大的系数
TRACK_KABSCH_ROUNDS = 2         # 鲁棒 Kabsch 的剔野轮数
TRACK_KABSCH_SIGMA = 3.0        # 剔野倍数
# ==============================================================================

def kabsch_2d(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘 2D 刚体变换：``dst ≈ R(θ) src + t``。"""
    c_s = src.mean(0)
    c_d = dst.mean(0)
    A = (src - c_s).T @ (dst - c_d)
    U, _, Vt = np.linalg.svd(A)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = c_d - R @ c_s
    return R, t

@dataclass
class TrackCfg:
    """默认值全部取自文件顶部的 TRACK_* 常量。"""

    match_radius: float = TRACK_MATCH_RADIUS
    moving_thresh: float = TRACK_MOVING_THRESH
    min_matches: int = TRACK_MIN_MATCHES
    confirm_frames: int = TRACK_CONFIRM_FRAMES
    floater_max_height: float = TRACK_FLOATER_MAX_H
    floater_max_points: int = TRACK_FLOATER_MAX_PTS
    max_ego_yaw_deg: float = TRACK_MAX_EGO_YAW_DEG
    yaw_thr_gain: float = TRACK_YAW_THR_GAIN
    kabsch_rounds: int = TRACK_KABSCH_ROUNDS
    kabsch_sigma: float = TRACK_KABSCH_SIGMA

class NodeTracker:
    def __init__(self, cfg: TrackCfg | None = None):
        self.cfg = cfg or TrackCfg()
        self.prev_xyz: np.ndarray | None = None
        self.prev_hits: np.ndarray | None = None     # 每个节点连续命中帧数
        self.ego = (np.eye(2), np.zeros(2))
        self.last_stats: dict = {}

    def update(self, node_xyz: np.ndarray, node_count: np.ndarray,
               z_rel: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
        """返回当前帧每个节点的 ``moving`` 布尔掩膜。

        ``allowed`` 是语义先验（True = 这个节点有可能是漂浮物）：岸壁/桥墩/植被
        这类结构不会被判成动态，从源头堵掉"把结构删了"的错误。
        """
        cfg = self.cfg
        M = len(node_xyz)
        moving = np.zeros(M, dtype=bool)
        if M == 0:
            return moving
        if allowed is None:
            allowed = np.ones(M, dtype=bool)
        if self.prev_xyz is None or len(self.prev_xyz) == 0:
            self.prev_xyz = node_xyz.copy()
            self.prev_hits = np.zeros(M, dtype=np.int64)
            self.last_stats = dict(n_matches=0, ego=(0.0, 0.0, 0.0))
            return moving

        idx, d2 = GridNN(self.prev_xyz, cfg.match_radius).query_knn(
            node_xyz, 1, max_r=cfg.match_radius)
        m = idx[:, 0] >= 0
        cur = node_xyz[m]
        prev = self.prev_xyz[idx[m, 0]]
        if len(cur) < cfg.min_matches:
            self.prev_xyz = node_xyz.copy()
            self.prev_hits = np.zeros(M, dtype=np.int64)
            self.last_stats = dict(n_matches=int(len(cur)), ego=(0.0, 0.0, 0.0))
            return moving

        # 鲁棒 Kabsch：多轮剔除离群
        sel = np.ones(len(cur), dtype=bool)
        R, t = kabsch_2d(prev[:, :2], cur[:, :2])
        for _ in range(cfg.kabsch_rounds):
            R, t = kabsch_2d(prev[sel][:, :2], cur[sel][:, :2])
            pred = prev[:, :2] @ R.T + t
            res = np.linalg.norm(pred - cur[:, :2], axis=1)
            sigma = np.median(res) * 1.4826 + 1e-6
            sel = res < max(cfg.kabsch_sigma * sigma, cfg.moving_thresh)
        res = np.linalg.norm(prev[:, :2] @ R.T + t - cur[:, :2], axis=1)
        theta = float(np.arctan2(R[1, 0], R[0, 0]))
        yaw_deg = float(np.degrees(theta))

        # 位姿门控：转弯帧整体残差被位姿误差放大，整帧不判动态
        gated = abs(yaw_deg) > cfg.max_ego_yaw_deg
        thr = cfg.moving_thresh * (1.0 + cfg.yaw_thr_gain * abs(theta))
        small = (node_count < cfg.floater_max_points) & (z_rel < cfg.floater_max_height)
        raw = (res > thr) & small[m] & np.asarray(allowed)[m] & (not gated)

        # 连续命中计数：上一帧的计数按最近邻继承，本帧不成立就清零
        hits = np.zeros(M, dtype=np.int64)
        if self.prev_hits is not None and len(self.prev_hits) == len(self.prev_xyz):
            hits[m] = self.prev_hits[idx[m, 0]]
        hits[m] = np.where(raw, hits[m] + 1, 0)
        moving = hits >= max(int(cfg.confirm_frames), 1)

        self.prev_xyz = node_xyz.copy()
        self.prev_hits = hits
        self.ego = (R, t)
        self.last_stats = dict(n_matches=int(len(cur)),
                               moving_ratio=float(moving.mean()),
                               n_candidate=int(raw.sum()),
                               gated=bool(gated),
                               ego_x=float(t[0]), ego_y=float(t[1]),
                               ego_yaw_deg=yaw_deg)
        return moving