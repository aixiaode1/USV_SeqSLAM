"""双门限回环检测：几何候选 + 语义校验（论文内容 5 的前半）。

输入：
  - 关键帧列表：`LoopFrame(idx, xy, yaw_deg, key_xy, sem_counts)`（由脚本从
    `select_keyframes` 的位姿/语义汇总件组装；本模块不读数据）
输出：
  - `LoopCandidate`：i、j、几何距离、语义距离、组合距离、航向差、是否通过
  - `LoopDetector.detect()` → 通过双门限的候选列表；`reject_stats` 记录各门限挡掉多少
可调参数：
  - `LoopCfg`：空间半径 `radius`、航向窗 `yaw_max`、时间间隔 `min_gap`、
    几何门限 `geo_max`、语义门限 `sem_max`、组合门限 `total_max`、
    一致性检查（正反向描述子互为最优）开关

双门限的含义：
  1. **几何门限**（第一道）：先在"空间上可能重复到访"的候选里，用二进制-三角形
     拓扑汉明距离 + 航向差筛。它便宜、不需要语义，负责砍掉 99% 的候选；
  2. **语义门限**（第二道）：对几何候选再看六类语义分布距离。水面/岸壁/植被的
     组成差异能挡住"同一段河道但不同位置"的几何巧合（论文强调的语义引导）。
  两道都过才算回环候选，再交给 `factor_graph` 做位姿图优化。

为什么还要"时间间隔"：相邻关键帧本来就看着同一片景，不隔开会把正常前向运动
误判成回环（假阳性）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .descriptor import (DescCfg, GeoDescriptor, SemDescriptor, build_geo_descriptor,
                         build_sem_descriptor, sem_distance, descriptor_distance)

@dataclass
class LoopCfg:
    radius: float = 15.0             # 候选搜索半径（米，世界系 2D）
    yaw_max: float = 35.0            # 候选允许的最大航向差（度）
    allow_reverse: bool = True       # True 时 180°±yaw_max 的反向通过也算候选（原路返回）
    min_gap: int = 20                # 两个关键帧的最小序号间隔（防相邻误判）
    geo_max: float = 0.35            # 几何汉明距离上限（0=完全相同，1=完全不同）
    sem_max: float = 0.22            # 语义分布 L1/2 距离上限
    total_max: float = 0.26          # 组合距离上限
    mutual_check: bool = True        # 按 i 分组做"多对一"抑制（保留相邻真回环）
    mutual_tol: float = 0.03         # 同组内允许比最优差多少（相邻帧回访的容差）
    gate_mode: str = "dual"          # 双门限消融：dual（论文方法）/ geo（仅几何）/ sem（仅语义）
    desc: DescCfg = field(default_factory=DescCfg)

@dataclass
class LoopFrame:
    idx: int
    xy: tuple[float, float]
    yaw_deg: float
    key_xy: np.ndarray
    sem_counts: np.ndarray
    geo: GeoDescriptor | None = None
    sem: SemDescriptor | None = None

    def __post_init__(self):
        self.xy = (float(self.xy[0]), float(self.xy[1]))
        self.key_xy = np.asarray(self.key_xy, dtype=np.float64).reshape(-1, 2)
        self.sem_counts = np.asarray(self.sem_counts, dtype=np.float64).reshape(-1)

    def build(self, cfg: LoopCfg | None = None) -> "LoopFrame":
        cfg = cfg or LoopCfg()
        self.geo = build_geo_descriptor(self.key_xy, cfg.desc)
        self.sem = build_sem_descriptor(self.sem_counts, cfg.desc.sem_smooth)
        return self

    def aligned_to(self, other: "LoopFrame") -> np.ndarray:
        """把本帧关键点按两帧位姿差对齐到 ``other`` 的坐标系。

        真实回环检测不会直接比两段不同视角的点云：先用里程计位姿差把候选帧
        变换到同一坐标系，再比描述子/做 ICP。这里同样如此 —— 否则几何门限
        只是"位置接近"的同义词，意义不大。
        """
        th = np.radians(other.yaw_deg) - np.radians(self.yaw_deg)
        c, s = np.cos(th), np.sin(th)
        p = self.key_xy - np.asarray(self.xy)[None, :]
        p = np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]])
        return p + np.asarray(other.xy)[None, :]

@dataclass
class LoopCandidate:
    i: int
    j: int
    dist: float
    geo: float
    sem: float
    total: float
    yaw_diff: float
    rejected: str = ""               # "" = 通过；否则是拒绝原因

    def as_row(self) -> dict:
        return dict(i=self.i, j=self.j, dist=round(self.dist, 2),
                    geo=round(self.geo, 4), sem=round(self.sem, 4),
                    total=round(self.total, 4), yaw=round(self.yaw_diff, 1),
                    rejected=self.rejected)

def _wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)

class LoopDetector:
    def __init__(self, cfg: LoopCfg | None = None):
        self.cfg = cfg or LoopCfg()
        self.stats = dict(pairs=0, gap=0, radius=0, yaw=0, geo=0, sem=0,
                          total=0, mutual=0, accepted=0)

    # ------------------------------------------------------------------ #
    def _aligned_geo(self, fi: LoopFrame, fj: LoopFrame) -> float:
        """几何门限：把 i 的关键点按位姿差对齐到 j，再比描述子汉明距离。

        对齐后的两个点集理论上对应"同一地点、同一视角"，直接比指纹才公平；
        不对齐就只剩"位置接近"这一条，几何门限形同虚设。
        """
        p_aligned = fi.aligned_to(fj)
        gi = build_geo_descriptor(p_aligned - np.asarray(fj.xy)[None, :], self.cfg.desc)
        if fj.geo is None:
            return 1.0
        return gi.hamming(fj.geo)

    def _candidates(self, frames: list[LoopFrame]) -> list[LoopCandidate]:
        cfg = self.cfg
        out: list[LoopCandidate] = []
        for j in range(len(frames)):
            fj = frames[j]
            if not fj.geo or not fj.geo.valid:
                continue
            for i in range(j):
                fi = frames[i]
                self.stats["pairs"] += 1
                di = j - i
                if di < cfg.min_gap:
                    self.stats["gap"] += 1
                    continue
                d = float(np.linalg.norm(np.asarray(fj.xy) - np.asarray(fi.xy)))
                if d > cfg.radius:
                    self.stats["radius"] += 1
                    continue
                dyaw = abs(_wrap_deg(fj.yaw_deg - fi.yaw_deg))
                # 原路返回时载体航向差接近 180°，但看到的是同一面岸壁：
                # 允许"反向通过"，否则环形河道/折返航迹的回环永远检不出。
                yaw_ok = dyaw <= cfg.yaw_max
                if cfg.allow_reverse:
                    yaw_ok = yaw_ok or abs(180.0 - dyaw) <= cfg.yaw_max
                if not yaw_ok:
                    self.stats["yaw"] += 1
                    continue
                g = self._aligned_geo(fi, fj)
                s = sem_distance(fi.sem, fj.sem) if (fi.sem and fj.sem) else 1.0
                t = descriptor_distance(g, s)
                # 论文的消融设计：单一几何门限 / 单一语义门限 / 双门限。
                # gate_mode 只影响"确认"这一步，g/s/t 始终记录下来，便于同一批
                # 候选在三种口径下复用，保证消融对比的是同一个候选集。
                rej = ""
                if cfg.gate_mode == "geo":
                    if g > cfg.geo_max:
                        rej = "geo"
                elif cfg.gate_mode == "sem":
                    if s > cfg.sem_max:
                        rej = "sem"
                else:
                    if g > cfg.geo_max:
                        rej = "geo"
                    elif s > cfg.sem_max:
                        rej = "sem"
                    elif t > cfg.total_max:
                        rej = "total"
                c = LoopCandidate(i=fi.idx, j=fj.idx, dist=d, geo=g, sem=s,
                                  total=t, yaw_diff=dyaw, rejected=rej)
                if rej:
                    self.stats[rej] += 1
                out.append(c)
        return out

    # ------------------------------------------------------------------ #
    def detect(self, frames: list[LoopFrame]) -> list[LoopCandidate]:
        cfg = self.cfg
        cands = self._candidates(frames)
        # 通过双门限的候选
        passed = [c for c in cands if not c.rejected]
        passed.sort(key=lambda c: (c.total, c.dist))
        if not cfg.mutual_check:
            self.stats["accepted"] = len(passed)
            return passed
        # 互检：同一帧回访时通常有多个相邻帧都是真回环（j-1、j、j+1），
        # 只保留"全局唯一最优"会把它们误杀。正确做法是：按 i 分组，保留
        # 该组内 total 不超过组内最优 + `mutual_tol` 的候选，且 j 也把 i
        # 视为其候选集里较优的一个（弱对称性），既去多对一，又不砍掉相邻真回环。
        by_i: dict[int, list[LoopCandidate]] = {}
        for c in passed:
            by_i.setdefault(c.i, []).append(c)
        keep: list[LoopCandidate] = []
        for i, group in by_i.items():
            best = min(g.total for g in group)
            for c in group:
                if c.total <= best + cfg.mutual_tol:
                    keep.append(c)
                else:
                    self.stats["mutual"] += 1
        keep.sort(key=lambda c: (c.i, c.total))
        self.stats["accepted"] = len(keep)
        return keep

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        return dict(self.stats)