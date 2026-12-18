"""定位融合与近泊位输出（论文内容 6 的后半）。

输入：
  - `GnssMonitor`（提供逐帧 GNSS 权重/状态）
  - SLAM 相对位移 `(dx, dy)`（船体系，米/帧）—— 由语义跟踪/关键帧位姿给出
  - 可选 GNSS 绝对位置 `(lat, lon)`（WGS84）
  - 静态构筑物点 + 六类语义（泊位 = 类 4 的点）
输出：
  - `FusedTrajectory`：每帧的局部/全局位置、状态、协方差
  - `BerthEvent`：接近泊位事件（进入/停留/离开），含最近泊位点与距离
可调参数：
  - `FusionCfg`：经纬度原点、融合增益、GNSS/DR 的信任衰减
  - `BerthCfg`：泊位类别、距离阈值、最短停留帧数、离开迟滞

融合模型（松耦合）：

    p_t = p_{t-1} + Δp_slam(船体系→世界系)              # 递推预测
    p_t ← (1-w)·p_t + w·p_gnss                          # GNSS 可用时校正
    w = monitor.gnss_weight × exp(-dt/τ)                # 长期无 GNSS 时信任自然衰减

泊位判定（论文"近泊位输出"）：
  用语义类 4（泊位）的点做最近邻；距离 < `enter_dist` 且连续 `min_stay` 帧
  → 产生一次 `enter` 事件；距离 > `exit_dist` 且连续 `min_leave` 帧 → `exit`。
  双阈值（enter/exit）避免在泊位边界来回触发。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .monitor import GnssMonitor, SourceState

# WGS84 近似：1 度纬度 ≈ 111320 m；经度按纬度收缩
M_PER_DEG_LAT = 111320.0

@dataclass
class FusionCfg:
    lat0: float = 30.5               # 局部原点纬度（由首帧 GNSS 给出）
    lon0: float = 114.3              # 局部原点经度
    tau_s: float = 30.0              # GNSS 信任衰减时间常数（秒）
    max_step: float = 2.0            # 单帧位移合理性上限（米），挡住匹配跳变

@dataclass
class BerthCfg:
    berth_class: int = 4             # 语义类：4 = 泊位（见 rules.py）
    enter_dist: float = 8.0          # 进入泊位的距离阈值（米）
    exit_dist: float = 14.0          # 离开泊位（迟滞）
    min_stay: int = 5                # 进入需连续满足的帧数
    min_leave: int = 5               # 离开需连续满足的帧数

@dataclass
class BerthEvent:
    kind: str                        # "enter" / "exit"
    idx: int
    t: float
    x: float
    y: float
    dist: float

    def as_row(self) -> dict:
        return dict(kind=self.kind, idx=self.idx, t=round(self.t, 2),
                    x=round(self.x, 2), y=round(self.y, 2), dist=round(self.dist, 2))

def ll_to_xy(lat: float, lon: float, cfg: FusionCfg) -> tuple[float, float]:
    """经纬度 → 局部平面 (x 东, y 北)，米。"""
    x = (lon - cfg.lon0) * M_PER_DEG_LAT * np.cos(np.radians(cfg.lat0))
    y = (lat - cfg.lat0) * M_PER_DEG_LAT
    return float(x), float(y)

@dataclass
class FusedTrajectory:
    cfg: FusionCfg = field(default_factory=FusionCfg)
    x: float = 0.0
    y: float = 0.0
    t: float = 0.0
    rows: list[dict] = field(default_factory=list)
    _offset: tuple[float, float] | None = None    # GNSS 绝对坐标 → 本轨迹坐标系的平移

    def project(self, obs_xy: tuple[float, float], monitor: GnssMonitor,
                dt: float) -> dict:
        """用 SLAM 相对位移 + GNSS 观测更新一步，返回本帧记录。

        坐标系约定：轨迹坐标与 GNSS 局部坐标**同向、差一个常量平移** `_offset`。
        首次拿到有效 GNSS 时用"当前位置 − GNSS 位置"确定该平移，之后所有校正
        都在同一坐标系里做，不会把轨迹整体拉偏。
        """
        dx, dy = obs_xy
        step = float(np.hypot(dx, dy))
        if step > self.cfg.max_step:                 # 匹配跳变保护
            k = self.cfg.max_step / max(step, 1e-9)
            dx, dy = dx * k, dy * k
        self.x += dx
        self.y += dy
        self.t += dt
        w = monitor.gnss_weight * float(np.exp(-dt / max(self.cfg.tau_s, 1e-9)))
        if monitor.last_xy is not None and w > 0.0:
            gx, gy = monitor.last_xy
            if self._offset is None:
                # 首帧有效 GNSS：把 GNSS 局部坐标平移到轨迹坐标系
                self._offset = (self.x - gx, self.y - gy)
            gx += self._offset[0]
            gy += self._offset[1]
            self.x = (1.0 - w) * self.x + w * gx
            self.y = (1.0 - w) * self.y + w * gy
        row = dict(t=round(self.t, 3), x=round(self.x, 3), y=round(self.y, 3),
                   state=monitor.state.value, w=round(w, 3),
                   sigma=round(monitor.covariance(self.t), 2))
        self.rows.append(row)
        return row

@dataclass
class BerthDetector:
    cfg: BerthCfg = field(default_factory=BerthCfg)
    in_berth: bool = False
    _stay: int = 0
    _leave: int = 0
    events: list[BerthEvent] = field(default_factory=list)
    min_dist: float = float("inf")

    def step(self, idx: int, t: float, x: float, y: float,
             berth_xy: np.ndarray | None) -> BerthEvent | None:
        """喂一帧位置与最近的泊位点，必要时产生事件。"""
        if berth_xy is None or len(berth_xy) == 0:
            dist = float("inf")
        else:
            d = np.linalg.norm(np.asarray(berth_xy, dtype=np.float64)[:, :2]
                               - np.array([[x, y]]), axis=1)
            dist = float(d.min())
        self.min_dist = min(self.min_dist, dist)
        ev = None
        if not self.in_berth:
            if dist < self.cfg.enter_dist:
                self._stay += 1
                if self._stay >= self.cfg.min_stay:
                    self.in_berth = True
                    self._leave = 0
                    ev = BerthEvent("enter", idx, t, x, y, dist)
            else:
                self._stay = 0
        else:
            if dist > self.cfg.exit_dist:
                self._leave += 1
                if self._leave >= self.cfg.min_leave:
                    self.in_berth = False
                    self._stay = 0
                    ev = BerthEvent("exit", idx, t, x, y, dist)
            else:
                self._leave = 0
        if ev is not None:
            self.events.append(ev)
        return ev

    def summary(self) -> dict:
        return dict(n_events=len(self.events),
                    enters=sum(e.kind == "enter" for e in self.events),
                    exits=sum(e.kind == "exit" for e in self.events),
                    min_dist=round(self.min_dist, 2) if np.isfinite(self.min_dist) else None)

# --------------------------------------------------------------------------- #
# 近泊位输出：位姿 + 静态构筑物点云（论文内容 6 的"供靠泊控制"）
# --------------------------------------------------------------------------- #
# 论文原文："在近泊位阶段输出位姿与静态构筑物点云供靠泊控制"
# 静态构筑物 = 语义里的岸壁(2)/桥墩(3)/泊位构筑物(4)，不含水面(1)/植被(5)/动态(6)
STATIC_CLASSES = (2, 3, 4)

@dataclass
class BerthPayload:
    """一次近泊位输出：船位姿 + 泊位附近的静态构筑物点（船体系）。"""
    idx: int
    t: float
    pose: tuple[float, float, float]           # (x, y, yaw_rad) 世界系
    points_body: np.ndarray                    # (N,3) 船体系静态点
    nearest_berth_dist: float
    state: str = ""

    def summary(self) -> dict:
        return dict(idx=int(self.idx), t=round(self.t, 2),
                    pose=[round(float(v), 3) for v in self.pose],
                    n_points=int(len(self.points_body)),
                    nearest_berth_dist=round(float(self.nearest_berth_dist), 2),
                    state=self.state)

def collect_static_points(xyz: np.ndarray, labels: np.ndarray, pose_xy: tuple[float, float],
                          yaw: float, radius: float = 20.0,
                          classes: tuple = STATIC_CLASSES) -> np.ndarray:
    """取船位 ``radius`` 内的静态构筑物点，转到船体系（供靠泊控制直接用）。

    ``xyz`` 是世界系点云，``labels`` 是语义类别（0=其他，1..6=六类）。
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    lab = np.asarray(labels).reshape(-1)
    if len(xyz) == 0 or len(lab) != len(xyz):
        return np.zeros((0, 3))
    m = np.isin(lab.astype(np.int64), np.asarray(classes, dtype=np.int64))
    if m.sum() == 0:
        return np.zeros((0, 3))
    p = xyz[m]
    d = p[:, :2] - np.asarray(pose_xy, dtype=np.float64).reshape(1, 2)
    near = np.linalg.norm(d, axis=1) <= radius
    p = p[near]
    if len(p) == 0:
        return np.zeros((0, 3))
    c, s = np.cos(-yaw), np.sin(-yaw)                 # 世界 → 船体
    body = np.empty_like(p)
    body[:, 0] = c * d[near, 0] - s * d[near, 1]
    body[:, 1] = s * d[near, 0] + c * d[near, 1]
    body[:, 2] = p[:, 2]
    return body