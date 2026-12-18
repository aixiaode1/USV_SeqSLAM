"""GNSS 质量监测与定位源降级状态机（论文内容 6 的前半）。

输入：
  - GNSS 记录序列：``(pc_time, lat, lon, quality, n_sat, hdop, pdop, speed)``
    （字段与 `r07_dataset/acquisition/writers.GnssWriter` 的 CSV 一致）
  - 可选 SLAM 相对位姿增量（只用其"是否可用"）
输出：
  - 每帧的 `GnssObs`（质量判据 + 可用性）
  - `SourceState`：`GNSS / GNSS_WEAK / DEAD_RECKONING / LOST` 之一
  - `Mode` 历史与切换事件（用于论文的"遮挡-降级-回切"曲线）
可调参数：
  - `GnssCfg`：卫星数下限、PDOP 上限、质量等级、连续无效帧数（迟滞）、
    回切需要的连续有效帧数、速度合理性上限

状态机（论文的"降级-回切"）：

    GNSS ──(连续 weak_enter 帧无效)──> DEAD_RECKONING ──(连续 lost_enter 帧)──> LOST
      ↑                                      │                                    │
      └──────(连续 recover_enter 帧有效)─────┴────────────────────────────────────┘

* **迟滞**：进入降级要连续 N 帧无效，回切要连续 M 帧有效，避免在阈值边缘抖动；
* **DEAD_RECKONING**：用 IMU/里程计递推，输出仍然连续，但协方差随时间膨胀；
* **LOST**：递推也失效（超时），只输出"不可定位"；
* **质量判据**：quality ∈ {0,1,2,4,5,6}（NMEA fix quality），n_sat ≥ min_sat，
  PDOP ≤ max_pdop，HDOP ≤ max_hdop，速度 ≤ max_speed —— 任一不满足即 weak。

为什么不用简单阈值切换：真实桥下/岸壁遮挡是"短时丢星"，硬切换会让轨迹在
真实可用与不可用之间反复跳，正是论文要避免的。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

class SourceState(str, Enum):
    GNSS = "GNSS"
    GNSS_WEAK = "GNSS_WEAK"
    DEAD_RECKONING = "DEAD_RECKONING"
    LOST = "LOST"

@dataclass
class GnssCfg:
    min_sat: int = 6                 # 卫星数下限
    max_pdop: float = 6.0            # PDOP 上限
    max_hdop: float = 3.0            # HDOP 上限
    min_quality: int = 1             # 最低 fix quality（0=无效，1=单点，2=DGPS...）
    max_speed: float = 15.0          # 速度合理性上限（m/s）
    weak_enter: int = 3              # 连续多少帧 weak → 进入 GNSS_WEAK
    demote_enter: int = 5            # 连续多少帧 weak → 降级到 DEAD_RECKONING
    lost_enter: int = 30             # 降级持续多少帧 → LOST
    recover_enter: int = 5           # 连续多少帧 good → 回切 GNSS
    dr_drift_per_s: float = 0.05     # 递推误差增长率（m/s），给协方差用

@dataclass
class GnssObs:
    t: float
    lat: float = float("nan")
    lon: float = float("nan")
    quality: int = -1
    n_sat: int = -1
    hdop: float = float("nan")
    pdop: float = float("nan")
    speed: float = float("nan")
    good: bool = False
    reasons: tuple = ()

    def as_row(self) -> dict:
        return dict(t=round(self.t, 3), quality=self.quality, n_sat=self.n_sat,
                    hdop=round(self.hdop, 2) if self.hdop == self.hdop else None,
                    pdop=round(self.pdop, 2) if self.pdop == self.pdop else None,
                    good=int(self.good), reasons="|".join(self.reasons))

@dataclass
class StateEvent:
    t: float
    frm: SourceState
    to: SourceState
    n_frames: int
    reason: str

@dataclass
class GnssMonitor:
    """逐帧评估 GNSS 质量并维护状态机。"""
    cfg: GnssCfg = field(default_factory=GnssCfg)
    state: SourceState = SourceState.LOST
    n_good: int = 0
    n_weak: int = 0
    n_bad_total: int = 0
    events: list[StateEvent] = field(default_factory=list)
    history: list[tuple[float, SourceState]] = field(default_factory=list)
    last_xy: tuple[float, float] | None = None     # 最近一帧有效 GNSS 的局部坐标
    _n_obs: int = 0
    _t_lost: float = 0.0

    # ------------------------------------------------------------------ #
    def judge(self, obs: GnssObs) -> GnssObs:
        """按质量判据给单帧定性（不改状态）。"""
        reasons = []
        c = self.cfg
        if not (obs.lat == obs.lat and obs.lon == obs.lon):
            reasons.append("无定位")
        if obs.quality < c.min_quality:
            reasons.append(f"quality={obs.quality}")
        if obs.n_sat < c.min_sat:
            reasons.append(f"n_sat={obs.n_sat}")
        if obs.pdop == obs.pdop and obs.pdop > c.max_pdop:
            reasons.append(f"pdop={obs.pdop:.1f}")
        if obs.hdop == obs.hdop and obs.hdop > c.max_hdop:
            reasons.append(f"hdop={obs.hdop:.1f}")
        if obs.speed == obs.speed and abs(obs.speed) > c.max_speed:
            reasons.append(f"speed={obs.speed:.1f}")
        obs.good = not reasons
        obs.reasons = tuple(reasons)
        return obs

    # ------------------------------------------------------------------ #
    def _set(self, t: float, to: SourceState, n: int, reason: str) -> None:
        if to == self.state:
            return
        self.events.append(StateEvent(t=t, frm=self.state, to=to, n_frames=n, reason=reason))
        self.state = to
        if to == SourceState.LOST:
            self._t_lost = t

    def step(self, obs: GnssObs, to_xy=None) -> SourceState:
        """喂一帧观测，返回当前状态。

        ``to_xy(lat, lon) -> (x, y)`` 可选：有效观测时用来更新 `last_xy`，
        供轨迹融合做绝对位置校正（避免 monitor 反向依赖 fusion 造成循环导入）。
        """
        self.judge(obs)
        self._n_obs += 1
        if obs.good and to_xy is not None:
            try:
                self.last_xy = to_xy(obs.lat, obs.lon)
            except (TypeError, ValueError):
                self.last_xy = None
        if obs.good:
            self.n_good += 1
            self.n_weak = 0
            self.n_bad_total = 0
            if self.state != SourceState.GNSS and self.n_good >= self.cfg.recover_enter:
                self._set(obs.t, SourceState.GNSS, self.n_good, "连续有效回切")
        else:
            self.n_good = 0
            self.n_weak += 1
            self.n_bad_total += 1
            if self.n_weak >= self.cfg.weak_enter and self.state == SourceState.GNSS:
                self._set(obs.t, SourceState.GNSS_WEAK, self.n_weak, "连续无效观测")
            if self.n_bad_total >= self.cfg.demote_enter and self.state in (
                    SourceState.GNSS, SourceState.GNSS_WEAK):
                self._set(obs.t, SourceState.DEAD_RECKONING, self.n_bad_total, "GNSS 降级")
            if (self.n_bad_total >= self.cfg.lost_enter
                    and self.state == SourceState.DEAD_RECKONING):
                self._set(obs.t, SourceState.LOST, self.n_bad_total, "递推超时")
        self.history.append((obs.t, self.state))
        return self.state

    # ------------------------------------------------------------------ #
    @property
    def gnss_weight(self) -> float:
        """当前 GNSS 在轨迹融合里的权重 ∈ [0,1]（1=全信 GNSS，0=完全用 SLAM）。"""
        if self.state == SourceState.GNSS:
            return 1.0
        if self.state == SourceState.GNSS_WEAK:
            return 0.5
        return 0.0

    def covariance(self, t: float) -> float:
        """当前定位不确定度（米）：GNSS 可用时按 PDOP 粗估，递推时随时间膨胀。"""
        if self.state == SourceState.GNSS:
            return 2.0
        if self.state == SourceState.GNSS_WEAK:
            return 5.0
        dt = max(0.0, t - self._t_lost)
        return float(10.0 + self.cfg.dr_drift_per_s * dt * 10.0)

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for _, s in self.history:
            counts[s.value] = counts.get(s.value, 0) + 1
        return dict(frames=self._n_obs, final=self.state.value, counts=counts,
                    events=[dict(t=round(e.t, 3), frm=e.frm.value, to=e.to.value,
                                 n=e.n_frames, reason=e.reason) for e in self.events])