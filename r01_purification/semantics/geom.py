"""几何预处理链：去畸变 → 规格门限 → 共享 kNN → 13 维先验 → 聚类。

输入：
  - `Frame`、`ImuSeries`
输出：
  - `FrameGeom`（`xyz/prior/nbr/nbr_d2/clusters/water_z/stats`）
可调参数：
  - 沿用 `cfg.gate`/`cfg.deskew`/`cfg.prior`/`cfg.cluster`
  - `k_nbr = max(k_normal+1, k_point+1)`（默认 11）
  - 水面高度做 7 帧中值平滑（`_water_z_hist`）

这一层只做"纯几何"，不含语义；语义（六类）在 ``semantics/fusion.py`` 里接上。
一次 kNN 索引同时服务法向、深度对比和点级图的边，避免重复建索引。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.config import PipelineCfg
from ..detect.cluster import ClusterSet, cluster_features, voxel_cluster
from ..preprocess import filters as F
from ..preprocess.motion import deskew_frame
from ..priors.build import build_priors
from common.utils.knn import GridNN

@dataclass
class FrameGeom:
    idx: int
    t0: float
    t1: float
    xyz: np.ndarray                  # 保留点（去畸变后）
    power: np.ndarray
    prior: np.ndarray                # (N,D) 先验特征
    t_rel: np.ndarray
    water_z: float
    clusters: ClusterSet
    nbr: np.ndarray                  # (N,K) 点级近邻，K = k_point + 1
    nbr_d2: np.ndarray
    stats: dict = field(default_factory=dict)

class GeomProcessor:
    """把一帧原始点云变成"可聚类、可语义"的中间表示。"""

    def __init__(self, cfg: PipelineCfg, imu=None):
        self.cfg = cfg
        self.imu = imu
        self.gate_cfg = F.GateConfig(
            r_min=cfg.gate.r_min, r_max=cfg.gate.r_max,
            elev_min_deg=cfg.gate.elev_min_deg, elev_max_deg=cfg.gate.elev_max_deg,
            water_band=cfg.gate.water_band, below_band=cfg.gate.below_band,
        )
        self._water_z_hist: list[float] = []

    # ------------------------------------------------------------------ #
    def process(self, frame) -> FrameGeom:
        stats = dict(n_raw=int(len(frame.xyz)))
        xyz = frame.xyz
        power = frame.power
        t_rel = frame.t - frame.t1

        # ① IMU 预积分去畸变
        if (self.cfg.deskew.enabled and self.cfg.deskew.mode != "none"
                and self.imu is not None and len(self.imu.t) > 10):
            d = deskew_frame(frame, self.imu,
                             velocity_body=self.cfg.deskew.velocity_body,
                             dt=self.cfg.deskew.dt, mode=self.cfg.deskew.mode,
                             time_offset=self.cfg.deskew.time_offset)
            xyz = d.xyz
            stats["deskew_angular_rate"] = d.mean_angular_rate
            stats["deskew_rot_deg"] = float(np.degrees(d.rot_displacement))
        else:
            stats["deskew_angular_rate"] = 0.0
            stats["deskew_rot_deg"] = 0.0
        stats["rot_deg"] = stats["deskew_rot_deg"]

        # ② 规格门限 + 水面分层（水面点保留，交给语义判）
        g = F.spec_gate(xyz, self.gate_cfg, water_z=self.cfg.gate.water_z)
        water_z = self._smooth_water(g["water_z"], g["water_conf"])
        if self.cfg.gate.water_z is not None:
            water_z = float(self.cfg.gate.water_z)
        elif abs(water_z - g["water_z"]) > 1e-9:
            g = F.spec_gate(xyz, self.gate_cfg, water_z=water_z)
        keep = g["keep"]
        stats.update(
            water_z=float(water_z), water_conf=float(g["water_conf"]),
            n_spec_out=int((g["labels"] == F.LABEL_OUT_OF_SPEC).sum()),
            n_water_band=int((g["labels"] == F.LABEL_WATER).sum()),
            n_below=int((g["labels"] == F.LABEL_BELOW).sum()),
            n_kept=int(keep.sum()),
        )

        xyz_k = xyz[keep]
        power_k = power[keep]
        t_k = t_rel[keep]

        # ③ 一次 kNN：法向 / 深度对比 / 点级图 共用
        k_nbr = max(self.cfg.prior.k_normal + 1, self.cfg.semantics.k_point + 1)
        if len(xyz_k) >= 4:
            nbr, nbr_d2 = GridNN(xyz_k, self.cfg.prior.normal_res).query_knn(xyz_k, k_nbr)
        else:
            nbr = np.full((len(xyz_k), k_nbr), -1, dtype=np.int64)
            nbr_d2 = np.full((len(xyz_k), k_nbr), np.inf)
        pri = build_priors(xyz_k, power_k, water_z,
                           k_normal=self.cfg.prior.k_normal,
                           normal_res=self.cfg.prior.normal_res,
                           t_rel=t_k, nbr=nbr, nbr_d2=nbr_d2)

        # ④ 聚类
        labels = voxel_cluster(xyz_k, cell=self.cfg.cluster.cell,
                               min_points=self.cfg.cluster.min_samples)
        cs = cluster_features(xyz_k, labels, water_z,
                              min_points=self.cfg.cluster.min_points)
        stats.update(n_clusters=len(cs), n_noise=int((labels == -1).sum()),
                     n_clustered=int((labels >= 0).sum()))

        return FrameGeom(idx=frame.idx, t0=frame.t0, t1=frame.t1,
                         xyz=xyz_k, power=power_k, prior=pri["prior"],
                         t_rel=t_k, water_z=float(water_z), clusters=cs,
                         nbr=nbr, nbr_d2=nbr_d2, stats=stats)

    # ------------------------------------------------------------------ #
    def _smooth_water(self, z: float, conf: float) -> float:
        if conf > 0.02:
            self._water_z_hist.append(float(z))
            if len(self._water_z_hist) > 7:
                self._water_z_hist.pop(0)
        if not self._water_z_hist:
            return float(z)
        return float(np.median(self._water_z_hist))