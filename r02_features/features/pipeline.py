"""特征提取流水线：`FrameSemantics` → 语义加权角点/面点。

输入：
  - `FrameSemantics`（含 `geom.nbr`，不足时本模块补建 k=20 邻域）
输出：
  - `FeatureSet`；`FeatureExtractor.summary()` 多帧汇总
可调参数：
  - `FeatCfg`（k_feature/radius/分位/体素/封顶）见 `select.py`
  - `SemanticWeightCfg`（hard_conf/other_weight/attenuate）见 `semantic_weight.py`

对外只有 ``FeatureExtractor.extract(sem) -> FeatureSet``。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from common.config import PipelineCfg
from .select import FeatCfg, FeatureSet, extract_features
from .semantic_weight import PointWeights, SemanticWeightCfg, point_weights

class FeatureExtractor:
    def __init__(self, cfg: PipelineCfg | None = None,
                 feat: FeatCfg | None = None,
                 sem: SemanticWeightCfg | None = None):
        self.cfg = cfg or PipelineCfg()
        self.feat = feat or FeatCfg()
        self.sem = sem or SemanticWeightCfg()

    # ------------------------------------------------------------------ #
    def weights(self, sem_frame) -> PointWeights:
        return point_weights(sem_frame, self.sem)

    def extract(self, sem_frame) -> FeatureSet:
        t0 = time.perf_counter()
        pw = self.weights(sem_frame)
        xyz = sem_frame.geom.xyz
        nbr = sem_frame.geom.nbr
        k = int(self.feat.k_feature)
        if nbr.shape[1] < k + 1 or nbr.shape[0] != len(xyz):
            # 语义阶段只建了 k=11 的邻域；特征阶段要更大的 k，这里补建一次。
            # 半径上限按云的实际密度自适应：先不带半径查一次，用第 k 近邻距离定半径，
            # 再按该半径重查 —— 否则 7777 这种稀疏云整帧都没有可信邻域。
            from common.utils.knn import GridNN
            res = max(self.cfg.prior.normal_res, 0.4)
            nbr0, d20 = GridNN(xyz, res).query_knn(xyz, k + 1)
            dk = np.sqrt(d20[:, -1])
            dk = dk[np.isfinite(dk) & (dk > 0)]
            med = float(np.median(dk)) if len(dk) else self.feat.radius
            r = float(np.clip(2.5 * med, 0.6, 3.0)) if self.feat.radius <= 0 else self.feat.radius
            nbr, _ = GridNN(xyz, max(res, r)).query_knn(xyz, k + 1, max_r=r)
        fs = extract_features(xyz, nbr, pw, self.feat, nbr_k=k)
        fs.stats.update(pw.stats(sem_frame.point_labels))
        fs.stats["t_feat_ms"] = (time.perf_counter() - t0) * 1e3
        return fs

    # ------------------------------------------------------------------ #
    @staticmethod
    def summary(fs_list: list[FeatureSet]) -> dict:
        """多帧汇总（给报告用）。"""
        if not fs_list:
            return {}
        keys = ["n_corner", "n_planar", "corner_score_mean", "planar_score_mean",
                "corner_w_mean", "planar_w_mean", "veto_ratio", "w_mean"]
        out = {}
        for k in keys:
            vals = [f.stats.get(k) for f in fs_list if f.stats.get(k) is not None]
            if vals:
                out[k] = float(np.mean(vals))
        out["frames"] = len(fs_list)
        return out