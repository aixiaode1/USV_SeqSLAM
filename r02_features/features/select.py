"""特征选点：分位预算 + 体素非极大抑制 + 数量封顶。

输入：
  - `xyz`、kNN、`PointWeights`
输出：
  - `FeatureSet(corner_idx, planar_idx, corner_score, planar_score, weights, desc, thresholds, stats)`
可调参数：
  - `k_feature` 20；`radius` 0=按密度自适应（`2.5×第k近邻距离`，夹 0.6~3.0 m）
  - `corner_quantile` 0.90、`planar_quantile` 0.70
  - `corner_min_score` 0.02、`planar_min_score` 0.55（稀疏云可调低）
  - `corner_voxel` 0.5 m、`planar_voxel` 0.7 m（NMS）
  - `max_corners` 600、`max_planars` 1000、`min_weight` 0.05、`min_points` 8

流程（每帧）：

1. 候选 = 得分 ≥ 阈值（阈值取"有效点上分位数"与绝对下限的较大者）；
2. 语义零权重的点直接排除（硬禁止）；
3. **体素非极大抑制**：同一 0.5 m（角）/0.7 m（面）格子里只留得分最高的点，
   避免特征全挤在一处（既有 SLAM 的常见做法，这里用排序 + unique 向量化实现）；
4. 数量封顶（角 600 / 面 1000），按得分取前 N。

没有用 LOAM 那种"按扫描线取曲率极值"，因为 Livox 是固态非重复扫描，没有稳定扫描线。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

@dataclass
class FeatCfg:
    k_feature: int = 20              # 特征估计的邻域点数（k 越小邻域越"扁"，易把平面误判成棱）
    radius: float = 0.0              # 邻域半径上限（米）；0 = 按每帧点云密度自适应
    corner_quantile: float = 0.90    # 角点得分分位（在有权点上）
    planar_quantile: float = 0.70    # 面点得分分位
    corner_min_score: float = 0.02   # 角点得分绝对下限（只挡掉近乎为零的）
    planar_min_score: float = 0.55   # 面点得分绝对下限（平面 1−λ0/λ1 通常 >0.9）
    corner_voxel: float = 0.5        # 角点 NMS 体素
    planar_voxel: float = 0.7        # 面点 NMS 体素
    max_corners: int = 600
    max_planars: int = 1000
    min_weight: float = 0.05         # 语义权重下限
    min_points: int = 8              # 每帧太少时不提取

def _voxel_nms(xyz: np.ndarray, score: np.ndarray, idx: np.ndarray,
               voxel: float) -> np.ndarray:
    """同一体素内保留得分最高的点。"""
    if len(idx) == 0:
        return idx
    cell = np.floor(xyz[idx] / max(voxel, 1e-3)).astype(np.int64)
    key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
    order = np.argsort(-score[idx], kind="stable")
    key_s = key[order]
    _, first = np.unique(key_s, return_index=True)
    return idx[order[first]]

def _pick(xyz: np.ndarray, score: np.ndarray, w: np.ndarray, cfg: FeatCfg,
          quantile: float, min_score: float, voxel: float, cap: int) -> tuple[np.ndarray, float]:
    ok = (w >= cfg.min_weight) & np.isfinite(score)
    if ok.sum() < cfg.min_points:
        return np.zeros(0, dtype=np.int64), float("inf")
    s_ok = score[ok]
    thr = max(float(np.quantile(s_ok, quantile)), min_score)
    idx = np.flatnonzero(ok & (score >= thr))
    idx = _voxel_nms(xyz, score, idx, voxel)
    if len(idx) > cap:
        idx = idx[np.argsort(-score[idx], kind="stable")[:cap]]
    return np.sort(idx), thr

@dataclass
class FeatureSet:
    corner_idx: np.ndarray
    planar_idx: np.ndarray
    corner_score: np.ndarray          # 每点（全量长度），未入选处为 0
    planar_score: np.ndarray
    weights: np.ndarray               # 语义权重
    desc: dict                        # 形状描述子
    thresholds: dict
    stats: dict

def extract_features(xyz: np.ndarray, nbr: np.ndarray, pw, cfg: FeatCfg,
                     nbr_k: int | None = None) -> FeatureSet:
    """``pw`` 是 :class:`PointWeights`。"""
    from .descriptor import corner_planar_scores, weighted_local_pca

    k = int(nbr_k or cfg.k_feature)
    d = weighted_local_pca(xyz, nbr, pw.w, k=k)
    corner, planar = corner_planar_scores(d)
    # 语义加权：得分 × 静态置信度（硬禁止点 w=0，得分也就为 0）；
    # 邻域可信度不足（有效权质量太小）的点直接排除。
    ok = d["reliable"].astype(np.float64)
    c_sem = corner * pw.w * ok
    p_sem = planar * pw.w * ok

    ci, c_thr = _pick(xyz, c_sem, pw.w, cfg, cfg.corner_quantile,
                      cfg.corner_min_score, cfg.corner_voxel, cfg.max_corners)
    pi, p_thr = _pick(xyz, p_sem, pw.w, cfg, cfg.planar_quantile,
                      cfg.planar_min_score, cfg.planar_voxel, cfg.max_planars)

    stats = dict(
        n_corner=int(len(ci)), n_planar=int(len(pi)),
        corner_thr=float(c_thr) if np.isfinite(c_thr) else None,
        planar_thr=float(p_thr) if np.isfinite(p_thr) else None,
        corner_score_mean=float(c_sem[ci].mean()) if len(ci) else 0.0,
        planar_score_mean=float(p_sem[pi].mean()) if len(pi) else 0.0,
        corner_w_mean=float(pw.w[ci].mean()) if len(ci) else 0.0,
        planar_w_mean=float(pw.w[pi].mean()) if len(pi) else 0.0,
        n_reliable=int(d["reliable"].sum()),
    )
    return FeatureSet(corner_idx=ci, planar_idx=pi, corner_score=c_sem,
                      planar_score=p_sem, weights=pw.w, desc=d,
                      thresholds=dict(corner=c_thr, planar=p_thr), stats=stats)