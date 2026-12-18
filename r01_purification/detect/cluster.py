"""连通域 / DBSCAN / 体素聚类，以及簇级几何特征（SLAM 前端也会复用）。

输入：
  - `(N,3)` 点云可加 `(N,)` 标签
输出：
  - `labels`（每个点的簇号，-1=噪声）；`ClusterSet(features, clusters)`
可调参数：
  - `eps` 1.2 m、`min_samples` 8（DBSCAN）
  - `cell` 0.8 m、`min_points` 8/12（体素聚类与成簇下限）
  - `max_iter` 64（连通域迭代上限）

工程取舍：精确 DBSCAN 的 ε-邻域图在 6000 点/帧上有 16 万条边，Python 端并查集
要花 0.3 s/帧，跑 1500 帧不现实。这里用 **kNN 图近似 + 向量化连通分量**：
- 边 = 每点的 k 个近邻（限制在 ε 内），双向对称化；
- 连通分量用"最小标签传播 + 指针跳跃"，纯 numpy，~20 次迭代收敛；
- 点数少于 ``min_points`` 的分量判为噪声。

``dbscan(..., exact=True)`` 保留精确版本用于小样本对照。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.utils.knn import GridNN
from common.utils.pcd import oriented_box, shape_features

NOISE = -1

# --------------------------------------------------------------------------- #
def _components(n: int, qi: np.ndarray, pi: np.ndarray, max_iter: int = 64) -> np.ndarray:
    """无向图连通分量：最小标签传播 + 指针跳跃。"""
    lab = np.arange(n, dtype=np.int64)
    if len(qi) == 0:
        return lab
    for _ in range(max_iter):
        m = np.minimum(lab[qi], lab[pi])
        new = lab.copy()
        np.minimum.at(new, qi, m)
        np.minimum.at(new, pi, m)
        new = new[new]                      # 指针跳跃：一代顶多代
        if np.array_equal(new, lab):
            break
        lab = new
    return lab

def _exact_sets(points: np.ndarray, eps: float, min_samples: int, resolution: float | None):
    """精确 ε-邻域 DBSCAN（小样本对照用）。"""
    index = GridNN(points, resolution if resolution is not None else eps)
    qi, pi = index.query_radius(points, eps)
    counts = np.bincount(qi, minlength=len(points))
    core = counts >= min_samples
    keep = core[qi]
    return qi[keep], pi[keep], core

def dbscan(points: np.ndarray, eps: float = 1.2, min_samples: int = 8,
           resolution: float | None = None, k: int = 6, exact: bool = False) -> np.ndarray:
    """返回每点簇号（``-1`` 为噪声）。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    res = resolution if resolution is not None else eps

    if exact:
        qi, pi, core = _exact_sets(p, eps, min_samples, res)
        idx, d2 = None, None
    else:
        # k 必须大于 min_samples，否则"核心点"永远凑不够邻居数
        k_eff = max(int(k), int(min_samples) + 2)
        idx, d2 = GridNN(p, res).query_knn(p, k_eff + 1, max_r=eps)
        nb = np.where(idx >= 0, idx, -1)
        self_mask = nb != np.arange(n)[:, None]
        nb = np.where(self_mask & (nb >= 0), nb, -1)
        rows = np.repeat(np.arange(n), nb.shape[1])
        cols = nb.ravel()
        valid = cols >= 0
        qi = np.concatenate([rows[valid], cols[valid]])
        pi = np.concatenate([cols[valid], rows[valid]])
        core = (nb >= 0).sum(1) + 1 >= min_samples
        keep = core[qi] & core[pi]
        qi, pi = qi[keep], pi[keep]

    lab = _components(n, qi, pi)
    return _relabel_min_size(lab, min_samples)

def voxel_cluster(points: np.ndarray, cell: float = 0.8, min_points: int = 8) -> np.ndarray:
    """栅格连通聚类：占用栅格做 27 邻域连通，再按连通分量给点打簇号。

    等价于把 DBSCAN 的 ε-邻域图换成"栅格邻接图"——点数从 6000 降到 ~2000 个
    占用栅格，连通分量求解快一个数量级，且沿河岸的长条结构不会被切碎。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cells = np.floor(p / cell).astype(np.int64)
    key = _hash_keys(cells)
    uniq, inv = np.unique(key, return_inverse=True)
    # 每个占用栅格的代表坐标
    rep = np.zeros(len(uniq), dtype=np.int64)
    rep[inv] = np.arange(n)
    cell_xyz = cells[rep]
    # 27 邻域建边
    qi_list, pi_list = [], []
    for off in _OFFSETS:
        nk = _hash_keys(cell_xyz + off)
        pos = np.searchsorted(uniq, nk)
        pos = np.clip(pos, 0, len(uniq) - 1)
        hit = uniq[pos] == nk
        a = np.flatnonzero(hit)
        qi_list.append(a)
        pi_list.append(pos[hit])
    qi = np.concatenate(qi_list)
    pi = np.concatenate(pi_list)
    keep = qi != pi
    comp = _components(len(uniq), qi[keep], pi[keep])
    labels = comp[inv]
    return _relabel_min_size(labels, min_points)

def _hash_keys(cells: np.ndarray) -> np.ndarray:
    return ((cells[:, 0] + _OFF) * 73856093) ^ ((cells[:, 1] + _OFF) * 19349663) \
        ^ ((cells[:, 2] + _OFF) * 83492791)

_OFF = 1 << 20
_OFFSETS = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
                    dtype=np.int64)

def _relabel_min_size(labels: np.ndarray, min_points: int) -> np.ndarray:
    """去掉小分量（-> -1）并紧凑重编号。"""
    if len(labels) == 0:
        return labels
    u, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    good = cnt >= min_points
    remap = -np.ones(len(u), dtype=np.int64)
    remap[good] = np.arange(int(good.sum()))
    return remap[inv]

# --------------------------------------------------------------------------- #
@dataclass
class ClusterSet:
    labels: np.ndarray
    clusters: list[np.ndarray]          # 每簇的点索引
    features: list[dict]                # 每簇的几何描述

    def __len__(self) -> int:
        return len(self.clusters)

def cluster_features(points: np.ndarray, labels: np.ndarray, water_z: float,
                     min_points: int = 8) -> ClusterSet:
    """把簇级几何特征整理成规则/网络都能吃的字典列表。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    clusters: list[np.ndarray] = []
    feats: list[dict] = []
    ids = [c for c in np.unique(labels) if c != NOISE]
    for cid in ids:
        sel = np.flatnonzero(labels == cid)
        if len(sel) < min_points:
            continue
        cp = pts[sel]
        sh = shape_features(cp)
        ob = oriented_box(cp)
        z = cp[:, 2] - water_z
        u = ob["axes"][:, 0]
        v = ob["axes"][:, 1]
        pu = cp @ u
        pv = cp @ v
        span = float(pu.max() - pu.min())
        width = float(pv.max() - pv.min())
        thick = float(np.percentile(z, 90) - np.percentile(z, 10))
        feats.append(dict(
            cluster_id=int(cid),
            n=int(len(sel)),
            points_idx=sel,
            centroid=sh["centroid"],
            normal=sh["normal"],
            eigvals=sh["eigvals"],
            linearity=sh["linearity"],
            planarity=sh["planarity"],
            scattering=sh["scattering"],
            curvature=sh["curvature"],
            bbox_min=sh["bbox_min"], bbox_max=sh["bbox_max"],
            dx=sh["dx"], dy=sh["dy"], dz=sh["dz"], diag=sh["diag"],
            span=span, width=width, thick=thick,
            z_min=float(z.min()), z_max=float(z.max()),
            z_mean=float(z.mean()), z_median=float(np.median(z)),
            r_med=float(np.median(np.linalg.norm(cp, axis=1))),
            yaw=ob["yaw"],
            size=ob["size"], box_center=ob["center"], box_axes=ob["axes"],
        ))
        clusters.append(sel)
    return ClusterSet(labels=labels, clusters=clusters, features=feats)