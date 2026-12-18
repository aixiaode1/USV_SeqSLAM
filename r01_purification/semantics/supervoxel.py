"""1 m 超体素：把点云划成语义单元（聚类会跨几十米，不能当语义单元）。

输入（数组，不是文件）：
  - `xyz (N,3)`、13 维先验 `prior (N,13)`（第 1 列是反射率）、水面高度 `water_z`
  - `point_nbr` / `point_embed`（可选，点级图 / CPGNN 点嵌入）
输出（`SuperVoxels`）：
  - `node_xyz (M,3)`、`point2node (N,)`、`node_count (M,)`
  - `node_stats (M,20)`（列名见 `NODE_STAT_NAMES`）、`node_prior (M,13)`
  - `nbr (M,K)` 节点近邻、`edge (M,K,7)` 边特征（列名见 `EDGE_NAMES`）

可调参数见文件顶部的 `SV_*` 常量（函数默认值取自那里）。

为什么不是"一簇一个标签"：河道场景里岸壁、桥台、码头前沿在点云上连成一片
（单簇可达 5000 点、跨 50 m），一簇一标签会把水面和桥糊成同一个类别。
超体素把节点粒度压到 1 m，语义图注意力的节点就是它，点级标签由节点回填，
既保留了图结构上下文，又不会互相污染。
"""

from __future__ import annotations

from dataclasses import dataclass

# ============================ 可调参数（只改这一段） ============================
SV_CELL = 1.0            # 超体素边长（米）= 语义节点粒度
SV_MIN_POINTS = 5        # 节点最少点数
SV_K_NODE = 8            # 节点 kNN 邻居数（GAT 的消息传递宽度）
SV_NBR_RES = 2.5         # 节点近邻索引的格子边长（米）
SV_HOLLOW_DZ = (-3, -1)  # 判"悬空"时往下看哪几层
SV_HOLLOW_XY = 1         # 判"悬空"时水平看几格
SV_HOLLOW_RATIO = 27.0   # 悬空度归一化分母（3×3×3）
# ==============================================================================

import numpy as np

from common.utils.knn import GridNN

@dataclass
class SuperVoxels:
    point2node: np.ndarray          # (N,) 每点所属节点
    node_xyz: np.ndarray            # (M,3) 节点质心
    node_prior: np.ndarray          # (M,13) 节点内点先验均值
    node_stats: np.ndarray          # (M,S) 形状/上下文统计
    node_count: np.ndarray          # (M,)
    nbr: np.ndarray                 # (M,K) 节点级近邻
    edge: np.ndarray                # (M,K,de) 边特征

    def __len__(self) -> int:
        return len(self.node_xyz)

NODE_STAT_NAMES = [
    "log_n", "dx", "dy", "dz", "diag", "nx", "ny", "nz",
    "planarity", "linearity", "curvature", "scattering",
    "zrel_mean", "zrel_min", "zrel_max", "r_med",
    "reflect_mean", "reflect_std", "hollow_below", "density",
]

EDGE_NAMES = ["dx", "dy", "dz", "dist", "dzrel", "dn", "dplanar"]

def _hash(cells: np.ndarray) -> np.ndarray:
    off = 1 << 20
    return (((cells[:, 0] + off) * 73856093)
            ^ ((cells[:, 1] + off) * 19349663)
            ^ ((cells[:, 2] + off) * 83492791))

def build_supervoxels(xyz: np.ndarray, prior: np.ndarray, water_z: float,
                      cell: float = SV_CELL, min_points: int = SV_MIN_POINTS,
                      k_node: int = SV_K_NODE, point_nbr: np.ndarray | None = None,
                      point_embed: np.ndarray | None = None) -> SuperVoxels:
    """切超体素并算节点特征 / 节点图。

    ``point_embed`` 给了就用它（CPGNN 的点嵌入）替代原始先验做节点聚合，
    这样点级图消息传递的结果能进到语义节点里。
    """
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = len(p)
    if n == 0:
        z = np.zeros((0, 3))
        return SuperVoxels(np.zeros(0, np.int64), z, np.zeros((0, 13)),
                           np.zeros((0, len(NODE_STAT_NAMES))), np.zeros(0, np.int64),
                           np.zeros((0, k_node), np.int64), np.zeros((0, k_node, len(EDGE_NAMES))))

    cells = np.floor(p / cell).astype(np.int64)
    key = _hash(cells)
    uniq, inv = np.unique(key, return_inverse=True)
    M = len(uniq)

    # --- 节点质心与点数 ---
    cnt = np.bincount(inv, minlength=M).astype(np.float64)
    node_xyz = np.zeros((M, 3))
    for d in range(3):
        node_xyz[:, d] = np.bincount(inv, weights=p[:, d], minlength=M) / np.maximum(cnt, 1)

    # --- 先验/形状聚合 ---
    feat_src = prior if point_embed is None else point_embed
    feat_src = np.asarray(feat_src, dtype=np.float64)
    node_prior = np.zeros((M, feat_src.shape[1]))
    for d in range(feat_src.shape[1]):
        node_prior[:, d] = np.bincount(inv, weights=feat_src[:, d], minlength=M) / np.maximum(cnt, 1)

    # --- 每节点的形状统计（按节点排序后 reduceat 批量聚合，避免逐节点循环）---
    stats = np.zeros((M, len(NODE_STAT_NAMES)))
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    _vals, starts = np.unique(inv_s, return_index=True)   # starts = 每段起点
    starts = np.asarray(starts, dtype=np.int64)
    p_sorted = p[order]
    sum_p = np.add.reduceat(p_sorted, starts, axis=0)
    min_p = np.minimum.reduceat(p_sorted, starts, axis=0)
    max_p = np.maximum.reduceat(p_sorted, starts, axis=0)
    mean_p = sum_p / np.maximum(cnt, 1)[:, None]
    ext = max_p - min_p
    prod = np.einsum("ni,nj->nij", p_sorted, p_sorted)
    sum_prod = np.add.reduceat(prod, starts, axis=0)
    C = sum_prod / np.maximum(cnt, 1)[:, None, None] - np.einsum("ni,nj->nij", mean_p, mean_p)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, 0.0, None)
    nrm = V[:, :, 0]
    flip = nrm[:, 2] < 0
    nrm[flip] = -nrm[flip]
    tot = w.sum(1) + 1e-12
    z_rel_pts = p_sorted[:, 2] - water_z
    zmin = np.minimum.reduceat(z_rel_pts, starts)
    zmax = np.maximum.reduceat(z_rel_pts, starts)
    zsum = np.add.reduceat(z_rel_pts, starts)
    reflect_pts = (prior[:, 1] if point_embed is None else np.zeros(n))[order]
    refl_sum = np.add.reduceat(reflect_pts, starts)
    refl_sq = np.add.reduceat(reflect_pts ** 2, starts)
    refl_mean = refl_sum / np.maximum(cnt, 1)
    refl_std = np.sqrt(np.clip(refl_sq / np.maximum(cnt, 1) - refl_mean ** 2, 0.0, None))
    r_med = np.linalg.norm(mean_p, axis=1)
    stats[:, 0] = np.log1p(cnt)
    stats[:, 1:4] = ext
    stats[:, 4] = np.linalg.norm(ext, axis=1)
    stats[:, 5:8] = nrm
    stats[:, 8] = (w[:, 1] - w[:, 0]) / (w[:, 2] + 1e-12)
    stats[:, 9] = (w[:, 2] - w[:, 1]) / (w[:, 2] + 1e-12)
    stats[:, 10] = w[:, 0] / tot
    stats[:, 11] = w[:, 0] / (w[:, 2] + 1e-12)
    stats[:, 12] = zsum / np.maximum(cnt, 1)
    stats[:, 13] = zmin
    stats[:, 14] = zmax
    stats[:, 15] = r_med
    stats[:, 16] = refl_mean
    stats[:, 17] = refl_std
    stats[:, 19] = cnt / cell ** 3

    # --- 节点法向/形状：优先用**点级**估计做加权平均 ---
    # 1 m 体素里往往只有 1~3 个点（实测中位 2 点），节点内协方差的法向是退化的：
    # 两个点只能定一条直线，法向方向是任意的。点级 kNN 有 k=10 个邻居，可靠得多。
    if prior is not None and np.asarray(prior).ndim == 2 and np.asarray(prior).shape[1] >= 10:
        pw = np.asarray(prior, dtype=np.float64)
        m_n = np.zeros((M, 3))
        for d in range(3):
            m_n[:, d] = np.bincount(inv, weights=pw[:, 3 + d], minlength=M) / np.maximum(cnt, 1)
        ln = np.linalg.norm(m_n, axis=1)
        ok = ln > 1e-3
        m_n[ok] /= ln[ok][:, None]
        m_n[~ok] = (0.0, 0.0, 1.0)
        flip_n = m_n[:, 2] < 0
        m_n[flip_n] = -m_n[flip_n]
        stats[:, 5:8] = m_n
        for name, col in (("planarity", 7), ("linearity", 8),
                          ("scattering", 9), ("curvature", 6)):
            stats[:, NODE_STAT_NAMES.index(name)] = (
                np.bincount(inv, weights=pw[:, col], minlength=M) / np.maximum(cnt, 1))

    # --- 悬空判定：本节点正下方（±1 格、低 1~3 层）是否有别的回波 ---
    cell_of_node = np.floor(node_xyz / cell).astype(np.int64)
    below = np.zeros(M, dtype=np.float64)
    for ddx in range(-SV_HOLLOW_XY, SV_HOLLOW_XY + 1):
        for ddy in range(-SV_HOLLOW_XY, SV_HOLLOW_XY + 1):
            for ddz in range(SV_HOLLOW_DZ[0], SV_HOLLOW_DZ[1] + 1):
                k = _hash(cell_of_node + np.array([ddx, ddy, ddz], dtype=np.int64))
                pos = np.clip(np.searchsorted(uniq, k), 0, len(uniq) - 1)
                below += (uniq[pos] == k)
    stats[:, NODE_STAT_NAMES.index("hollow_below")] = 1.0 - below / SV_HOLLOW_RATIO

    # --- 节点图 ---
    nbr, d2 = GridNN(node_xyz, SV_NBR_RES).query_knn(node_xyz, k_node + 1)
    nbr = nbr[:, 1:]
    nbr = np.where(nbr >= 0, nbr, -1)
    edge = np.zeros((M, nbr.shape[1], len(EDGE_NAMES)))
    nb = np.where(nbr >= 0, nbr, 0)
    rel = node_xyz[nb] - node_xyz[:, None, :]
    edge[:, :, :3] = rel
    edge[:, :, 3] = np.linalg.norm(rel, axis=2)
    zr = stats[:, NODE_STAT_NAMES.index("zrel_mean")]
    edge[:, :, 4] = zr[nb] - zr[:, None]
    edge[:, :, 5] = stats[nb, NODE_STAT_NAMES.index("nz")] - stats[:, NODE_STAT_NAMES.index("nz")][:, None]
    edge[:, :, 6] = stats[nb, NODE_STAT_NAMES.index("planarity")] - stats[:, NODE_STAT_NAMES.index("planarity")][:, None]

    return SuperVoxels(point2node=inv.astype(np.int64), node_xyz=node_xyz,
                       node_prior=node_prior, node_stats=stats,
                       node_count=cnt.astype(np.int64), nbr=nbr, edge=edge)

def node_centers(xyz: np.ndarray, point2node: np.ndarray, M: int) -> np.ndarray:
    p = np.asarray(xyz, dtype=np.float64)
    cnt = np.bincount(point2node, minlength=M).astype(np.float64)
    out = np.zeros((M, 3))
    for d in range(3):
        out[:, d] = np.bincount(point2node, weights=p[:, d], minlength=M) / np.maximum(cnt, 1)
    return out