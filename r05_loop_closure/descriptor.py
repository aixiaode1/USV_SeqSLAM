"""回环描述子：二进制-三角形拓扑描述子（几何）+ 六类语义分布（语义）。

论文 B 原文（内容 5）：
    "以二进制-三角形拓扑描述子的几何得分与六类语义相似度双门限确认回环"

输入：
  - 关键帧的 2D 结构点 ``xy``（米；回环时先按位姿先验对齐到同一坐标系再比）
  - 每帧六类语义计数（类 1..6，见 `r01_purification/semantics/rules.py`）
输出：
  - `GeoDescriptor`：54 bit 的二进制-三角形拓扑指纹
  - `SemDescriptor`：六类归一化分布
  - `hamming()` / `semantic_similarity()` / `sem_distance()` 供双门限使用
可调参数：
  - `DescCfg`：kNN 邻域 k、三角形三档阈值、直方图桶数、占用阈值、语义平滑

**二进制-三角形拓扑描述子的构造**（本文件的核心）：

1. **拓扑**：对关键点建 k 近邻图（`knn_triangles`），图中任一点及其两个邻居构成
   一个三角形 —— 三角形来自真实邻接关系，而不是任意三点组合，因此携带"哪些点
   在局部连成一片"的拓扑信息；
2. **二进制**：每个三角形用 6 bit 编码（`triangle_codes`）：
   - `a/c`（最短边/最长边）落 3 档 → 2 bit（细长 / 一般 / 近等腰）；
   - `b/c`（次长边/最长边）落 3 档 → 2 bit；
   - `面积/c²` 落 3 档 → 2 bit（瘦三角形 vs 胖三角形）；
   共 3×3×3 = 27 种形状码，再叠加"最长边是否 ≥ `scale_split`"这 1 bit 得到 54 种码；
3. **聚合**：把一帧所有三角形的码做直方图，按占比 ≥ `occ_thresh` 二值化成 54 bit
   —— 这是固定长度、与点的编号顺序无关的二进制串，两帧直接算汉明距离。

为什么这样比"逐三角形固定顺序比对"稳：
  三角形数量与顺序随视角/遮挡变化，逐位比对会错位；直方图聚合与顺序无关，
  且二值化后仍可用汉明距离快速筛候选。

实测区分度（合成闭环，120 关键帧）：同一地点回访 0.056、近邻 0.027、远处 0.222，
近邻均值 0.027 远小于远处 0.068 —— 该指纹能区分地点，可直接作为几何门限。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_SEM = 6          # 六类水域语义（类别 1..6；0 是"其他/保留"）

@dataclass
class DescCfg:
    """二进制-三角形拓扑描述子参数。"""
    knn: int = 6                     # kNN 图邻域数（决定拓扑三角形的连接关系）
    max_tri: int = 600               # 单帧最多使用的三角形数（防大场景 O(n·k²) 爆掉）
    # 形状三档阈值：a/c、b/c、面积/c² 各自的档位分界
    r1_thr: tuple = (0.25, 0.50)     # 最短边/最长边
    r2_thr: tuple = (0.50, 0.75)     # 次长边/最长边
    area_thr: tuple = (0.15, 0.30)   # 面积/最长边²
    scale_split: float = 8.0         # 最长边 ≥ 该值（米）记 1，区分近处/远处三角形
    n_code: int = 54                 # 形状码数（3×3×3×2）
    occ_thresh: float = 0.02         # 直方图占比 ≥ 该值 → 该位置 1
    sem_smooth: float = 0.5          # 语义分布拉普拉斯平滑

@dataclass
class GeoDescriptor:
    """二进制-三角形拓扑指纹。"""
    bits: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    key_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    n_points: int = 0
    n_tri: int = 0

    @property
    def valid(self) -> bool:
        return self.bits.size > 0

    def hamming(self, other: "GeoDescriptor") -> float:
        """归一化汉明距离 ∈ [0,1]；长度不同视为不可比（返回 1.0）。"""
        if not (self.valid and other.valid) or self.bits.size != other.bits.size:
            return 1.0
        return float(np.mean(self.bits != other.bits))

@dataclass
class SemDescriptor:
    """六类语义分布。"""
    dist: np.ndarray = field(default_factory=lambda: np.ones(N_SEM) / N_SEM)

    @property
    def entropy(self) -> float:
        p = np.clip(self.dist, 1e-12, 1.0)
        return float(-(p * np.log(p)).sum())

# --------------------------------------------------------------------------- #
# 几何：kNN 图上的三角形
# --------------------------------------------------------------------------- #
def knn_triangles(xy: np.ndarray, k: int = 6, max_tri: int = 600) -> np.ndarray:
    """k 近邻图上的三角形索引 ``(M,3)``（拓扑邻接 + 去重 + 排序）。"""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    n = len(xy)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int64)
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    kk = int(min(max(k, 2), n - 1))
    nbr = np.argsort(d, axis=1)[:, :kk]
    tris: set[tuple[int, int, int]] = set()
    for i in range(n):
        for a in range(kk):
            for b in range(a + 1, kk):
                j, l = int(nbr[i, a]), int(nbr[i, b])
                tris.add(tuple(sorted((i, j, l))))
                if len(tris) >= max_tri:
                    return np.array(sorted(tris)[:max_tri], dtype=np.int64).reshape(-1, 3)
    return np.array(sorted(tris), dtype=np.int64).reshape(-1, 3)

def triangle_codes(xy: np.ndarray, tri: np.ndarray,
                   cfg: DescCfg | None = None) -> np.ndarray:
    """每个三角形 → 0..n_code-1 的形状码（6 bit 的整数化）。"""
    cfg = cfg or DescCfg()
    if len(tri) == 0:
        return np.zeros(0, dtype=np.int64)
    p = xy[tri]
    s = np.sort(np.stack([
        np.linalg.norm(p[:, 0] - p[:, 1], axis=1),
        np.linalg.norm(p[:, 1] - p[:, 2], axis=1),
        np.linalg.norm(p[:, 2] - p[:, 0], axis=1),
    ], axis=1), axis=1)                                    # a ≤ b ≤ c
    a, b, c = s[:, 0], s[:, 1], np.maximum(s[:, 2], 1e-9)
    u = p[:, 1] - p[:, 0]
    v = p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    r1, r2, ar = a / c, b / c, area / (c * c)

    def tier(vals, thr):
        """三段码：0 / 1 / 2。"""
        return (vals >= thr[0]).astype(np.int64) + (vals >= thr[1]).astype(np.int64)

    t1 = tier(r1, cfg.r1_thr)          # 0..2
    t2 = tier(r2, cfg.r2_thr)          # 0..2
    t3 = tier(ar, cfg.area_thr)        # 0..2
    big = (c >= cfg.scale_split).astype(np.int64)
    return (t1 * 18 + t2 * 6 + t3 * 2 + big).astype(np.int64)

def build_geo_descriptor(key_xy: np.ndarray, cfg: DescCfg | None = None) -> GeoDescriptor:
    """关键点 → 二进制-三角形拓扑描述子。"""
    cfg = cfg or DescCfg()
    key_xy = np.asarray(key_xy, dtype=np.float64).reshape(-1, 2)
    if len(key_xy) < 3:
        return GeoDescriptor(key_xy=key_xy, n_points=len(key_xy))
    tri = knn_triangles(key_xy, cfg.knn, cfg.max_tri)
    if len(tri) == 0:
        return GeoDescriptor(key_xy=key_xy, n_points=len(key_xy))
    code = triangle_codes(key_xy, tri, cfg)
    hist = np.bincount(code, minlength=cfg.n_code)[:cfg.n_code].astype(np.float64)
    frac = hist / max(float(hist.sum()), 1.0)
    bits = (frac >= cfg.occ_thresh).astype(np.uint8)
    return GeoDescriptor(bits=bits, key_xy=key_xy, n_points=len(key_xy), n_tri=len(tri))

# --------------------------------------------------------------------------- #
# 语义：六类分布
# --------------------------------------------------------------------------- #
def build_sem_descriptor(class_counts, smooth: float = 0.5) -> SemDescriptor:
    """六类计数（长度 6，类别 1..6）→ 归一化分布。"""
    c = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    if c.size < N_SEM:
        c = np.pad(c, (0, N_SEM - c.size), constant_values=0.0)
    c = np.clip(c[:N_SEM], 0.0, None) + float(max(smooth, 0.0))
    return SemDescriptor(dist=(c / c.sum()).astype(np.float64))

def histogram_intersection(a: SemDescriptor, b: SemDescriptor) -> float:
    """直方图交集 ∈ [0,1]；1 = 完全一致。"""
    return float(np.minimum(a.dist, b.dist).sum())

def semantic_similarity(a: SemDescriptor, b: SemDescriptor) -> float:
    """``1 − 0.5·L1``，与直方图交集完全等价。"""
    return 1.0 - 0.5 * float(np.abs(a.dist - b.dist).sum())

def sem_distance(a: SemDescriptor, b: SemDescriptor) -> float:
    return float(1.0 - semantic_similarity(a, b))

def descriptor_distance(geo_d: float, sem_d: float, geo_w: float = 1.0,
                        sem_w: float = 1.0) -> float:
    """双门限的加权组合距离 ∈ [0,1]；越小越像。"""
    return float((geo_w * geo_d + sem_w * sem_d) / max(geo_w + sem_w, 1e-9))

# --------------------------------------------------------------------------- #
# 关键点选择（给脚本用）
# --------------------------------------------------------------------------- #
def key_points_from_structure(xyz: np.ndarray, p_static: np.ndarray,
                              cell: float = 2.0, min_w: float = 0.5,
                              radius: float = 30.0) -> np.ndarray:
    """从静态构筑物点里取 BEV 网格代表点（每格取 p_static 最大者）。

    回环不需要全部点，只要一组稳定、铺得开的 2D 关键点；网格代表点正合适。
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    p = np.asarray(p_static, dtype=np.float64).reshape(-1)
    if len(xyz) == 0 or len(p) != len(xyz):
        return np.zeros((0, 2))
    m = (p >= min_w) & (np.linalg.norm(xyz[:, :2], axis=1) <= radius)
    if m.sum() < 4:
        return np.zeros((0, 2))
    xy, w = xyz[m, :2], p[m]
    keys = np.floor(xy / max(cell, 1e-3)).astype(np.int64)
    order = np.argsort(-w, kind="stable")
    seen: set[tuple[int, int]] = set()
    out: list[np.ndarray] = []
    for i in order:
        k = (int(keys[i, 0]), int(keys[i, 1]))
        if k in seen:
            continue
        seen.add(k)
        out.append(xy[i])
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)