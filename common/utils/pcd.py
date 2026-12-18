"""点云几何：PCA 帧、形状量、有向包围盒、半径离群剔除。

输入：
  - `(N,3)` 点（可带权重）
输出：
  - `pca_frame()` 返回**降序**特征值与法向（`V[:,2]` 是最小特征向量）
  - `shape_features()`、`oriented_box()`、`radius_outlier_mask()`
可调参数：
  - `k` 6（离群剔除近邻）、`std_ratio` 2.5（距离阈值倍数）
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12

def covariance(points: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if weights is None:
        return np.cov(p, rowvar=False, bias=True)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    w = w / (w.sum() + _EPS)
    c = (p * w).sum(0)
    d = p - c
    return (d * w).T @ d

def pca(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """主成分分析，返回 ``(centroid, eigvals_desc[3])``；eigvec 见 :func:`pca_frame`。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c = p.mean(0) if len(p) else np.zeros(3)
    if len(p) < 2:
        return c, np.zeros(3)
    C = np.cov(p, rowvar=False, bias=True)
    w = np.linalg.eigvalsh(C)[::-1]
    return c, np.clip(w, 0.0, None)

def pca_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(centroid, eigvals_desc, eigvecs)``，eigvecs 列向量按特征值降序。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c = p.mean(0) if len(p) else np.zeros(3)
    if len(p) < 3:
        return c, np.zeros(3), np.eye(3)
    C = np.cov(p, rowvar=False, bias=True)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    return c, np.clip(w[idx], 0.0, None), V[:, idx]

def shape_features(points: np.ndarray) -> dict:
    """一簇点的几何描述子（与项目既有 31 列特征口径一致）。

    ``linearity=l1-l2/l1``、``planarity=(l2-l3)/l1``、``scattering=l3/l1``，
    ``normal`` 取最小特征值方向。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n = len(p)
    if n == 0:
        return dict(n=0, centroid=np.zeros(3), normal=np.array([0.0, 0.0, 1.0]),
                    eigvals=np.zeros(3), linearity=0.0, planarity=0.0, scattering=0.0,
                    curvature=1.0, bbox_min=np.zeros(3), bbox_max=np.zeros(3),
                    dx=0.0, dy=0.0, dz=0.0, diag=0.0)
    c, w, V = pca_frame(p)
    l1, l2, l3 = (float(w[0]), float(w[1]), float(w[2])) if n >= 3 else (0.0, 0.0, 0.0)
    s = l1 + l2 + l3
    normal = V[:, 2] if n >= 3 else np.array([0.0, 0.0, 1.0])
    if normal[2] < 0:
        normal = -normal
    bmin, bmax = p.min(0), p.max(0)
    ext = bmax - bmin
    return dict(
        n=n,
        centroid=c,
        normal=normal,
        eigvals=w,
        linearity=(l1 - l2) / (l1 + _EPS),
        planarity=(l2 - l3) / (l1 + _EPS),
        scattering=l3 / (l1 + _EPS),
        curvature=l3 / (s + _EPS),
        bbox_min=bmin,
        bbox_max=bmax,
        dx=float(ext[0]), dy=float(ext[1]), dz=float(ext[2]),
        diag=float(np.linalg.norm(ext)),
    )

def oriented_box(points: np.ndarray, up: np.ndarray | None = None) -> dict:
    """水平面内 PCA 的 OBB（z 轴固定向上），返回中心/轴向/尺寸/偏航角。

    论文式(6)的 10 维边界框参数需要 ``(cx, cy, cz, dx, dy, dz, yaw)``。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return dict(center=np.zeros(3), axes=np.eye(3), size=np.zeros(3), yaw=0.0)
    xy = p[:, :2]
    c_xy = xy.mean(0)
    if len(p) >= 3:
        C = np.cov(xy, rowvar=False, bias=True)
        w, V = np.linalg.eigh(C)
        u = V[:, np.argmax(w)]
    else:
        u = np.array([1.0, 0.0])
    u = u / (np.linalg.norm(u) + _EPS)
    v = np.array([-u[1], u[0]])
    proj = np.stack([xy @ u, xy @ v], axis=1)
    lo, hi = proj.min(0), proj.max(0)
    size_xy = hi - lo
    center_xy = c_xy + u * (lo[0] + hi[0]) / 2.0 + v * (lo[1] + hi[1]) / 2.0
    zmin, zmax = float(p[:, 2].min()), float(p[:, 2].max())
    center = np.array([center_xy[0], center_xy[1], (zmin + zmax) / 2.0])
    axes = np.stack([np.array([u[0], u[1], 0.0]),
                     np.array([v[0], v[1], 0.0]),
                     np.array([0.0, 0.0, 1.0])], axis=1)
    return dict(
        center=center,
        axes=axes,
        size=np.array([size_xy[0], size_xy[1], zmax - zmin]),
        yaw=float(np.arctan2(u[1], u[0])),
        span=float(max(size_xy)),
        extent=np.array([size_xy[0], size_xy[1], zmax - zmin]),
    )

def voxel_downsample(points: np.ndarray, voxel: float,
                     extra: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """体素降采样（每格取质心），返回 ``(points, extra, inverse_index)``。"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return p, extra, np.zeros(0, np.int64)
    cells = np.floor(p / voxel).astype(np.int64)
    key = (cells[:, 0] * 73856093) ^ (cells[:, 1] * 19349663) ^ (cells[:, 2] * 83492791)
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    n = len(counts)
    out = np.zeros((n, 3))
    cnt = counts.astype(np.float64).reshape(-1, 1)
    np.add.at(out, inv, p)
    out /= cnt
    new_extra = None
    if extra is not None:
        e = np.asarray(extra, dtype=np.float64)
        if e.ndim == 1:
            e = e.reshape(-1, 1)
        acc = np.zeros((n, e.shape[1]))
        np.add.at(acc, inv, e)
        new_extra = acc / cnt
    return out, new_extra, inv

def radius_outlier_mask(points: np.ndarray, k: int = 6, std_ratio: float = 2.5,
                        resolution: float = 1.5) -> np.ndarray:
    """统计滤波：到 k 近邻的平均距离超过 ``mean + std_ratio*std`` 视为离群。"""
    from .knn import GridNN

    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) <= k:
        return np.ones(len(p), dtype=bool)
    idx, d2 = GridNN(p, resolution).query_knn(p, k + 1)
    d = np.sqrt(np.where(idx >= 0, d2, np.nan))
    d = np.sort(np.where(np.isnan(d), np.inf, d), axis=1)[:, 1:min(k + 1, d.shape[1])]
    mean_d = np.where(np.isfinite(d), d, 0.0).mean(1)
    mu, sd = mean_d.mean(), mean_d.std()
    return mean_d <= mu + std_ratio * sd