"""生成 13 维点先验：距离/反射率/相对水面高度/法向/曲率/面性/线性/散射/深度对比/方位。

输入：
  - `(N,3)` 点、`(N,)` 反射率、`water_z`、kNN（`nbr`,`nbr_d2`）
输出：
  - `(N,13)` 先验矩阵 + `PRIOR_NAMES`
可调参数：
  - `k_normal` 10（法向邻域）；`normal_res` 1.2 m（网格哈希分辨率）
  - `depth_contrast` 的 `radius` 1.2 m、`k` 8

这三样是跨模态融合的几何侧输入（"由去畸变点云生成深度、反射率与法向先验"）：
- **深度**：斜距 + 局部径向对比（深度不连续处即结构边缘；水面几乎没有稳定回波）；
- **反射率**：``power`` 稳健归一化（56300 端口是 u8 反射率，57000 是 float16 dB）；
- **法向**：kNN 平面拟合的最小特征值方向，衍生曲率 / 平面度 / 线性度 / 散射度。

一次 kNN 同时服务法向与深度对比，避免重复建索引。
"""

from __future__ import annotations

import numpy as np

from common.utils.knn import GridNN

def _normals_from_nbr(p: np.ndarray, idx: np.ndarray) -> dict:
    n = len(p)
    valid = idx >= 0
    nb = np.where(valid, idx, 0)
    X = p[nb]
    self_mask = nb != np.arange(n)[:, None]
    mask = (valid & self_mask).astype(np.float64)
    cnt = mask.sum(1)
    ok = cnt >= 3
    normal = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    curv = np.ones(n)
    lin = np.zeros(n)
    pla = np.zeros(n)
    sca = np.ones(n)
    if not np.any(ok):
        return dict(normal=normal, curvature=curv, linearity=lin, planarity=pla, scattering=sca)
    m3 = mask[..., None]
    mean = (X * m3).sum(1) / np.maximum(cnt, 1)[:, None]
    Xc = (X - mean[:, None, :]) * m3
    C = np.einsum("nki,nkj->nij", Xc, Xc) / np.maximum(cnt, 1)[:, None, None]
    w, V = np.linalg.eigh(C)                    # 特征值升序
    w = np.clip(w, 0.0, None)
    nrm = V[:, :, 0]
    flip = nrm[:, 2] < 0
    nrm[flip] = -nrm[flip]
    s = w.sum(1) + 1e-12
    normal[ok] = nrm[ok]
    curv[ok] = w[ok, 0] / s[ok]
    lin[ok] = (w[ok, 2] - w[ok, 1]) / (w[ok, 2] + 1e-12)
    pla[ok] = (w[ok, 1] - w[ok, 0]) / (w[ok, 2] + 1e-12)
    sca[ok] = w[ok, 0] / (w[ok, 2] + 1e-12)
    return dict(normal=normal, curvature=curv, linearity=lin, planarity=pla, scattering=sca)

def _depth_contrast_from_nbr(r: np.ndarray, idx: np.ndarray) -> np.ndarray:
    rn = np.where(idx >= 0, r[np.clip(idx, 0, len(r) - 1)], np.nan)
    med = np.nanmedian(rn, axis=1)
    med = np.where(np.isfinite(med), med, r)
    return np.abs(r - med) / np.maximum(r, 1e-6)

def normals(xyz: np.ndarray, k: int = 10, resolution: float = 1.2) -> dict:
    """kNN PCA 法向与形状描述子（一次 eigh 解 N 个 3x3 协方差）。"""
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(p) < 4:
        n = len(p)
        return dict(normal=np.tile(np.array([0.0, 0.0, 1.0]), (n, 1)),
                    curvature=np.ones(n), linearity=np.zeros(n),
                    planarity=np.zeros(n), scattering=np.ones(n))
    idx, _ = GridNN(p, resolution).query_knn(p, k + 1)
    return _normals_from_nbr(p, idx)

def depth_contrast(xyz: np.ndarray, radius: float = 1.2, k: int = 8) -> np.ndarray:
    """局部径向深度对比：``|r - median(r_nbr)| / r``，陡变处接近 1。"""
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    r = np.linalg.norm(p, axis=1)
    idx, _ = GridNN(p, radius).query_knn(p, k)
    return _depth_contrast_from_nbr(r, idx)

def reflectivity(power: np.ndarray) -> np.ndarray:
    """稳健归一化到 [0,1]（按 99 分位截断）。"""
    pw = np.asarray(power, dtype=np.float64).ravel()
    if len(pw) == 0:
        return pw
    hi = np.percentile(pw, 99.0)
    hi = hi if hi > 1e-6 else 1.0
    return np.clip(pw / hi, 0.0, 1.0)

def build_priors(xyz: np.ndarray, power: np.ndarray, water_z: float,
                 k_normal: int = 10, normal_res: float = 1.2,
                 t_rel: np.ndarray | None = None,
                 nbr: np.ndarray | None = None,
                 nbr_d2: np.ndarray | None = None) -> dict:
    """打包成"每点先验"字典，供 CPGNN 节点特征使用。

    ``nbr`` 可复用外部已建好的 kNN 索引（几何流水线里法向/深度/点图共用一次查询）。
    """
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    r = np.linalg.norm(p, axis=1)
    if len(p) >= 4:
        if nbr is None:
            idx, _ = GridNN(p, normal_res).query_knn(p, k_normal + 1)
        else:
            idx = nbr
        nr = _normals_from_nbr(p, idx)
        dc = _depth_contrast_from_nbr(r, idx)
    else:
        n = len(p)
        nr = dict(normal=np.tile(np.array([0.0, 0.0, 1.0]), (n, 1)),
                  curvature=np.ones(n), linearity=np.zeros(n),
                  planarity=np.zeros(n), scattering=np.ones(n))
        dc = np.zeros(n)
    refl = reflectivity(power)
    az = np.arctan2(p[:, 1], p[:, 0])
    prior = np.stack([
        np.clip(r / 50.0, 0, 2),
        refl,
        np.clip((p[:, 2] - water_z) / 10.0, -1, 3),
        nr["normal"][:, 0], nr["normal"][:, 1], nr["normal"][:, 2],
        nr["curvature"], nr["planarity"], nr["linearity"], nr["scattering"],
        np.clip(dc, 0, 1),
        np.sin(az), np.cos(az),
    ], axis=1)
    if t_rel is not None:
        prior = np.concatenate([prior, np.asarray(t_rel, float).reshape(-1, 1) / 0.1], axis=1)
    return dict(prior=prior.astype(np.float32), r=r, z_rel=p[:, 2] - water_z,
                normal=nr["normal"], curvature=nr["curvature"],
                planarity=nr["planarity"], linearity=nr["linearity"],
                scattering=nr["scattering"], depth_contrast=dc, reflectivity=refl)

PRIOR_NAMES = ["range", "reflectivity", "z_rel", "nx", "ny", "nz", "curvature",
               "planarity", "linearity", "scattering", "depth_contrast",
               "sin_az", "cos_az", "t_rel"]