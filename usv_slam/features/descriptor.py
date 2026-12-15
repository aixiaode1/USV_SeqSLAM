"""语义加权局部 PCA：法向/曲率/面性/线性/散射，以及角点与面点得分。

输入：
  - `xyz`、kNN `nbr`、逐点语义权重 `w`
输出：
  - `dict(lam, normal, curvature, planarity, linearity, scattering, w_sum, reliable)`
  - `corner_planar_scores()` 返回 (角得分, 面得分)
可调参数：
  - `k` 20（邻域点数）；`scatter_ref` 0.25（非散乱门尺度）
  - 可靠性门 `Σw < max(6, 0.4k)` → 该点不可用
  - 面性 = `1−λ0/λ1`（不用 `(λ1−λ0)/λ2`，原因见 docs/特征提取说明.md §4）
"""

from __future__ import annotations

import numpy as np

def weighted_local_pca(xyz: np.ndarray, nbr: np.ndarray, w: np.ndarray,
                       k: int = 10) -> dict:
    """加权局部 PCA。

    协方差按邻居的语义权重加权：``C = Σ w_j (p_j−μ)(p_j−μ)ᵀ / Σ w_j``，
    于是**水面/植被/动态点的邻居不参与**法向与曲率的估计 —— 岸壁的法向不会被
    贴在水面的碎波点拉歪。

    返回 ``lam``（升序特征值）、``normal``、``curvature``、``planarity``、
    ``linearity``、``scattering``、``w_sum``（有效权质量和）、``reliable``。
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    N = len(xyz)
    if N == 0:
        z = np.zeros(0)
        return dict(lam=np.zeros((0, 3)), normal=np.zeros((0, 3)), curvature=z,
                    planarity=z, linearity=z, scattering=z, w_sum=z,
                    reliable=np.zeros(0, dtype=bool))

    k = int(min(max(k, 3), nbr.shape[1]))
    nb = nbr[:, :k]
    valid = nb >= 0
    nb_s = np.where(valid, nb, 0)
    W = np.where(valid, w[nb_s], 0.0)
    sw = W.sum(1)

    X = xyz[nb_s]
    # 有效权质量太小（邻域几乎全是被禁止的点）→ 这个点的形状**不可信**。
    # 注意：这里绝不能"退回等权"—— 那等于把水面点又请回来污染法向。
    bad = sw < max(6.0, 0.4 * k)
    sw_safe = np.maximum(sw, 1e-6)

    mean = np.einsum("nk,nkd->nd", W, X) / sw_safe[:, None]
    Xc = X - mean[:, None, :]
    C = np.einsum("nk,nki,nkj->nij", W, Xc, Xc) / sw_safe[:, None, None]
    lam, V = np.linalg.eigh(C)
    lam = np.clip(lam, 0.0, None)
    nrm = V[:, :, 0]
    flip = nrm[:, 2] < 0
    nrm[flip] = -nrm[flip]

    l0, l1, l2 = lam[:, 0], lam[:, 1], lam[:, 2]
    tot = l0 + l1 + l2 + 1e-12
    if np.any(bad):
        # 不可信点：形状量全部清零，后续打分自然为 0
        for arr in (l0, l1, l2):
            arr[bad] = 0.0
    return dict(
        lam=lam,
        normal=nrm,
        curvature=l0 / tot,
        # 面性用 1−λ0/λ1：kNN 邻域在平面上本来就是"扁圆"的（λ1/λ2 只有 ~0.45），
        # 用 (λ1−λ0)/λ2 会把平面算成 0.45，和折角分不开；1−λ0/λ1 对平面是 0.99、
        # 对"两面相交的折边"是 0.4~0.6、对噪声团是 0 —— 判别力强得多。
        planarity=1.0 - l0 / (l1 + 1e-12),
        linearity=(l2 - l1) / (l2 + 1e-12),
        scattering=l0 / (l2 + 1e-12),
        w_sum=sw,
        reliable=~bad,
    )

def corner_planar_scores(d: dict, scatter_ref: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """把形状量换成两类特征得分（都在 [0,1]）。

    - **角/边缘**：非平面性 × 线性度。直棱（两条面相交的边）面性≈0、线性度高 → 高分；
      纯粹的两面交界处（三个方向都有延展）线性度低一点，但非平面性接近 1，仍然入选。
    - **平面**：面性（λ1≈λ2≫λ0）→ 高分；边缘与散乱点得分低。
    - 两者都乘一个**非散乱门** ``1−min(1, 散射/0.25)``，压掉水草那种"哪儿都不是"的点。

    注意：这里的"角"包含论文里说的曲率角点与棱线，SLAM 前端用它做点到线约束。
    """
    planarity = np.clip(d["planarity"], 0.0, 1.0)
    linearity = np.clip(d["linearity"], 0.0, 1.0)
    scatter = np.clip(d["scattering"], 0.0, None)
    gate = 1.0 - np.clip(scatter / scatter_ref, 0.0, 1.0)
    corner = (1.0 - planarity) * (0.5 + 0.5 * linearity) * gate
    planar = planarity * gate
    return corner, planar