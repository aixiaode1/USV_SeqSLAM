"""语义加权特征校验：硬禁止、加权 PCA 抗污染、角/面点定位。

输入：
  - 合成场景（竖墙 + 地面 + 水面碎波污染点）
输出：
  - 控制台各项 OK/FAIL 与 PASS；退出码 0/1
可调参数：
  - `hard_conf` 0.65、`other_weight` 0.3；`k_feature` 20；分位 0.90/0.60

三件事要用数值验证：
1. **硬禁止**：水面/植被/动态置信度超阈值的点权重必须为 0；
2. **加权 PCA 的抗污染能力**：岸壁上混入一片"水面点"（贴在水面、法向混乱），
   未加权时墙面法向被拉歪，加权后应保持接近真值；
3. **角点/面点定位**：两墙相交的棱线应被选成角点，平整墙面应被选成面点，
   零权重点一个都不能入选。

运行：python r02_features/tests/test_features.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r02_features.features.descriptor import corner_planar_scores, weighted_local_pca  # noqa: E402
from r02_features.features.select import FeatCfg, extract_features                     # noqa: E402
from r02_features.features.semantic_weight import (PointWeights, SemanticWeightCfg,    # noqa: E402
                                               point_weights)
from common.utils.knn import GridNN                                              # noqa: E402

class FakeSem:
    """只提供 point_weights 需要的最小接口。"""

    def __init__(self, labels, conf, logits=None):
        self.node_labels = labels
        self.node_conf = conf
        self.node_logits = logits
        self.point2node = np.arange(len(labels))
        self.point_labels = labels

def test_weights():
    # 节点: 0 岸壁(0.95) 1 水面(0.9) 2 植被(0.7) 3 桥墩(0.55) 4 其他(0.4)
    labels = np.array([2, 1, 5, 3, 0])
    conf = np.array([0.95, 0.90, 0.70, 0.55, 0.40])
    sem = FakeSem(labels, conf)
    pw = point_weights(sem, SemanticWeightCfg(hard_conf=0.65, other_weight=0.3))
    ok = True
    print("  [权重] ", np.round(pw.w, 3), " veto:", pw.veto)
    ok &= pw.w[0] > 0.9                      # 岸壁：几乎全权
    ok &= pw.w[1] == 0.0 and pw.veto[1]     # 水面 0.9 ≥ 0.65 → 0
    ok &= pw.w[2] == 0.0 and pw.veto[2]     # 植被 0.7 ≥ 0.65 → 0
    ok &= 0.6 < pw.w[3] < 0.75              # 桥墩 0.55 + 未知质量 0.45×0.3
    ok &= abs(pw.w[4] - 0.3) < 0.02         # 其他：0.4 是它自己，0.6 是未知，合计 1×0.3
    # 未达阈值的水面点不应被一刀切
    labels2 = np.array([1, 1])
    pw2 = point_weights(FakeSem(labels2, np.array([0.4, 0.8])))
    ok &= pw2.w[0] > 0.0 and pw2.w[1] == 0.0
    return bool(ok)

def make_scene(rng):
    """x=5 的竖墙 + z=0 的地面（两者在 x=5,z=0 相交成棱线）+ 一片"水面碎波"污染点。

    污染点是穿墙而过的一层水平薄片（z≈1.5）—— 物理上对应贴着岸壁的水面回波/飞溅，
    这些点的法向是竖直的，会把墙面法向拉歪。它们语义上是"水面"，权重应为 0。
    """
    n1, n2, n3 = 2600, 1800, 500
    wall = np.column_stack([np.full(n1, 5.0) + rng.normal(0, 0.01, n1),
                            rng.uniform(-4, 4, n1), rng.uniform(0, 3, n1)])
    floor = np.column_stack([rng.uniform(5.05, 12, n2), rng.uniform(-4, 4, n2),
                             np.zeros(n2) + rng.normal(0, 0.01, n2)])
    water = np.column_stack([rng.uniform(4.9, 5.1, n3), rng.uniform(-4, 4, n3),
                             rng.uniform(1.4, 1.6, n3)])
    p = np.vstack([wall, floor, water])
    w = np.concatenate([np.ones(n1 + n2), np.zeros(n3)])
    # 棱线邻域：x≈5 且 z≈0 的一圈点（墙面一侧和地面一侧都算）
    edge = (np.abs(p[:, 0] - 5.0) < 0.15) & (p[:, 2] < 0.15)
    return p, w, edge, n1, n2, n3

def test_pca_and_selection():
    rng = np.random.default_rng(0)
    p, w, edge, n1, n2, n3 = make_scene(rng)
    cfg = FeatCfg(k_feature=20, corner_quantile=0.90, planar_quantile=0.6,
                  min_weight=0.05)
    nbr, _ = GridNN(p, 0.4).query_knn(p, cfg.k_feature + 1)
    pw = PointWeights(w=w, p_static=w, p_forbid=1 - w, veto=w <= 0,
                      prob=np.zeros((len(p), 7)))
    fs = extract_features(p, nbr, pw, cfg)

    d_w = weighted_local_pca(p, nbr, w, k=cfg.k_feature)
    d_u = weighted_local_pca(p, nbr, np.ones_like(w), k=cfg.k_feature)
    # 墙面点（远离交线）的法向应接近 (1,0,0)
    # 只看被污染带（z≈1.5）附近的墙面点
    wall_ok = np.flatnonzero((p[:, 0] > 4.95) & (p[:, 0] < 5.05)
                             & (p[:, 2] > 1.3) & (p[:, 2] < 1.7))
    ang_w = np.degrees(np.arccos(np.clip(np.abs(d_w["normal"][wall_ok] @ np.array([1.0, 0, 0])), 0, 1)))
    ang_u = np.degrees(np.arccos(np.clip(np.abs(d_u["normal"][wall_ok] @ np.array([1.0, 0, 0])), 0, 1)))
    print(f"  [PCA] 墙面法向偏差：加权 {np.median(ang_w):.2f}°  未加权 {np.median(ang_u):.2f}°")

    ci, pi = fs.corner_idx, fs.planar_idx
    top = np.argsort(-fs.corner_score)[:30]
    print(f"  [筛选] 角点 {len(ci)} 个（其中 {edge[ci].mean()*100:.0f}% 落在棱线上；"
          f"得分前 30 名有 {edge[top].mean()*100:.0f}% 在棱线上），"
          f"面点 {len(pi)} 个（{np.mean(p[pi, 2] < 0.1)*100:.0f}% 在地面）")
    print(f"  [禁止] 入选点里零权重个数 = {int((w[np.concatenate([ci, pi])] <= 0).sum())}")

    ok = True
    ok &= len(ci) > 5 and len(pi) > 20
    ok &= bool((w[np.concatenate([ci, pi])] > 0).all())        # 零权重绝不入选
    ok &= float(edge[top].mean()) > 0.6                       # 得分最高的角点集中在棱线
    ok &= float(np.mean(p[pi, 2] < 0.1)) > 0.6                 # 面点在地面
    ok &= float(np.median(ang_w)) < float(np.median(ang_u)) + 1e-6   # 加权不劣于未加权
    ok &= float(np.median(ang_w)) < 5.0
    return bool(ok)

def main():
    print("=== 语义加权特征提取校验 ===")
    results = {"权重/硬禁止": test_weights(), "PCA/筛选": test_pca_and_selection()}
    ok = all(results.values())
    for k, v in results.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())