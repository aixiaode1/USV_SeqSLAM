"""跨模态图注意力网络：点级 GraphSAGE×2 → 超体素池化 → 拼图像特征 → 多头 GAT×2 → 7 类。

输入：
  - `FrameTensors`（点特征/边索引/节点统计/图像特征）
  - 权重文件 `outputs/semantics_weights_<dataset>.npz`（`load`）
输出：
  - `forward` 返回 logits 与概率；`predict` 返回节点类别
  - `save()` 写权重 npz；`build_point_edge()` 生成 7 维点边特征
可调参数：
  - `d_node` 32、`gat_heads` 4、`k_node` 6、`d_clip` 16、`d_img` 16
  - `d_point_in` 13（点先验维数）、`n_stats` 20（节点统计维数）

结构（对应"由去畸变点云生成深度、反射率与法向先验，与图像特征经跨模态图注意力融合"）：

```
点级先验(13) --kNN图--> CPGNN(GraphSAGE×2, 16) --均值池化--> 节点几何嵌入(16)
节点几何 ⊕ 节点先验(13) ⊕ 图像特征(16) ⊕ 形状统计(20) --> 全连接 --> 图注意力×2(32) --> 7 类
```

- **点级图**用 ``GraphSageMean`` 做消息传递（论文式(4)(5)），学习局部几何关系；
- **节点级图**用多头 ``GATLayer``（跨模态图注意力）：节点是 1 m 超体素，邻居是空间近邻，
  节点特征里已经混入了图像分支 —— 注意力权重决定"这一刻更信几何还是更信图像"；
- 输出 7 类（0 其他 / 1 水面 / 2 岸壁 / 3 桥墩 / 4 泊位构筑物 / 5 植被 / 6 动态漂浮物）。

手写反向，已在 ``tests/test_core.py`` 做过逐层数值梯度校验。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import nn
from .supervoxel import EDGE_NAMES, NODE_STAT_NAMES

POINT_EDGE_DIM = len(EDGE_NAMES)

def segment_sum(values: np.ndarray, index: np.ndarray, n_seg: int) -> np.ndarray:
    """按 index 分段求和（sort + reduceat，比 np.add.at 快一个量级）。"""
    order = np.argsort(index, kind="stable")
    idx_s = index[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(idx_s)) + 1, [len(idx_s)]])
    out = np.zeros((n_seg, values.shape[1]))
    if len(idx_s) == 0:
        return out
    sums = np.add.reduceat(values[order], starts[:-1], axis=0)
    out[idx_s[starts[:-1]]] = sums
    return out

@dataclass
class FrameTensors:
    """一帧网络输入（张量都已按需裁剪，不做 batch）。"""

    point_prior: np.ndarray        # (N,13)
    point_nbr: np.ndarray          # (N,Kp)
    point_edge: np.ndarray         # (N,Kp,7)
    point2node: np.ndarray         # (N,) 0..M-1
    node_prior: np.ndarray         # (M,13)
    node_stats: np.ndarray         # (M,20)
    node_nbr: np.ndarray           # (M,Kn)
    node_edge: np.ndarray          # (M,Kn,7)
    img_feat: np.ndarray           # (M,16)

    @property
    def n_points(self) -> int:
        return len(self.point_prior)

    @property
    def n_nodes(self) -> int:
        return len(self.node_prior)

def build_point_edge(xyz: np.ndarray, prior: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """点级边特征 ``[Δx, Δy, Δz, dist, Δ曲率, Δz_rel, Δ反射率]``。"""
    n, k = nbr.shape
    nb = np.where(nbr >= 0, nbr, 0)
    e = np.zeros((n, k, POINT_EDGE_DIM))
    p = np.asarray(xyz, dtype=np.float64)
    rel = p[nb] - p[:, None, :]
    e[:, :, :3] = rel
    e[:, :, 3] = np.linalg.norm(rel, axis=2)
    e[:, :, 4] = prior[nb][:, :, 6] - prior[:, None, 6]      # curvature
    e[:, :, 5] = prior[nb][:, :, 2] - prior[:, None, 2]      # z_rel
    e[:, :, 6] = prior[nb][:, :, 1] - prior[:, None, 1]      # reflectivity
    e[nbr < 0] = 0.0
    return e

class SemanticNet:
    def __init__(self, d_point_in: int = 13, d_img: int = 16, n_stats: int = len(NODE_STAT_NAMES),
                 d_clip: int = 16, d_node: int = 32, heads: int = 4, n_classes: int = 7,
                 seed: int = 7):
        rng = np.random.default_rng(seed)
        self.d = dict(d_point_in=d_point_in, d_img=d_img, n_stats=n_stats,
                      d_clip=d_clip, d_node=d_node, heads=heads, n_classes=n_classes)
        self.p1 = nn.GraphSageMean(d_point_in, d_clip, POINT_EDGE_DIM, rng)
        self.p2 = nn.GraphSageMean(d_clip, d_clip, POINT_EDGE_DIM, rng)
        d_in = d_clip + d_point_in + d_img + n_stats
        self.fin = nn.Linear(d_in, d_node, rng)
        self.act1 = nn.ReLU()
        self.g1 = nn.MultiHeadGAT(d_node, d_node, heads, POINT_EDGE_DIM, rng)
        self.act2 = nn.ReLU()
        self.g2 = nn.MultiHeadGAT(d_node, d_node, heads, POINT_EDGE_DIM, rng)
        self.act3 = nn.ReLU()
        self.head = nn.Linear(d_node, n_classes, rng)
        self.stats_mu = np.zeros(n_stats)
        self.stats_sd = np.ones(n_stats)
        self._c = None

    # ------------------------------------------------------------------ #
    def modules(self):
        return [self.p1, self.p2, self.fin, self.g1, self.g2, self.head]

    def params(self):
        p = []
        for m in self.modules():
            p += m.params()
        return p

    def grads(self):
        g = []
        for m in self.modules():
            g += m.grads()
        return g

    def zero_grad(self):
        for m in self.modules():
            m.zero_grad()

    # ------------------------------------------------------------------ #
    def forward(self, ft: FrameTensors) -> np.ndarray:
        N = ft.n_points
        M = ft.n_nodes
        h0 = ft.point_prior.astype(np.float64)
        h1 = self.p1.forward(h0, ft.point_nbr, ft.point_edge)
        h1 = np.maximum(h1, 0.0)
        self._relu1 = h1 > 0
        h2 = self.p2.forward(h1, ft.point_nbr, ft.point_edge)
        h2 = np.maximum(h2, 0.0)
        self._relu2 = h2 > 0
        # 点 -> 节点 均值池化
        cnt = np.bincount(ft.point2node, minlength=M).astype(np.float64)
        cnt_safe = np.maximum(cnt, 1.0)
        geo = segment_sum(h2, ft.point2node, M) / cnt_safe[:, None]
        stats = (ft.node_stats - self.stats_mu) / self.stats_sd
        x = np.concatenate([geo, ft.node_prior, ft.img_feat, stats], axis=1)
        u = self.fin.forward(x)
        u = np.maximum(u, 0.0)
        self._relu3 = u > 0
        v = self.g1.forward(u, ft.node_nbr, ft.node_edge)
        v = np.maximum(v, 0.0)
        self._relu4 = v > 0
        w = self.g2.forward(v, ft.node_nbr, ft.node_edge)
        w = np.maximum(w, 0.0)
        self._relu5 = w > 0
        logits = self.head.forward(w)
        self._c = (ft, h1, h2, cnt_safe, geo, x, u, v, w)
        return logits

    def backward(self, dlogits: np.ndarray) -> dict:
        ft, h1, h2, cnt_safe, geo, x, u, v, w = self._c
        M = ft.n_nodes
        dw = self.head.backward(dlogits) * self._relu5
        dv = self.g2.backward(dw) * self._relu4
        du = self.g1.backward(dv) * self._relu3
        dx = self.fin.backward(du)
        dgeo = dx[:, :geo.shape[1]]
        # 均值池化反传
        dh2 = dgeo[ft.point2node] / cnt_safe[ft.point2node][:, None]
        dh2 *= self._relu2
        dh1 = self.p2.backward(dh2) * self._relu1
        self.p1.backward(dh1)
        return {}

    # ------------------------------------------------------------------ #
    def predict(self, ft: FrameTensors) -> np.ndarray:
        logits = self.forward(ft)
        return logits

    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        arrs = {}
        for i, m in enumerate(self.modules()):
            for j, p in enumerate(m.params()):
                arrs[f"m{i}_{j}"] = p
        arrs["stats_mu"] = self.stats_mu
        arrs["stats_sd"] = self.stats_sd
        arrs["dims"] = np.array([self.d[k] for k in
                                 ("d_point_in", "d_img", "n_stats", "d_clip", "d_node", "heads", "n_classes")])
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path: str) -> "SemanticNet":
        z = np.load(path, allow_pickle=False)
        dims = z["dims"]
        net = cls(d_point_in=int(dims[0]), d_img=int(dims[1]), n_stats=int(dims[2]),
                  d_clip=int(dims[3]), d_node=int(dims[4]), heads=int(dims[5]),
                  n_classes=int(dims[6]))
        for i, m in enumerate(net.modules()):
            for j, p in enumerate(m.params()):
                p[...] = z[f"m{i}_{j}"]
        net.stats_mu = z["stats_mu"]
        net.stats_sd = z["stats_sd"]
        return net