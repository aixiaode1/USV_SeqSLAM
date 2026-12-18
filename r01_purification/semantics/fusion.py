"""跨模态图注意力网络：点级 GraphSAGE×2 → 池化 → 图像 token 跨模态注意力 + 门控 → GAT×2 → 7 类。

输入：
  - `FrameTensors`（点特征/边索引/节点统计/图像特征/图像 token）
  - 权重文件 `outputs/semantics_weights_<dataset>.npz`（`load`）
输出：
  - `forward` 返回 logits 与概率；`predict` 返回节点类别
  - `save()` 写权重 npz；`build_point_edge()` 生成 7 维点边特征
可调参数：
  - `d_node` 32、`gat_heads` 4、`k_node` 6、`d_clip` 16、`d_img` 16
  - `d_point_in` 14（点先验维数：13 几何 + 时间）、`n_stats` 20（节点统计维数）
  - `cross=True`：v2 跨模态；旧权重（dims 7 项）自动按 v1 concat 加载

结构（对应"由去畸变点云生成深度、反射率与法向先验，与图像特征经跨模态图注意力融合"）：

```
点级先验(14) --kNN图--> CPGNN(GraphSAGE×2, 16) --均值池化--> 节点几何嵌入(16)
几何侧:  [节点几何(16) ⊕ 节点先验(14) ⊕ 形状统计(20)] --Linear--> h(32)
跨模态:  CrossModalAttention(Q=h(32), K,V=图像 token(96×16)) --> ctx(32)
门控:    g = σ(W_g[h, ctx]) ; f = g·ctx + (1-g)·h
节点级:  MultiHeadGAT×2(4 头, 32) --> Linear(32→7)
```

- **点级图**用 ``GraphSageMean`` 做消息传递（论文式(4)(5)），学习局部几何关系；
- **跨模态注意力**用 ``CrossModalAttention``：Q 来自几何节点，K/V 来自图像网格 token，
  softmax 在**图像 token 维**上做——这才是"跨模态"；GAT 仍然保留，负责空间邻域平滑；
- **模态门控** ``ModalityGate`` 让网络自己决定每一节点信图像多一点还是信几何多一点；
- 输出 7 类（0 其他 / 1 水面 / 2 岸壁 / 3 桥墩 / 4 泊位构筑物 / 5 植被 / 6 动态漂浮物）。

手写反向，``r01_purification/tests/test_core.py`` 与 ``r01_purification/tests/test_crossmodal.py`` 做过数值梯度校验。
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

    point_prior: np.ndarray        # (N,Dp) 点先验（几何 13 + 时间 1）
    point_nbr: np.ndarray          # (N,Kp)
    point_edge: np.ndarray         # (N,Kp,7)
    point2node: np.ndarray         # (N,) 0..M-1
    node_prior: np.ndarray         # (M,Dp) 节点先验均值
    node_stats: np.ndarray         # (M,20)
    node_nbr: np.ndarray           # (M,Kn)
    node_edge: np.ndarray          # (M,Kn,7)
    img_feat: np.ndarray           # (M,16) 节点池化的图像特征（v1 用，v2 留作可解释/兼容）
    img_tokens: np.ndarray | None = None  # (T,16) 图像网格 token（v2 跨模态注意力用）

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
    def __init__(self, d_point_in: int = 14, d_img: int = 16, n_stats: int = len(NODE_STAT_NAMES),
                 d_clip: int = 16, d_node: int = 32, heads: int = 4, n_classes: int = 7,
                 seed: int = 7, cross: bool = True, d_head: int | None = None):
        rng = np.random.default_rng(seed)
        self.cross = bool(cross)
        self.d = dict(d_point_in=d_point_in, d_img=d_img, n_stats=n_stats,
                      d_clip=d_clip, d_node=d_node, heads=heads, n_classes=n_classes,
                      cross=int(self.cross))
        self.p1 = nn.GraphSageMean(d_point_in, d_clip, POINT_EDGE_DIM, rng)
        self.p2 = nn.GraphSageMean(d_clip, d_clip, POINT_EDGE_DIM, rng)
        if self.cross:
            # 几何侧不含图像（图像走跨模态注意力）
            d_in = d_clip + d_point_in + n_stats
            self.fin = nn.Linear(d_in, d_node, rng)
            self.cm = nn.CrossModalAttention(d_node, d_img, heads, d_node, rng)
            self.gate = nn.ModalityGate(d_node, rng)
        else:
            # v1：节点特征直接拼图像（旧权重的结构）
            d_in = d_clip + d_point_in + d_img + n_stats
            self.fin = nn.Linear(d_in, d_node, rng)
            self.cm = None
            self.gate = None
        self.g1 = nn.MultiHeadGAT(d_node, d_node, heads, POINT_EDGE_DIM, rng)
        self.g2 = nn.MultiHeadGAT(d_node, d_node, heads, POINT_EDGE_DIM, rng)
        self.head = nn.Linear(d_node, n_classes, rng)
        self.stats_mu = np.zeros(n_stats)
        self.stats_sd = np.ones(n_stats)
        self._c = None

    # ------------------------------------------------------------------ #
    def modules(self):
        if self.cross:
            return [self.p1, self.p2, self.fin, self.cm, self.gate, self.g1, self.g2, self.head]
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
        M = ft.n_nodes
        h0 = ft.point_prior.astype(np.float64)
        h1 = np.maximum(self.p1.forward(h0, ft.point_nbr, ft.point_edge), 0.0)
        mask1 = h1 > 0
        h2 = np.maximum(self.p2.forward(h1, ft.point_nbr, ft.point_edge), 0.0)
        mask2 = h2 > 0
        # 点 -> 节点 均值池化
        cnt = np.bincount(ft.point2node, minlength=M).astype(np.float64)
        cnt_safe = np.maximum(cnt, 1.0)
        geo = segment_sum(h2, ft.point2node, M) / cnt_safe[:, None]
        stats = (ft.node_stats - self.stats_mu) / self.stats_sd

        if self.cross:
            x = np.concatenate([geo, ft.node_prior, stats], axis=1)
            u = np.maximum(self.fin.forward(x), 0.0)
            mask_u = u > 0
            tok = ft.img_tokens
            if tok is None:
                tok = np.zeros((1, self.d["d_img"]), dtype=np.float64)
            tok = np.asarray(tok, dtype=np.float64)
            if tok.ndim == 1:
                tok = tok[None, :]
            ctx = self.cm.forward(u, tok)
            f = np.maximum(self.gate.forward(u, ctx), 0.0)
            mask_f = f > 0
            v = np.maximum(self.g1.forward(f, ft.node_nbr, ft.node_edge), 0.0)
            mask_v = v > 0
            w = np.maximum(self.g2.forward(v, ft.node_nbr, ft.node_edge), 0.0)
            mask_w = w > 0
            logits = self.head.forward(w)
            self._c = (ft, h1, h2, cnt_safe, geo, x, u, mask1, mask2, mask_u, mask_f, mask_v, mask_w)
        else:
            x = np.concatenate([geo, ft.node_prior, ft.img_feat, stats], axis=1)
            u = np.maximum(self.fin.forward(x), 0.0)
            mask_u = u > 0
            v = np.maximum(self.g1.forward(u, ft.node_nbr, ft.node_edge), 0.0)
            mask_v = v > 0
            w = np.maximum(self.g2.forward(v, ft.node_nbr, ft.node_edge), 0.0)
            mask_w = w > 0
            logits = self.head.forward(w)
            self._c = (ft, h1, h2, cnt_safe, geo, x, u, mask1, mask2, mask_u, mask_v, mask_w)
        return logits

    def backward(self, dlogits: np.ndarray) -> dict:
        if self.cross:
            (ft, h1, h2, cnt_safe, geo, x, u, mask1, mask2,
             mask_u, mask_f, mask_v, mask_w) = self._c
            dw = self.head.backward(dlogits) * mask_w
            dv = self.g2.backward(dw) * mask_v
            df = self.g1.backward(dv) * mask_f
            du_gate, dctx = self.gate.backward(df)
            du_attn = self.cm.backward(dctx)
            du = (du_gate + du_attn) * mask_u
        else:
            (ft, h1, h2, cnt_safe, geo, x, u, mask1, mask2,
             mask_u, mask_v, mask_w) = self._c
            dw = self.head.backward(dlogits) * mask_w
            dv = self.g2.backward(dw) * mask_v
            du = self.g1.backward(dv) * mask_u
        dx = self.fin.backward(du)
        dgeo = dx[:, :geo.shape[1]]
        # 均值池化反传
        dh2 = dgeo[ft.point2node] / cnt_safe[ft.point2node][:, None]
        dh2 *= mask2
        dh1 = self.p2.backward(dh2) * mask1
        dpoint = self.p1.backward(dh1)
        return {"point_prior": dpoint}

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
                                 ("d_point_in", "d_img", "n_stats", "d_clip", "d_node",
                                  "heads", "n_classes", "cross")])
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **arrs)

    @classmethod
    def load(cls, path: str) -> "SemanticNet":
        z = np.load(path, allow_pickle=False)
        dims = z["dims"]
        cross = bool(int(dims[7])) if len(dims) >= 8 else False
        net = cls(d_point_in=int(dims[0]), d_img=int(dims[1]), n_stats=int(dims[2]),
                  d_clip=int(dims[3]), d_node=int(dims[4]), heads=int(dims[5]),
                  n_classes=int(dims[6]), cross=cross)
        for i, m in enumerate(net.modules()):
            for j, p in enumerate(m.params()):
                p[...] = z[f"m{i}_{j}"]
        net.stats_mu = z["stats_mu"]
        net.stats_sd = z["stats_sd"]
        return net
