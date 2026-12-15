"""手写 numpy 神经网络层与优化器（不用 PyTorch）：Linear/ReLU/GraphSAGE/GAT/Adam。

输入：
  - numpy 数组（前向输入、反向梯度）
输出：
  - 各层 `forward/backward` 输出；`Adam.step()` 原地更新参数
可调参数：
  - `lr` 1e-3（Adam）、`b1` 0.9、`b2` 0.999、`eps` 1e-8
  - `d_node` 32、`gat_heads` 4、`k_node` 6（由调用方传入）

不引入 torch：这套环境是 Python 3.14 + numpy，装不了成熟深度学习栈；
而融合网络只有一万多个参数，手写反向完全可控，且便于逐层做数值梯度校验
（见 ``tests/test_nn.py``）。

层类型：
- ``Linear``           全连接
- ``ReLU``
- ``GraphSageMean``    点级图消息传递：``h_i' = ReLU(W [h_i, mean_j h_j, mean_j e_ij] + b)``
- ``GATLayer``         节点级图注意力（"跨模态图注意力"的落地）
- ``softmax_ce``       分类交叉熵（论文式(10)）+ 反传
"""

from __future__ import annotations

import numpy as np

def scatter_add(dst: np.ndarray, idx: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """按 idx 把 vals 累加到 dst（bincount 实现，比 np.add.at 快 5~10 倍）。"""
    idx = np.asarray(idx).ravel()
    vals = np.asarray(vals).reshape(len(idx), -1)
    for k in range(vals.shape[1]):
        dst[:, k] += np.bincount(idx, weights=vals[:, k], minlength=len(dst))
    return dst

class Module:
    def params(self):
        return []

    def grads(self):
        return []

    def zero_grad(self):
        for g in self.grads():
            g[...] = 0

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)

# --------------------------------------------------------------------------- #
class Linear(Module):
    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator | None = None,
                 scale: float | None = None):
        rng = rng or np.random.default_rng(0)
        s = scale if scale is not None else np.sqrt(2.0 / max(d_in, 1))
        self.W = rng.normal(0.0, s, (d_in, d_out))
        self.b = np.zeros(d_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, dy: np.ndarray) -> np.ndarray:
        x = self._x
        self.dW += x.T @ dy
        self.db += dy.sum(0)
        return dy @ self.W.T

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

class ReLU(Module):
    def __init__(self):
        self._mask = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, dy: np.ndarray) -> np.ndarray:
        return dy * self._mask

# --------------------------------------------------------------------------- #
class GraphSageMean(Module):
    """点级图消息传递（论文式(4)(5)"用相邻顶点状态优化顶点状态"）。

    ``h_i' = ReLU( W [h_i ; mean_j h_j ; mean_j (e_ij W_e)] + b )``

    均值聚合是线性的 → 反向用 ``np.add.at`` 散射回邻居。
    """

    def __init__(self, d_in: int, d_out: int, edge_dim: int,
                 rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(1)
        self.W = rng.normal(0, np.sqrt(2.0 / (2 * d_in + d_out)), (2 * d_in + d_out, d_out))
        self.b = np.zeros(d_out)
        self.We = rng.normal(0, np.sqrt(1.0 / max(edge_dim, 1)), (edge_dim, d_out))
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.dWe = np.zeros_like(self.We)
        self._c = None

    def forward(self, h: np.ndarray, nbr: np.ndarray, edge: np.ndarray) -> np.ndarray:
        N, K = nbr.shape
        valid = nbr >= 0
        nb = np.where(valid, nbr, 0)
        hn = h[nb]
        cnt = np.maximum(valid.sum(1), 1).astype(np.float64)
        mean_h = (hn * valid[..., None]).sum(1) / cnt[:, None]
        me = edge @ self.We                      # (N,K,dout)
        mean_e = (me * valid[..., None]).sum(1) / cnt[:, None]
        x = np.concatenate([h, mean_h, mean_e], axis=1)
        out = x @ self.W + self.b
        self._c = (h, nb, valid, cnt, edge, x, out > 0)
        return np.maximum(out, 0)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        h, nb, valid, cnt, edge, x, mask = self._c
        d = h.shape[1]
        dout = dy * mask
        self.dW += x.T @ dout
        self.db += dout.sum(0)
        dx = dout @ self.W.T
        dh = dx[:, :d].copy()
        dmean_h = dx[:, d:2 * d]
        dmean_e = dx[:, 2 * d:]
        contrib = (dmean_h / cnt[:, None])[:, None, :] * valid[..., None]
        scatter_add(dh, nb.ravel(), contrib.reshape(-1, d))
        de = (dmean_e / cnt[:, None])[:, None, :] * valid[..., None]   # (N,K,dout)
        self.dWe += np.einsum("nke,nkf->ef", edge, de)
        return dh

    def params(self):
        return [self.W, self.b, self.We]

    def grads(self):
        return [self.dW, self.db, self.dWe]

# --------------------------------------------------------------------------- #
class GATLayer(Module):
    """单头图注意力。

    ``z_i = W^T h_i``；``s_ij = LeakyReLU(a_s·z_i + a_d·z_j + a_e·e_ij + b)``；
    ``alpha_i = softmax_j s_ij``；``out_i = Σ_j alpha_ij z_j``。
    """

    def __init__(self, d_in: int, d_out: int, edge_dim: int,
                 rng: np.random.Generator | None = None, leaky: float = 0.2):
        rng = rng or np.random.default_rng(2)
        self.W = rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_out))
        self.a_s = rng.normal(0, 0.1, d_out)
        self.a_d = rng.normal(0, 0.1, d_out)
        self.a_e = rng.normal(0, 0.1, edge_dim)
        self.bias = np.zeros(1)
        self.leaky = leaky
        self.dW = np.zeros_like(self.W)
        self.da_s = np.zeros_like(self.a_s)
        self.da_d = np.zeros_like(self.a_d)
        self.da_e = np.zeros_like(self.a_e)
        self.dbias = np.zeros_like(self.bias)
        self._c = None

    def forward(self, h: np.ndarray, nbr: np.ndarray, edge: np.ndarray) -> np.ndarray:
        valid = nbr >= 0
        nb = np.where(valid, nbr, 0)
        z = h @ self.W
        zj = z[nb]
        pre = ((z * self.a_s).sum(1)[:, None] + (zj * self.a_d).sum(2)
               + edge @ self.a_e + self.bias[0])
        act = np.where(pre > 0, pre, self.leaky * pre)
        act = np.where(valid, act, -1e9)
        m = act.max(1, keepdims=True)
        ex = np.exp(act - m) * valid
        alpha = ex / np.maximum(ex.sum(1, keepdims=True), 1e-12)
        out = (alpha[..., None] * zj).sum(1)
        self._c = (h, nb, valid, edge, z, zj, pre, alpha)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        h, nb, valid, edge, z, zj, pre, alpha = self._c
        dz = np.zeros_like(z)               # out_i 不含 z_i 项，只从邻居与打分进来
        dz_j = alpha[..., None] * dout[:, None, :]
        dalpha = (dout[:, None, :] * zj).sum(2)
        dact = alpha * (dalpha - (alpha * dalpha).sum(1, keepdims=True))
        dpre = dact * np.where(pre > 0, 1.0, self.leaky) * valid
        # 打分通路
        dz += dpre.sum(1)[:, None] * self.a_s
        # 值通路（alpha·dout）+ 打分通路（dpre·a_d）一起散射回邻居
        scatter_add(dz, nb.ravel(),
                    (dz_j + dpre[..., None] * self.a_d).reshape(-1, dz.shape[1]))
        self.da_s += ((dpre.sum(1))[:, None] * z).sum(0)
        self.da_d += np.einsum("nk,nkd->d", dpre, zj)
        self.da_e += np.einsum("nk,nke->e", dpre, edge)
        self.dbias += dpre.sum()
        self.dW += h.T @ dz
        return dz @ self.W.T

    def params(self):
        return [self.W, self.a_s, self.a_d, self.a_e, self.bias]

    def grads(self):
        return [self.dW, self.da_s, self.da_d, self.da_e, self.dbias]

class MultiHeadGAT(Module):
    """多头注意力：各头独立计算，拼接后线性降维。"""

    def __init__(self, d_in: int, d_out: int, heads: int, edge_dim: int,
                 rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng(3)
        self.head_list = [GATLayer(d_in, d_out, edge_dim, rng) for _ in range(heads)]
        self.proj = Linear(d_out * heads, d_out, rng)
        self._outs = None

    def forward(self, h: np.ndarray, nbr: np.ndarray, edge: np.ndarray) -> np.ndarray:
        self._outs = [g.forward(h, nbr, edge) for g in self.head_list]
        return self.proj.forward(np.concatenate(self._outs, axis=1))

    def backward(self, dy: np.ndarray) -> np.ndarray:
        dc = self.proj.backward(dy)
        step = dc.shape[1] // len(self.head_list)
        dh = np.zeros_like(self.head_list[0]._c[0])
        for i, g in enumerate(self.head_list):
            dh += g.backward(dc[:, i * step:(i + 1) * step])
        return dh

    def params(self):
        p = []
        for g in self.head_list:
            p += g.params()
        return p + self.proj.params()

    def grads(self):
        g = []
        for h in self.head_list:
            g += h.grads()
        return g + self.proj.grads()

# --------------------------------------------------------------------------- #
def softmax_ce(logits: np.ndarray, labels: np.ndarray,
               weights: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """类别交叉熵（论文式(10)），返回 ``(loss, dlogits)``。"""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    n = len(labels)
    idx = np.arange(n)
    ll = -np.log(np.maximum(p[idx, labels], 1e-12))
    d = p.copy()
    d[idx, labels] -= 1.0
    if weights is not None:
        w = weights[labels]
        loss = float((ll * w).sum() / max(w.sum(), 1e-12))
        d = d * (w / max(w.sum(), 1e-12))[:, None]
    else:
        loss = float(ll.mean())
        d /= n
    return loss, d

class Adam:
    def __init__(self, params, lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999,
                 eps: float = 1e-8):
        self.params = list(params)
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g
            v[...] = self.b2 * v + (1 - self.b2) * g * g
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)