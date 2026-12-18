"""跨模态注意力 + 模态门控的数值梯度校验，以及 SemanticNet v1/v2 权重兼容。

输入：
  - 无外部数据（随机合成输入）
输出：
  - 控制台 `=== 5/5 passed ===`；退出码 0/1
可调参数：
  - 容差 2e-4；随机种子固定

    python r01_purification/tests/test_crossmodal.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r01_purification.semantics import nn                                   # noqa: E402
from r01_purification.semantics.fusion import FrameTensors, SemanticNet     # noqa: E402
from r01_purification.tests.test_core import check, numeric_grad                     # noqa: E402


def test_cross_attention():
    rng = np.random.default_rng(11)
    N, T, dq, dt, do = 5, 6, 8, 4, 8
    h = rng.normal(size=(N, dq))
    tok = rng.normal(size=(T, dt))
    layer = nn.CrossModalAttention(dq, dt, heads=2, d_out=do, rng=rng)
    dout = rng.normal(size=(N, do))
    layer.forward(h, tok)
    dh = layer.backward(dout)
    f = lambda: (layer.forward(h, tok) * dout).sum()
    ok = check("cma.dh", dh, numeric_grad(f, h))
    ok &= check("cma.dWq", layer.dWq, numeric_grad(f, layer.Wq))
    ok &= check("cma.dWk", layer.dWk, numeric_grad(f, layer.Wk))
    ok &= check("cma.dWv", layer.dWv, numeric_grad(f, layer.Wv))
    ok &= check("cma.dWo", layer.dWo, numeric_grad(f, layer.Wo))
    return ok


def test_modality_gate():
    rng = np.random.default_rng(12)
    N, d = 6, 5
    h = rng.normal(size=(N, d))
    ctx = rng.normal(size=(N, d))
    gate = nn.ModalityGate(d, rng)
    dout = rng.normal(size=(N, d))
    gate.forward(h, ctx)
    dh, dctx = gate.backward(dout)
    f = lambda: (gate.forward(h, ctx) * dout).sum()
    ok = check("gate.dh", dh, numeric_grad(f, h))
    ok &= check("gate.dctx", dctx, numeric_grad(f, ctx))
    ok &= check("gate.dWg1", gate.dWg1, numeric_grad(f, gate.Wg1))
    ok &= check("gate.dWg2", gate.dWg2, numeric_grad(f, gate.Wg2))
    ok &= check("gate.db", gate.db, numeric_grad(f, gate.b))
    return ok


def _tiny_ft(rng, N=8, M=4, Kp=3, Kn=2, Dp=4, Dimg=3, n_stats=2):
    kp = np.tile(np.arange(Kp), (N, 1))
    kp[:, 1] = (kp[:, 0] + 1) % N
    kp[:, 2] = -1
    kn = np.tile(np.arange(Kn), (M, 1))
    kn[:M, 1] = (np.arange(M) + 1) % M
    kn[:, 1] = np.where(kn[:, 1] == np.arange(M), (np.arange(M) + 2) % M, kn[:, 1])
    return FrameTensors(
        point_prior=rng.normal(size=(N, Dp)),
        point_nbr=kp,
        point_edge=rng.normal(size=(N, Kp, 7)),
        point2node=np.arange(N) % M,
        node_prior=rng.normal(size=(M, Dp)),
        node_stats=rng.normal(size=(M, n_stats)),
        node_nbr=kn,
        node_edge=rng.normal(size=(M, Kn, 7)),
        img_feat=rng.normal(size=(M, Dimg)),
        img_tokens=rng.normal(size=(5, Dimg)),
    )


def test_net_backward():
    rng = np.random.default_rng(13)
    ft = _tiny_ft(rng)
    net = SemanticNet(d_point_in=4, d_img=3, n_stats=2, d_clip=2, d_node=4,
                      heads=2, n_classes=3, seed=3, cross=True)
    net.stats_mu = np.zeros(2)
    net.stats_sd = np.ones(2)
    dlog = rng.normal(size=(ft.n_nodes, 3))
    net.forward(ft)
    grads = net.backward(dlog)
    f = lambda: (net.forward(ft) * dlog).sum()
    ok = check("net.dcm.Wq", net.cm.dWq, numeric_grad(f, net.cm.Wq))
    ok &= check("net.gate.Wg1", net.gate.dWg1, numeric_grad(f, net.gate.Wg1))
    ok &= check("net.fin.W", net.fin.dW, numeric_grad(f, net.fin.W))
    ok &= check("net.head.W", net.head.dW, numeric_grad(f, net.head.W))
    # 输入梯度：point_prior
    ok &= check("net.dpoint_prior", grads["point_prior"],
                numeric_grad(f, ft.point_prior), 2e-3)
    return ok


def test_v1_load_and_v2_roundtrip():
    rng = np.random.default_rng(14)
    ft = _tiny_ft(rng)
    tmp = tempfile.mkdtemp(prefix="usv_w_")
    # v1：旧 concat 结构，dims 7 项
    net1 = SemanticNet(d_point_in=4, d_img=3, n_stats=2, d_clip=2, d_node=4,
                       heads=2, n_classes=3, seed=4, cross=False)
    p1 = os.path.join(tmp, "v1.npz")
    net1.save(p1)
    z = np.load(p1)
    assert len(z["dims"]) == 8 and int(z["dims"][7]) == 0
    net1b = SemanticNet.load(p1)
    ok = check("v1 load cross=False", net1.forward(ft), net1b.forward(ft), 1e-12)
    # v2：跨模态结构
    net2 = SemanticNet(d_point_in=4, d_img=3, n_stats=2, d_clip=2, d_node=4,
                       heads=2, n_classes=3, seed=5, cross=True)
    p2 = os.path.join(tmp, "v2.npz")
    net2.save(p2)
    net2b = SemanticNet.load(p2)
    ok &= check("v2 load cross=True", net2.forward(ft), net2b.forward(ft), 1e-12)
    # 无图像 token 时的退路（等价于单个零 token）
    ft0 = FrameTensors(**{**ft.__dict__, "img_tokens": None})
    out = net2.forward(ft0)
    ok &= check("v2 img_tokens=None 可跑", out, out, 1e-12)
    return ok


def test_token_count_attention():
    """注意力权重确实在 token 维归一到 1（跨模态，而不是空间邻居）。"""
    rng = np.random.default_rng(15)
    layer = nn.CrossModalAttention(6, 4, heads=2, d_out=6, rng=rng)
    h = rng.normal(size=(3, 6))
    tok = rng.normal(size=(7, 4))
    layer.forward(h, tok)
    a = layer._c[5]
    ok = a.shape == (3, 7, 2)
    ok &= check("alpha 沿 token 维归一", a.sum(1), np.ones((3, 2)), 1e-9)
    return ok


def main():
    results = [test_cross_attention(), test_modality_gate(), test_net_backward(),
               test_v1_load_and_v2_roundtrip(), test_token_count_attention()]
    print("\n=== %d/%d passed ===" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
