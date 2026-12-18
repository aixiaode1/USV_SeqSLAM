"""数值梯度校验：SE3、GraphSAGE、GAT、softmax-CE、kNN 的解析梯度 vs 差分。

输入：
  - 无外部数据（随机合成输入）
输出：
  - 控制台 `=== 6/6 passed ===`；退出码 0/1
可调参数：
  - 容差 1e-6 量级；随机种子固定

    python r01_purification/tests/test_core.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r01_purification.semantics import nn                     # noqa: E402
from common.utils import se3                        # noqa: E402

def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return g

def check(name, a, b, tol=2e-4):
    err = np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b)))
    ok = err < tol
    print(f"[{'OK ' if ok else 'FAIL'}] {name:38s} relerr={err:.2e}")
    if not ok:
        print("  analytic:\n", np.asarray(a).ravel()[:8])
        print("  numeric :\n", np.asarray(b).ravel()[:8])
    return ok

def test_se3():
    ok = True
    rng = np.random.default_rng(0)
    for _ in range(20):
        xi = rng.normal(0, 1.0, 6)
        R, t = se3.se3_exp(xi)
        xi2 = se3.se3_log(R, t)
        ok &= check("se3 exp/log roundtrip", xi, xi2, 1e-8)
    for _ in range(20):
        w = rng.normal(0, 1.0, 3)
        ok &= check("so3 exp/log roundtrip", w,
                    se3.so3_log(se3.so3_exp(w)), 1e-8)
    # 批量版与标量版一致
    W = rng.normal(0, 1.0, (16, 3))
    Rb = se3.so3_exp_batch(W)
    Rs = np.stack([se3.so3_exp(w) for w in W])
    ok &= check("so3_exp_batch == scalar", Rb, Rs, 1e-10)
    ok &= check("so3_log_batch == scalar", se3.so3_log_batch(Rb), np.stack([se3.so3_log(R) for R in Rs]), 1e-8)
    return ok

def test_linear():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 4))
    layer = nn.Linear(4, 3, rng)
    dy = rng.normal(size=(5, 3))
    layer.forward(x)
    layer.backward(dy)
    ok = check("linear.dW", layer.dW, numeric_grad(lambda: (layer.forward(x) * dy).sum(), layer.W))
    ok &= check("linear.db", layer.db, numeric_grad(lambda: (layer.forward(x) * dy).sum(), layer.b))
    ok &= check("linear.dx", layer.backward(dy) * 0 + layer.backward(dy),
                numeric_grad(lambda: (layer.forward(x) * dy).sum(), x))
    return ok

def test_softmax_ce():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(6, 5))
    labels = np.array([0, 1, 3, 2, 4, 1])
    weights = np.ones(5)
    loss, d = nn.softmax_ce(logits, labels, weights)
    num = numeric_grad(lambda: nn.softmax_ce(logits, labels, weights)[0], logits)
    return check("softmax_ce", d, num)

def test_graphsage():
    rng = np.random.default_rng(3)
    N, K, d, de, do = 7, 3, 4, 5, 6
    h = rng.normal(size=(N, d))
    nbr = np.array([[1, 2, -1], [0, 3, 4], [0, 1, -1], [1, 5, 6], [1, 3, -1], [3, 4, 6], [3, 5, -1]])
    edge = rng.normal(size=(N, K, de))
    layer = nn.GraphSageMean(d, do, de, rng)
    dy = rng.normal(size=(N, do))
    layer.forward(h, nbr, edge)
    dh = layer.backward(dy)
    ok = check("graphsage.dh", dh, numeric_grad(lambda: (layer.forward(h, nbr, edge) * dy).sum(), h))
    ok &= check("graphsage.dW", layer.dW, numeric_grad(lambda: (layer.forward(h, nbr, edge) * dy).sum(), layer.W))
    ok &= check("graphsage.dWe", layer.dWe, numeric_grad(lambda: (layer.forward(h, nbr, edge) * dy).sum(), layer.We))
    return ok

def test_gat():
    rng = np.random.default_rng(4)
    N, K, d, de, do = 6, 4, 5, 3, 4
    h = rng.normal(size=(N, d))
    nbr = np.array([[1, 2, 3, -1], [0, 2, 4, 5], [0, 1, -1, -1],
                    [0, 4, 5, -1], [1, 3, 5, -1], [1, 3, 4, -1]])
    edge = rng.normal(size=(N, K, de))
    layer = nn.GATLayer(d, do, de, rng)
    dy = rng.normal(size=(N, do))
    layer.forward(h, nbr, edge)
    dh = layer.backward(dy)
    f = lambda: (layer.forward(h, nbr, edge) * dy).sum()
    ok = check("gat.dh", dh, numeric_grad(f, h))
    ok &= check("gat.dW", layer.dW, numeric_grad(f, layer.W))
    ok &= check("gat.da_s", layer.da_s, numeric_grad(f, layer.a_s))
    ok &= check("gat.da_d", layer.da_d, numeric_grad(f, layer.a_d))
    ok &= check("gat.da_e", layer.da_e, numeric_grad(f, layer.a_e))
    return ok

def test_knn():
    from common.utils.knn import GridNN

    rng = np.random.default_rng(5)
    p = rng.normal(0, 3, (300, 3))
    q = rng.normal(0, 3, (50, 3))
    idx, d2 = GridNN(p, 2.0).query_knn(q, 5, max_r=4.0)
    brute = np.linalg.norm(p[None] - q[:, None], axis=2)
    err = 0.0
    for i in range(len(q)):
        got = d2[i][idx[i] >= 0]
        want = np.sort(brute[i])[:len(got)]
        if len(got):
            err = max(err, float(np.max(np.abs(np.sqrt(got) - want))))
    ok = err < 1e-8
    print(f"[{'OK ' if ok else 'FAIL'}] {'knn vs brute force':38s} maxerr={err:.2e}")
    return ok

def main():
    results = [test_se3(), test_linear(), test_softmax_ce(),
               test_graphsage(), test_gat(), test_knn()]
    print("\n=== %d/%d passed ===" % (sum(results), len(results)))
    return 0 if all(results) else 1

if __name__ == "__main__":
    raise SystemExit(main())