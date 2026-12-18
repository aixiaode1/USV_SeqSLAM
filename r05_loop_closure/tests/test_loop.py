"""r05 双门限回环 + 因子图：单测（无外部数据，全部合成）。

覆盖：
  1. 描述子旋转/平移不变性（把点集整体旋转+平移，指纹应基本不变）；
  2. 语义相似度：同一分布 → 1，不同分布 → 明显变小；
  3. 双门限：真回环通过、远处帧被几何/语义挡掉；
  4. 因子图：里程计边无回环时不动；加真回环后终点闭合；
  5. 错误回环：加一条错误的强回环边，Huber 应降低其影响（chi2 不爆）；
  6. SE(2) 复合/逆/相对位姿自洽。

    python r05_loop_closure/tests/test_loop.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r05_loop_closure import descriptor as D          # noqa: E402
from r05_loop_closure import factor_graph as FG      # noqa: E402
from r05_loop_closure.detector import LoopCfg, LoopDetector, LoopFrame   # noqa: E402

PASS = 0
FAIL = 0

def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[OK ] {name} {detail}")
    else:
        FAIL += 1
        print(f"[FAIL] {name} {detail}")

def _rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])

def test_descriptor_invariance():
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 12, size=(25, 2))
    cfg = D.DescCfg()
    d0 = D.build_geo_descriptor(pts, cfg)
    # 整体旋转 + 平移：指纹应完全不变（形状/半径都旋转不变；半径对平移会变，
    # 所以只对"绕原点旋转"做严格不变性检验）
    d1 = D.build_geo_descriptor(pts @ _rot2(0.7).T, cfg)
    check("描述子绕原点旋转不变", d0.hamming(d1) < 0.05, f"hamming={d0.hamming(d1):.3f}")
    # 平移不改变形状，但改变半径分布：只要求不退化
    d2 = D.build_geo_descriptor(pts + np.array([100.0, 0.0]), cfg)
    check("描述子平移后仍可比", d2.valid and d2.bits.size == d0.bits.size)
    check("自身距离为 0", d0.hamming(d0) == 0.0)

def test_semantic_similarity():
    a = D.build_sem_descriptor([300, 200, 150, 100, 200, 50])
    b = D.build_sem_descriptor([300, 200, 150, 100, 200, 50])
    c = D.build_sem_descriptor([50, 500, 20, 20, 350, 60])
    check("同分布相似度=1", abs(D.semantic_similarity(a, b) - 1.0) < 1e-12)
    check("异分布相似度明显更低",
          D.semantic_similarity(a, c) < 0.6, f"{D.semantic_similarity(a, c):.3f}")
    check("直方图交集与 1-L1/2 等价",
          abs(D.histogram_intersection(a, c) - D.semantic_similarity(a, c)) < 1e-12)
    check("语义距离 = 1 - 相似度", abs(D.sem_distance(a, c) - (1 - D.semantic_similarity(a, c))) < 1e-12)

def _frames(n=60, close_at=5, seed=1):
    """合成闭环：去程沿 x 前进，最后几帧折返回到起点附近。

    关键点必须随"世界位置"确定（同一地点看到同一批点），否则几何分支
    在合成数据上也不可能有真回环 —— 这正是真实系统的工作方式。
    """
    cfg = LoopCfg(radius=8.0, min_gap=20)
    world = np.random.default_rng(seed).normal(0, 12, size=(40, 2))   # 固定场景结构点
    out = []
    for k in range(n):
        if k < n - close_at:
            xy = np.array([k * 1.0, 0.0])
            yaw = 0.0
        else:
            back = (k - (n - close_at)) / max(close_at - 1, 1)
            xy = np.array([(n - close_at) * (1 - back), 0.8 * back])
            yaw = 180.0
        # 只取最近的一批结构点，并转到船体系（模拟一帧观测）
        d = world - xy
        order = np.argsort(np.linalg.norm(d, axis=1))[:18]
        body = (world[order] - xy) @ _rot2(-np.radians(yaw)).T
        out.append(LoopFrame(idx=k, xy=(xy[0], xy[1]), yaw_deg=yaw,
                             key_xy=body,
                             sem_counts=np.array([300, 200, 150, 100, 200, 50.0])).build(cfg))
    return out

def test_double_gate():
    cfg = LoopCfg(radius=8.0, min_gap=20, geo_max=1.1, sem_max=1.1, total_max=1.1)
    frames = [f.build(cfg) for f in _frames(60, close_at=5)]
    det = LoopDetector(cfg)
    loops = det.detect(frames)
    # 距离近 + 语义相同 → 应至少检出折返处的回环
    check("双门限检出折返回环", len(loops) >= 1, f"检出 {len(loops)} 对")
    # 收紧语义门限到 0.01，异分布应被挡
    cfg2 = LoopCfg(radius=8.0, min_gap=20, sem_max=0.001)
    frames2 = []
    for k, f in enumerate(frames):
        counts = np.array([300, 200, 150, 100, 200, 50.0]) if k > 50 else \
                 np.array([20, 600, 10, 10, 300, 40.0])
        frames2.append(LoopFrame(idx=k, xy=f.xy, yaw_deg=f.yaw_deg,
                                 key_xy=f.key_xy, sem_counts=counts).build(cfg2))
    det2 = LoopDetector(cfg2)
    det2.detect(frames2)
    check("语义门限能挡住异分布", det2.stats["sem"] + det2.stats["geo"] > 0,
          f"geo={det2.stats['geo']} sem={det2.stats['sem']}")

def test_se2_consistency():
    a = np.array([3.0, -2.0, 0.6])
    b = np.array([-1.0, 4.0, -1.1])
    z = FG.between(a, b)
    check("相对位姿复合自洽", np.allclose(FG.compose(a, z), b, atol=1e-12))
    check("逆位姿自洽", np.allclose(FG.compose(a, FG.inverse(a)), np.zeros(3), atol=1e-12))
    check("角度 wrap 到 (-pi,pi]", abs(FG.wrap(3 * np.pi)) <= np.pi + 1e-12)

def test_graph_no_loop():
    gt = np.array([[k * 1.0, 0.0, 0.0] for k in range(30)])
    g = FG.PoseGraph(gt.copy())
    g.add_odometry()
    chi = g.chi2
    g.optimize()
    check("完美里程计 chi2≈0 且不变", chi < 1e-12 and g.chi2 < 1e-12)

def test_graph_loop_closes():
    rng = np.random.default_rng(3)
    n = 40
    gt = np.array([[k * 1.0, 0.0, 0.0] for k in range(n)])
    gt[-1] = [0.0, 0.0, np.pi]                  # 折返回起点
    odom = gt.copy()
    for k in range(1, n):                        # 加漂移
        odom[k, :2] += rng.normal(0, 0.03, 2)
    g = FG.PoseGraph(odom.copy())
    g.add_odometry()
    g.add_loop(0, n - 1, FG.between(gt[0], gt[-1]))
    before = FG.inverse(odom[-1])[:2]
    g.optimize()
    after = FG.inverse(g.poses[-1])[:2]
    check("回环后终点闭合误差下降",
          float(np.linalg.norm(after)) < float(np.linalg.norm(before)),
          f"{np.linalg.norm(before):.3f} → {np.linalg.norm(after):.3f} m")

def test_graph_wrong_loop_robust():
    rng = np.random.default_rng(4)
    n = 40
    gt = np.array([[k * 1.0, 0.0, 0.0] for k in range(n)])
    odom = gt + np.column_stack([rng.normal(0, 0.02, n), rng.normal(0, 0.02, n), np.zeros(n)])
    g = FG.PoseGraph(odom.copy())
    g.add_odometry()
    # 错误回环：声称 0 与 39 重合，实际相距 39 m
    g.add_loop(0, n - 1, np.array([0.0, 0.0, 0.0]))
    g.optimize()
    check("错误回环不会让 chi2 爆炸（Huber 生效）",
          g.chi2 < 100.0, f"chi2={g.chi2:.2f}, huber={g.n_huber}")

def test_gate_ablation():
    """论文 §五(九)(4)：单一几何 / 单一语义 / 双门限三种口径可独立运行。"""
    base = dict(radius=8.0, min_gap=20, geo_max=1.1, sem_max=1.1, total_max=1.1)
    counts = {}
    for mode in ("geo", "sem", "dual"):
        cfg = LoopCfg(gate_mode=mode, **base)
        frames = [f.build(cfg) for f in _frames(60, close_at=5)]
        counts[mode] = len(LoopDetector(cfg).detect(frames))
    check("三种门限口径均可运行且都检出回环",
          all(v >= 1 for v in counts.values()), f"{counts}")
    # 收紧语义门限：让相邻帧语义明显不同，仅语义模式应被挡掉，仅几何模式不受影响
    strict = dict(base, sem_max=0.0001)
    sem_a = np.array([300, 200, 150, 100, 200, 50.0])
    sem_b = np.array([20, 600, 10, 10, 300, 40.0])
    alt = []
    for k, f in enumerate(_frames(60, close_at=5)):
        alt.append(dict(idx=f.idx, xy=f.xy, yaw_deg=f.yaw_deg, key_xy=f.key_xy,
                        sem_counts=(sem_a if k % 2 == 0 else sem_b)))
    fg = [LoopFrame(**d).build(LoopCfg(gate_mode="geo", **strict)) for d in alt]
    fs = [LoopFrame(**d).build(LoopCfg(gate_mode="sem", **strict)) for d in alt]
    n_geo = len(LoopDetector(LoopCfg(gate_mode="geo", **strict)).detect(fg))
    n_sem = len(LoopDetector(LoopCfg(gate_mode="sem", **strict)).detect(fs))
    check("收紧语义门限只影响语义模式", n_geo > n_sem, f"geo={n_geo} sem={n_sem}")

def test_sliding_window_marginalization():
    """论文的滑动窗口因子图：边缘化后窗口内精度应接近全量批优化。"""
    rng = np.random.default_rng(11)
    n = 40
    gt = np.array([[k * 1.0, 0.0, 0.0] for k in range(n)])
    gt[-1] = [0.0, 0.0, np.pi]
    odom = gt.copy()
    for k in range(1, n):
        odom[k, :2] += rng.normal(0, 0.03, 2)
    full = FG.PoseGraph(odom.copy(), FG.GraphCfg(window=0))
    full.add_odometry()
    full.add_loop(0, n - 1, FG.between(gt[0], gt[-1]))
    full.optimize()

    W = 8
    sw = FG.PoseGraph(odom.copy(), FG.GraphCfg(window=W))
    sw.add_odometry()
    sw.add_loop(0, n - 1, FG.between(gt[0], gt[-1]))
    sw.optimize()
    sw.marginalize(list(range(1, n - W)))
    sw.optimize()
    kept = np.asarray(sw.frame_ids)
    err_full = float(np.sqrt(np.mean(np.sum((full.poses[kept, :2] - gt[kept, :2]) ** 2, axis=1))))
    err_sw = float(np.sqrt(np.mean(np.sum((sw.poses[:, :2] - gt[kept, :2]) ** 2, axis=1))))
    check("边缘化后保留先验", sw._prior_H is not None and sw._prior_H.size > 0,
          f"prior={0 if sw._prior_H is None else sw._prior_H.shape}")
    check("滑窗+边缘化精度接近全量批优化", err_sw < err_full + 0.15,
          f"full={err_full:.3f} sw={err_sw:.3f} m")
    check("边缘化后位姿数减少", len(sw.poses) == n - (n - W - 1), f"n={len(sw.poses)}")

def main():
    print("=== r05 双门限回环 + 因子图 ===")
    test_descriptor_invariance()
    test_semantic_similarity()
    test_double_gate()
    test_gate_ablation()
    test_se2_consistency()
    test_graph_no_loop()
    test_graph_loop_closes()
    test_graph_wrong_loop_robust()
    test_sliding_window_marginalization()
    print(f"\n=== {PASS}/{PASS + FAIL} passed ===")
    sys.exit(0 if FAIL == 0 else 1)

if __name__ == "__main__":
    main()