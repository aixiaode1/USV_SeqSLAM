"""r05 合成回环实验：闭环航迹 + 漂移里程计 → 双门限回环 → 位姿图优化。

为什么用合成数据：
  真实三架次里没有回环真值（且 6666 是单程），无法评估回环正确率/轨迹误差。
  本脚本按论文场景生成一条闭环航迹，人为给里程计加漂移，再用同一套
  `LoopDetector` + `PoseGraph` 检测和优化 —— 这是数据未补齐前唯一能做的
  "定量验证内容 5 算法"的实验，也能作为后续真实数据的回归基线。

输入：
  - 无外部数据（合成）
输出：
  - `outputs/loop_closure.json`：检测统计、回环对、轨迹 ATE（优化前/后）
可调参数：
  - `--frames` 关键帧数、`--radius` 航迹半径、`--noise` 里程计漂移、`--seed`
  - `--geo-max` / `--sem-max` / `--total-max` 双门限

    python r05_loop_closure/scripts/run_loop_closure.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r05_loop_closure.descriptor import build_geo_descriptor, build_sem_descriptor
from r05_loop_closure.detector import LoopCfg, LoopDetector, LoopFrame
from r05_loop_closure.factor_graph import GraphCfg, PoseGraph, between

OUT_JSON = "outputs/loop_closure.json"

# 六类语义在闭环两侧的"真实"分布（略有差异，模拟来回时船位/视角不同）
SEM_LOOP = np.array([0.30, 0.20, 0.15, 0.10, 0.20, 0.05])   # 岸壁/水面/桥墩/泊位/植被/动态
SEM_FAR = np.array([0.10, 0.45, 0.05, 0.05, 0.30, 0.05])    # 对岸/开阔水面/植被为主

def synthetic_track(n: int, radius: float = 40.0, rng: np.random.Generator | None = None):
    """闭环（椭圆 + 轻微摆动）航迹：返回真值位姿 (N,3) 与每帧语义分布。"""
    rng = rng or np.random.default_rng(0)
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = radius * (1.0 + 0.12 * np.sin(3 * t)) * np.cos(t)
    y = 0.75 * radius * (1.0 + 0.12 * np.sin(2 * t)) * np.sin(t)
    # 航向 = 轨迹切向
    dx = np.gradient(x)
    dy = np.gradient(y)
    yaw = np.arctan2(dy, dx)
    poses = np.stack([x, y, yaw], axis=1)
    # 语义：靠近"来路"的部分用 SEM_LOOP，远端用 SEM_FAR 的混合
    sem = []
    for k in range(n):
        w = 0.5 + 0.5 * np.cos(t[k])          # 回来那半圈更接近 SEM_LOOP
        d = w * SEM_LOOP + (1 - w) * SEM_FAR
        d = d + rng.normal(0, 0.01, size=6)
        d = np.clip(d, 1e-3, None)
        sem.append(d / d.sum())
    return poses, np.asarray(sem)

def make_keypoints(pose: np.ndarray, rng: np.random.Generator, n_pts: int = 30):
    """围绕船位的结构点（模拟岸壁/桥墩）。

    真实系统里"回到同一地点"看到的是同一批结构点；合成实验也必须如此，
    否则几何分支永远无法匹配。所以结构点由**世界坐标的确定性函数**生成：
    每个场景固定一批锚点，船位决定看到哪一批（可见半径），再加固定小扰动。

    注意：可见性只取决于"位置 + 距离"，**不随朝向变化** —— 真实 SLAM 回环
    是靠位姿先验把两帧对齐后再比描述的，朝向差由 `LoopCfg.yaw_max` 单独门限，
    不该在这里把同一地点的点集切得不一样。
    """
    anchors = _anchor_cache()
    d = anchors[:, :2] - pose[:2]
    dist = np.linalg.norm(d, axis=1)
    m = dist <= 35.0
    if m.sum() < 8:
        m = dist <= 45.0
    pts = anchors[m, :2] - pose[:2]                # 转到以船为原点
    c, s = np.cos(-pose[2]), np.sin(-pose[2])      # 再转到船体系
    body = np.column_stack([c * pts[:, 0] - s * pts[:, 1],
                            s * pts[:, 0] + c * pts[:, 1]])
    # 抖动只由"世界位置"决定：同一地点重复观测得到同一组点（只差传感器噪声）
    jitter = np.random.default_rng(int(abs(pose[0]) * 1000) & 0xFFFF).normal(0, 0.05, body.shape)
    return body + jitter

_ANCHORS: np.ndarray | None = None

def _anchor_cache(n: int = 900, seed: int = 1234) -> np.ndarray:
    """固定场景：一圈岸壁 + 若干桥墩/植被簇，构成真实感的"闭合水域"结构点。"""
    global _ANCHORS
    if _ANCHORS is None:
        rng = np.random.default_rng(seed)
        pts = []
        # 外圈岸壁（半径 55 m 附近，带起伏）
        th = np.linspace(0, 2 * np.pi, 600, endpoint=False)
        r = 55.0 + 4.0 * np.sin(5 * th) + rng.normal(0, 0.6, th.size)
        pts.append(np.column_stack([r * np.cos(th), r * np.sin(th)]))
        # 内圈零散结构（桥墩/植被/泊位），规则网格加扰动
        g = np.stack(np.meshgrid(np.arange(-45, 46, 9.0), np.arange(-45, 46, 9.0)), -1).reshape(-1, 2)
        g = g[np.linalg.norm(g, axis=1) < 48]
        g = g + rng.normal(0, 1.2, g.shape)
        pts.append(g)
        xy = np.vstack(pts)
        _ANCHORS = np.column_stack([xy, np.zeros(len(xy))])
    return _ANCHORS

def make_keypoints(pose: np.ndarray, rng: np.random.Generator, n_pts: int = 30,
                   radius: float = 30.0) -> np.ndarray:
    """船体系下可见的结构点（模拟一帧点云里被语义判为静态构筑物的点）。

    真实系统"回到同一地点"看到的是同一批结构点；这里也如此：场景固定，
    船位决定看到哪一片，且**按半径固定取最近若干**保证两帧看到的集合重合度高。
    观测噪声只由世界位置决定（同一地点重复观测只差传感器噪声）。
    """
    anchors = _anchor_cache()
    d = anchors[:, :2] - pose[:2]
    dist = np.linalg.norm(d, axis=1)
    order = np.argsort(dist)
    m = order[dist[order] <= radius]
    if len(m) < 12:
        m = order[:max(12, n_pts)]
    if len(m) > n_pts:
        # 取最近的一批，但对"同一地点"是确定的集合
        m = m[:n_pts]
    pts = anchors[m, :2] - pose[:2]                      # 转到以船为原点
    c, s = np.cos(-pose[2]), np.sin(-pose[2])            # 再转到船体系
    body = np.column_stack([c * pts[:, 0] - s * pts[:, 1],
                            s * pts[:, 0] + c * pts[:, 1]])
    # 观测噪声只由世界位置决定：同一地点回访得到几乎相同的点
    seed = int(abs(pose[0] * 97.0) * 1000) & 0xFFFF
    return body + np.random.default_rng(seed).normal(0, 0.08, body.shape)

def drift_odometry(poses: np.ndarray, noise: float, rng: np.random.Generator):
    """给真值相对位姿加漂移，再重新累积成"里程计航迹"。"""
    out = poses.copy()
    for k in range(1, len(poses)):
        z = between(poses[k - 1], poses[k])
        z = z.copy()
        z[0] += rng.normal(0, noise)
        z[1] += rng.normal(0, noise)
        z[2] += rng.normal(0, noise * 0.02)
        out[k] = out[k - 1] + np.array([
            np.cos(out[k - 1, 2]) * z[0] - np.sin(out[k - 1, 2]) * z[1],
            np.sin(out[k - 1, 2]) * z[0] + np.cos(out[k - 1, 2]) * z[1],
            z[2],
        ])
        out[k, 2] = np.arctan2(np.sin(out[k, 2]), np.cos(out[k, 2]))
    return out

def ate(est: np.ndarray, gt: np.ndarray) -> float:
    """绝对轨迹误差（对齐首帧后 xy 的 RMS）。"""
    e = est - gt
    e[:, 0] -= e[0, 0]
    e[:, 1] -= e[0, 1]
    return float(np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1))))

def closure_error(est: np.ndarray, gt: np.ndarray) -> float:
    """终点闭合误差（米）：优化后回到出发点应贴合真值。

    这是回环优化最该看的指标。整条轨迹的 RMS（`ate`）在"单点回环、中段无约束"
    时**可能变大**：回环把首尾拉回真值，误差被重新分配到中段，这是位姿图的
    正确行为，不能当成回环失败。
    """
    e = est - gt
    e[:, 0] -= e[0, 0]
    e[:, 1] -= e[0, 1]
    return float(np.linalg.norm(e[-1, :2]))

def mid_error(est: np.ndarray, gt: np.ndarray) -> float:
    """中段（去掉首尾 10%）的平均位置误差（米）。"""
    e = est - gt
    e[:, 0] -= e[0, 0]
    e[:, 1] -= e[0, 1]
    d = np.linalg.norm(e[:, :2], axis=1)
    k = max(1, len(d) // 10)
    return float(d[k:-k].mean()) if len(d) > 2 * k else float(d.mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--radius", type=float, default=40.0)
    ap.add_argument("--noise", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--geo-max", type=float, default=0.12)
    ap.add_argument("--sem-max", type=float, default=0.22)
    ap.add_argument("--total-max", type=float, default=0.15)
    ap.add_argument("--search-radius", type=float, default=8.0,
                    help="几何候选搜索半径（米）；应 ≥ 回环判定距离")
    ap.add_argument("--loop-dist", type=float, default=7.0,
                    help="真值回环判定距离（米）；实测回访最近点约 1.8 m，取 7 m 含相邻帧")
    ap.add_argument("--window", type=int, default=30, help="滑动窗口大小（0=全量批优化）")
    ap.add_argument("--marginalize", type=int, default=10, help="边缘化最老的多少帧")
    ap.add_argument("--decoy", type=int, default=3,
                    help="语义混叠诱饵帧数（同语义、异结构，用于双门限消融）")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    gt, sem = synthetic_track(args.frames, args.radius, np.random.default_rng(args.seed + 1))
    odom = drift_odometry(gt, args.noise, rng)
    ate_before = ate(odom, gt)
    print(f"关键帧 {args.frames}  里程计漂移 σ={args.noise} m/帧  轨迹 ATE(优化前)={ate_before:.3f} m")

    # 真值真回环：序号差 ≥ min_gap 且真值距离 < loop_dist
    truth = {(i, j) for i in range(args.frames) for j in range(i + 20, args.frames)
             if np.linalg.norm(gt[i, :2] - gt[j, :2]) < args.loop_dist}
    print(f"真值回环 {len(truth)} 对（真值距离 < {args.loop_dist} m）")

    cfg = LoopCfg(radius=args.search_radius, yaw_max=40.0, min_gap=20,
                  geo_max=args.geo_max, sem_max=args.sem_max, total_max=args.total_max)
    kp_rng = np.random.default_rng(args.seed + 2)
    frames = []
    for k in range(args.frames):
        # 关键点保持**船体系**：这是激光看到的真实观测；回环时由 `LoopFrame.aligned_to`
        # 用位姿差对齐，而不是在生成阶段就作弊对齐。
        body = make_keypoints(gt[k], kp_rng)
        f = LoopFrame(idx=k, xy=(odom[k, 0], odom[k, 1]),
                      yaw_deg=float(np.degrees(odom[k, 2])),
                      key_xy=body,
                      sem_counts=sem[k] * 1000.0)
        frames.append(f.build(cfg))

    det = LoopDetector(cfg)
    loops = det.detect(frames)
    found = {(c.i, c.j) for c in loops}
    tp = found & truth
    prec = len(tp) / max(len(found), 1)
    rec = len(tp) / max(len(truth), 1)
    print(f"检出回环 {len(found)} 对；精确率 {prec * 100:.1f}%  召回率 {rec * 100:.1f}%"
          f"  正确 {len(tp)}/{len(truth)}")
    print(f"检测统计 {det.summary()}")

    # ---- 论文 §五(九)(4) 的回环消融：单一几何 / 单一语义 / 双门限 ----
    # 关键：不能只在"语义干净"的数据上比 —— 那样三种口径都是满分，证明不了双门限
    # 的价值。论文的动机是"重复岸壁/桥墩/泊位构筑物易造成误匹配"，所以这里注入
    # **语义混叠诱饵**：位置落在搜索半径内、六类语义与起点几乎相同，但看到的
    # 结构（几何）来自另一片水域。仅语义门限会被骗，仅几何/双门限应挡住。
    decoys = []
    sem0 = sem[0] * 1000.0
    sem_far = np.array([20.0, 600.0, 10.0, 10.0, 300.0, 40.0])
    dec_rng = np.random.default_rng(args.seed + 7)
    for k in range(args.decoy):
        # 两类诱饵各占一半：
        #  (a) 几何混叠：结构与起点几乎相同（同处取点），但六类语义完全不同
        #      → 仅几何门限被骗，仅语义/双门限可挡；
        #  (b) 语义混叠：六类语义与起点完全相同，但结构来自远处水域
        #      → 仅语义门限被骗，仅几何/双门限可挡。
        xy = odom[0, :2] + dec_rng.normal(0, 0.3, 2)
        if k % 2 == 0:
            # 几何混叠：结构同起点（同处取点），语义完全不同
            body, sv = make_keypoints(gt[0], dec_rng), sem_far
        else:
            # 语义混叠：语义同起点，结构是一条长直墙（与环形岸线的三角形分布明显不同）
            body = np.column_stack([np.linspace(-30.0, 30.0, 25),
                                    np.zeros(25)]) + dec_rng.normal(0, 0.05, (25, 2))
            sv = sem0
        decoys.append(LoopFrame(idx=args.frames + k, xy=(xy[0], xy[1]),
                                yaw_deg=float(np.degrees(odom[0, 2])),
                                key_xy=body, sem_counts=sv))
    frames_ab = frames + [f.build(LoopCfg(radius=args.search_radius)) for f in decoys]
    truth_ab = set(truth)                      # 诱饵对不在真值里 → 算误检
    ablation = {}
    for mode, name in (("geo", "仅几何门限"), ("sem", "仅语义门限"), ("dual", "双门限")):
        c2 = LoopCfg(radius=args.search_radius, yaw_max=40.0, min_gap=20,
                     geo_max=args.geo_max, sem_max=args.sem_max,
                     total_max=args.total_max, gate_mode=mode)
        d2 = LoopDetector(c2)
        ls = d2.detect(frames_ab)              # 同一批候选，只换确认口径
        f2 = {(c.i, c.j) for c in ls}
        p2 = len(f2 & truth_ab) / max(len(f2), 1)
        r2 = len(f2 & truth_ab) / max(len(truth_ab), 1)
        ablation[mode] = dict(name=name, found=len(f2), precision=p2, recall=r2,
                              stats=d2.summary())
        print(f"  [{name}] 检出 {len(f2)} 对，精确率 {p2 * 100:.1f}%，召回率 {r2 * 100:.1f}%")

    graph = PoseGraph(odom, GraphCfg())
    graph.add_odometry()
    for c in loops:
        # 回环约束用"观测到的相对位姿"（真值），模拟回环 ICP 的测量结果；
        # 检测错的边会把轨迹拉歪 —— 正是要看的鲁棒性。
        graph.add_loop(c.i, c.j, between(gt[c.i], gt[c.j]), weight=1.0)
    graph.optimize()
    err_after = ate(graph.poses, gt)
    cl_before, cl_after = closure_error(odom, gt), closure_error(graph.poses, gt)
    mid_before, mid_after = mid_error(odom, gt), mid_error(graph.poses, gt)
    print(f"优化 {graph.n_iter} 次：chi2 {graph.summary()['chi2_start']:.3f} → "
          f"{graph.summary()['chi2_final']:.3f}")
    print(f"  终点闭合误差 {cl_before:.3f} → {cl_after:.3f} m")
    print(f"  中段平均误差 {mid_before:.3f} → {mid_after:.3f} m（单点回环会把误差重新分配到中段）")
    print(f"  整体 RMS ATE {ate_before:.3f} → {err_after:.3f} m")

    # ---- 滑动窗口 + 边缘化（论文"滑动窗口因子图，LM、边缘化、FEJ"）----
    # 固定滞后平滑的正确做法：窗口 = 最近 W 帧；窗口外的帧用 Schur 补**全部**
    # 边缘化掉，把它们的约束（含回环边）折成压在窗口上的稠密先验。
    # 注意不能"只固定不边缘化"，那样会切断锚定（实测把闭合从 0.005 m 拉坏到 36 m）。
    W = int(args.window) if args.window > 0 else len(odom)
    W = max(3, min(W, len(odom) - 2))
    sw = PoseGraph(odom.copy(), GraphCfg(window=W))
    sw.add_odometry()
    for c in loops:
        sw.add_loop(c.i, c.j, between(gt[c.i], gt[c.j]), weight=1.0)
    sw.optimize()
    keep_before = np.asarray(sw.frame_ids)
    ate_sw_before = float(np.sqrt(np.mean(np.sum(
        (sw.poses[:, :2] - gt[keep_before, :2]) ** 2, axis=1))))
    # 边缘化 1..(n-W-1)，保留第 0 帧（固定基准）与最近 W 帧
    marg_set = list(range(1, max(1, len(sw.poses) - W)))
    if marg_set:
        sw.marginalize(marg_set)
        sw.optimize()
    keep_after = np.asarray(sw.frame_ids)
    ate_sw_after = float(np.sqrt(np.mean(np.sum(
        (sw.poses[:, :2] - gt[keep_after, :2]) ** 2, axis=1))))
    # 公平基线：同一位姿子集上做全量批优化（`graph` 已含全部 120 位姿）
    ate_full_kept = float(np.sqrt(np.mean(np.sum(
        (graph.poses[keep_after, :2] - gt[keep_after, :2]) ** 2, axis=1))))
    print(f"滑窗(window={W}) + 边缘化({len(marg_set)} 帧)：剩余 {len(sw.poses)} 位姿，"
          f"先验 {0 if sw._prior_H is None else sw._prior_H.shape[0]} 维")
    print(f"  窗口内 ATE：全量批优化 {ate_full_kept:.3f} m vs 滑窗+边缘化 {ate_sw_after:.3f} m")

    out = dict(dataset="synthetic", frames=args.frames, radius=args.radius,
               noise=args.noise, seed=args.seed,
               ate_before=ate_before, ate_after=err_after,
               closure_before=cl_before, closure_after=cl_after,
               mid_before=mid_before, mid_after=mid_after,
               truth_loops=len(truth), found=len(found),
               precision=prec, recall=rec,
               ablation=ablation,
               sliding_window=dict(window=W, marginalized=len(marg_set),
                                   n_poses=len(sw.poses),
                                   ate_window_before=ate_sw_before,
                                   ate_after=ate_sw_after,
                                   ate_full_batch=ate_full_kept),
               loop_pairs=[c.as_row() for c in loops], detector=det.summary(),
               graph=graph.summary())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"输出 {args.out}")

if __name__ == "__main__":
    main()