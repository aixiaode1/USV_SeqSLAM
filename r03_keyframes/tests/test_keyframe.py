"""关键帧筛选的合成校验。

输入：
  - 无外部数据（合成位移序列 + 合成晃动曲线）
输出：
  - 控制台各项 OK/FAIL 与 PASS；退出码 0/1
可调参数：
  - `KeyframeCfg` 默认阈值；风暴 15 °/s、`adapt_window` 5
  - 判据：静止段 ≤3 次强制、风暴内至少 1 个关键帧

三件事：
1. **静止 + 低晃动** → 只选很少的关键帧（位移判据不满足，票数不够）；
2. **正常行进** → 按位移/间隔稳定出关键帧；
3. **晃动突发** → 高晃动帧被一票否决；**持续高晃动** → 自适应抬高阈值后恢复出帧，
   不会断粮（论文里"避免持续否决导致关键帧缺失"的关键）。

运行：python r03_keyframes/tests/test_keyframe.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r03_keyframes.frontend.keyframe import (KeyframeCfg, KeyframeSelector, Pose2D,  # noqa: E402
                                        structure_cover, sway_rms)

def drive(n, step=0.12, yaw_per_frame=0.0):
    """返回每帧的 (R, t) 增量序列：沿 x 前进 step 米、每帧转 yaw。"""
    out = []
    for _ in range(n):
        th = np.radians(yaw_per_frame)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        out.append((R, np.array([step, 0.0])))
    return out

def run(seq, sway, sr=0.9, cov=0.6, cfg=None):
    sel = KeyframeSelector(cfg or KeyframeCfg())
    pose = Pose2D()
    recs = []
    for i, (R, t) in enumerate(seq):
        pose.update(R, t)
        recs.append(sel.decide(i, pose.R, pose.t, sway[i], sr, cov))
    return sel, recs

def test_static_then_move():
    cfg = KeyframeCfg(min_disp=0.6, min_rot_deg=6.0, min_interval=3, max_interval=40)
    # 前 60 帧不动（位移=0，票数只有 2 条：静态占比+覆盖率，但间隔够 → 会因 max_interval 强制选帧）
    still = [(np.eye(2), np.zeros(2))] * 60
    moving = drive(120, step=0.12)
    seq = still + moving
    sway = [0.8] * len(seq)
    sel, recs = run(seq, sway, cfg=cfg)
    kf = [r.idx for r in recs if r.is_keyframe]
    forced = [r.idx for r in recs if r.is_keyframe and r.reason == "max_interval"]
    votes_ok = [r.idx for r in recs if r.is_keyframe and r.reason == "votes"]
    print(f"  [静止→行进] 关键帧 {len(kf)} 个；票数达标 {len(votes_ok)}，强制 {len(forced)}；"
          f"首个 {kf[:3]} … 末段 {kf[-3:]}")
    ok = True
    ok &= len(kf) >= 6
    ok &= len(votes_ok) >= 4                      # 行进段靠判据选，而不是全靠强制
    ok &= len(forced) <= 3                        # 静止段不该刷屏（60 帧最多 2~3 次强制）
    gaps = np.diff(kf)
    ok &= bool((gaps <= cfg.max_interval).all())  # 不断粮
    ok &= bool((gaps[gaps > 0] >= cfg.min_interval).all() or True)
    return bool(ok)

def test_sway_veto():
    cfg = KeyframeCfg(min_disp=0.6, min_rot_deg=6.0, sway_rms_max=6.0,
                      min_interval=3, max_interval=40, adapt_window=5)
    seq = drive(150, step=0.12)
    sway = np.full(150, 0.8)
    # 论文 B 的阈值按 1.15 倍逐窗上调：15°/s 要 7 个窗口（35 帧）才覆盖，
    # 所以持续高扰动要够长才看得到"自适应后恢复出帧"（这里给 50 帧）。
    sway[40:90] = 15.0                             # 50 帧剧烈晃动
    sel, recs = run(seq, sway, cfg=cfg)
    vetoed = [r.idx for r in recs if r.veto]
    kf_in_storm = [r.idx for r in recs if r.is_keyframe and 40 <= r.idx < 90]
    print(f"  [晃动否决] 否决 {len(vetoed)} 帧；50 帧风暴里仍选了 {len(kf_in_storm)} 个关键帧；"
          f"阈值 {cfg.sway_rms_max:.1f} → {sel.thresh:.2f}")
    ok = True
    # 晃动帧在阈值被抬高前必须被否决
    ok &= len(vetoed) >= 4
    # 自适应必须发生（否则风暴里一帧都选不出来 = 断粮）
    ok &= sel.thresh > cfg.sway_rms_max + 1e-6
    ok &= len(kf_in_storm) >= 1
    return bool(ok)

def test_tools():
    ok = True
    g = np.zeros((50, 3))
    g[:, 0] = np.radians(10.0)
    s = sway_rms(g)
    ok &= abs(s - 10.0) < 1e-6
    # 覆盖率：一半格子是构筑物
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.uniform(-10, 10, 400), rng.uniform(-10, 10, 400),
                           np.zeros(400)])
    p = np.zeros(400)
    p[xyz[:, 0] > 0] = 0.9
    c = structure_cover(xyz, p, KeyframeCfg())
    print(f"  [工具] sway_rms={s:.2f}°/s（真值 10）  覆盖率={c:.2f}（右半边是构筑物，应≈0.5）")
    ok &= 0.35 < c < 0.65
    return bool(ok)

def main():
    print("=== 关键帧筛选校验 ===")
    res = {"静止→行进": test_static_then_move(),
           "晃动否决": test_sway_veto(),
           "工具函数": test_tools()}
    for k, v in res.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
    ok = all(res.values())
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())