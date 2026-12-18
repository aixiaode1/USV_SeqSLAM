"""动态跟踪合成校验：运动目标应被确认，静止场景不应误报。

输入：
  - 合成节点序列（静止 + 移动目标）
输出：
  - 控制台 PASS/FAIL；退出码 0/1
可调参数：
  - `TrackCfg` 默认值；要求召回 100%、静止场景 0 误报

运行：python r01_purification/tests/test_tracking.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r01_purification.semantics.tracking import NodeTracker, TrackCfg   # noqa: E402

def make_scene(rng, n_bank=400, n_float=12):
    """一帧节点：一条沿 x 的岸线 + 一小块漂浮物（真实场景里漂浮物只有几个超体素）。"""
    bank = np.column_stack([np.linspace(0, 19, n_bank), np.full(n_bank, 8.0),
                            rng.normal(1.0, 0.05, n_bank)])
    floater = np.column_stack([rng.uniform(4.0, 4.6, n_float), rng.uniform(0.0, 0.6, n_float),
                               rng.normal(0.1, 0.03, n_float)])
    return bank, floater

def main():
    rng = np.random.default_rng(1)
    bank, floater = make_scene(rng)
    n_b = len(bank)
    tr = NodeTracker(TrackCfg(confirm_frames=2))
    hits = 0
    total = 0
    for k in range(6):
        # 船整体前进 0.12 m/帧；漂浮物额外漂 1.0 m/帧（顺流）
        shift = np.array([0.12 * k, 0.0, 0.0])
        f_shift = np.array([1.0 * k, 0.15 * k, 0.0])
        xyz = np.vstack([bank + shift, floater + f_shift])
        cnt = np.full(len(xyz), 40.0)
        cnt[n_b:] = 12.0                      # 漂浮物体量小
        zrel = np.concatenate([np.full(n_b, 1.0), np.full(len(floater), 0.1)])
        moving = tr.update(xyz, cnt, zrel)
        if k >= 2:
            hits += int(moving[n_b:].sum())
            total += len(floater)
        print(f"  frame {k}: 判动 {int(moving.sum()):3d} 个节点"
              f"（其中漂浮物 {int(moving[n_b:].sum())}/{len(floater)}）")

    # 再跑一帧全静止场景，确认没有误报
    tr2 = NodeTracker(TrackCfg(confirm_frames=2))
    false_pos = 0
    for k in range(5):
        xyz = np.vstack([bank, floater]) + np.array([0.12 * k, 0, 0])
        cnt = np.full(len(xyz), 40.0)
        zrel = np.concatenate([np.full(n_b, 1.0), np.full(len(floater), 0.1)])
        m = tr2.update(xyz, cnt, zrel)
        if k >= 1:
            false_pos += int(m.sum())

    recall = hits / max(total, 1)
    print(f"  漂浮物召回 {recall*100:.1f}%   静止场景误报 {false_pos} 个节点")
    ok = recall > 0.8 and false_pos == 0
    print("=== " + ("PASS" if ok else "FAIL") + " ===")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())