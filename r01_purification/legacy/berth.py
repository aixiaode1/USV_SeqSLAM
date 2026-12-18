"""泊位构筑物（类 4）判据——**当前停用**，由 `rules.USE_BERTH` 控制是否调用。

输入：
  - 单个竖直面片（1 m 超体素聚合出来的 patch）的统计量：`near_water`（是否临水）、
    `ext`（沿水流方向的跨度）、`zmin`/`zmax`（下沿/上沿高度，船体系）
  - `RuleCfg`（用 `bank_min_ext` / `berth_touch_zmin` / `berth_max_top` 三个门限）
输出：
  - `is_berth(...) -> bool`
可调参数：
  - `Reason`：为什么停用，见下

停用原因（2026-12 实测）：
  旧版按"跨度 ≥12 m 切泊位、≥8 m 判桥墩"一刀切，结果把 8.9%~16.6% 的点塞进泊位，
  置信度全是 0.45，而两条航次的岸壁类直接是 0%——说明切错了，不是切粗了。
  改成"临水 + 尺度不大 + 下沿接水"之后仍然核实不到位（`7777` 的长驳岸被误判成泊位），
  于是整体搁置：`USE_BERTH=False` 时这类一律回落"其他"，不参与净化，也就不可能误删。
  重开条件：拿到人工标注的泊位样本，把 `berth_max_top`（低矮构筑物 4 m 上限）和
  `bank_min_ext`（岸壁最小跨度）按样本分开标定，再打开开关重跑 `r01_purification/tests/test_semantic_spatial.py`。
"""

from __future__ import annotations

def is_berth(near_water: bool, ext: float, zmin: float, zmax: float, cfg) -> bool:
    """临水 + 跨度不大 + 下沿接水 + 上沿不高（泊位是低矮构筑物，10 m 高的墙是岸壁）。

    参数顺序与 `rules.vertical_roles` 里的 patch 统计量一致；`cfg` 是 `RuleCfg`。
    """
    return bool(near_water
                and ext < cfg.bank_min_ext
                and zmin <= cfg.berth_touch_zmin
                and zmax <= cfg.berth_max_top)