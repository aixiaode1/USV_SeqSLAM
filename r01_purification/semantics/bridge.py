# -*- coding: utf-8 -*-
"""桥梁识别：**横在水面上方、横穿整条水道的那一条水平带**。

用户给的定义：桥就是横跨水面的那层东西。这批点云很稀（每帧 7000 点，2.5 m 块
平面度中位 0.09、p90 只有 0.47），**局部平面度根本测不出来**，所以不能靠"拟合平面"
或"薄板聚类"——那条路只会把两侧树冠捞上来（树冠法向乱，也会出现大量近水平节点）。

改成沿航道的**剖面扫描**，只依赖"回波分布"，不依赖法向：

1. 用 ``water_region`` 给出航道方向与两侧岸壁线，建立 (u 沿航道, v 横跨航道) 坐标；
2. 沿航道按 ``BRIDGE_SLICE`` 切片，只看**水面带里、水面以上**的回波；
3. 每个切片算两个量：
   * ``cover``：横跨方向 1 m 格被占满的比例——桥要横穿整条水道，接近 100%；
     树冠只在两岸边缘占几格，通常 10~35%；
   * ``flat``：这些点的竖向跨度（p5–p95）——桥是一层，1~2 m；树冠 3~7 m。
4. ``cover ≥ BRIDGE_COVER`` 且 ``flat ≤ BRIDGE_FLAT`` 且点数够，就算"桥断面"；
   连续 ``BRIDGE_MIN_RUN`` 个切片都成立 → 一座桥。

输出每座桥的：沿航道位置区间、桥面高度、净空、横向跨度和覆盖比例、以及落在桥面上的
原始点索引（用来导出 PLY / 画图）。

桥墩不在这里判：桥墩是"桥面下方的竖直支撑物"，拿到桥面位置后再由 ``rules`` 定。
"""

from __future__ import annotations

import numpy as np

# ==== 可调参数 ====
BRIDGE_SLICE = 2.0          # 沿航道切片厚度（米）
BRIDGE_VBIN = 1.0           # 横跨方向分格（米）
BRIDGE_COVER = 0.75         # 横跨覆盖比例下限（桥要横穿整条水道）
BRIDGE_FLAT = 2.5           # 竖向跨度上限（米）：一层板 1~2 m，树冠 3~7 m
BRIDGE_MIN_PTS = 40         # 一个切片至少这么多回波
BRIDGE_CLEAR_MIN = 2.0      # 桥底离水面至少多高（米）
BRIDGE_CLEAR_MAX = 25.0
BRIDGE_MIN_RUN = 1          # 连续多少个切片成立才算一座桥（桥常常只在一两片里可见）
BRIDGE_ZBAND = 1.5          # 取桥面点时的竖向半宽（米）


def _axes(region: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    n = np.asarray(region["axis"]["normal"], float)
    t = np.array([-n[1], n[0]])
    return t, n, float(region["axis"]["v_right"]), float(region["axis"]["v_left"])


def water_over_mask(xyz: np.ndarray, region: dict | None) -> np.ndarray:
    """哪些点的 (x, y) 落在水面格里（即"在水面上方"）。"""
    xyz = np.asarray(xyz, float)
    m = np.zeros(len(xyz), bool)
    if not region or not region.get("n_cells"):
        return m
    wm, lo, c = region["mask"], region["lo"], region["cell"]
    ij = np.floor(xyz[:, :2] / c).astype(int) - lo
    ok = ((ij[:, 0] >= 0) & (ij[:, 1] >= 0)
          & (ij[:, 0] < wm.shape[0]) & (ij[:, 1] < wm.shape[1]))
    m[ok] = wm[ij[ok, 0], ij[ok, 1]]
    return m


def detect_bridges(xyz: np.ndarray, water_z: float, region: dict | None = None,
                   exclude: np.ndarray | None = None,
                   slice_m: float = BRIDGE_SLICE,
                   cover: float = BRIDGE_COVER, flat: float = BRIDGE_FLAT,
                   min_pts: int = BRIDGE_MIN_PTS,
                   clear_min: float = BRIDGE_CLEAR_MIN,
                   clear_max: float = BRIDGE_CLEAR_MAX,
                   min_run: int = BRIDGE_MIN_RUN) -> list[dict]:
    """识别桥。返回每座桥的字典（位置区间、桥面高度、净空、横向覆盖、点索引）。"""
    xyz = np.asarray(xyz, float)
    if len(xyz) < 64 or not region or not region.get("axis"):
        return []
    t, n, vr, vl = _axes(region)
    width = vl - vr
    if width < 3.0:
        return []
    over = water_over_mask(xyz, region)
    if exclude is not None and len(exclude) == len(over):
        over &= ~np.asarray(exclude, bool)
    if over.sum() < 3 * min_pts:
        return []
    uv = xyz[:, :2] @ np.vstack([t, n]).T
    zr = xyz[:, 2] - float(water_z)

    u = uv[:, 0]
    v = uv[:, 1]
    nb = max(3, int(np.ceil(width / BRIDGE_VBIN)))
    edges = np.linspace(vr, vl, nb + 1)
    u_lo, u_hi = np.floor(u.min() / slice_m), np.ceil(u.max() / slice_m)
    ok_slices = {}
    for k in range(int(u_lo), int(u_hi) + 1):
        s = over & (u >= k * slice_m) & (u < (k + 1) * slice_m) & (zr >= clear_min) & (zr <= clear_max)
        if s.sum() < min_pts:
            continue
        h, _ = np.histogram(v[s], bins=edges)
        cov = float((h > 0).mean())
        sp = float(np.percentile(zr[s], 95) - np.percentile(zr[s], 5))
        if cov >= cover and sp <= flat:
            ok_slices[k] = dict(cover=cov, flat=sp, z=float(np.median(zr[s])), n=int(s.sum()))

    bridges = []
    for run in _runs(sorted(ok_slices)):
        if len(run) < min_run:
            continue
        zc = np.median([ok_slices[k]["z"] for k in run])
        u0, u1 = run[0] * slice_m, (run[-1] + 1) * slice_m
        s = (over & (u >= u0) & (u < u1)
             & (np.abs(zr - zc) <= BRIDGE_ZBAND))
        idx = np.flatnonzero(s)
        if len(idx) < min_pts:
            continue
        vv = v[idx]
        bridges.append(dict(
            u_range=(float(u0), float(u1)),
            z_deck=float(zc),
            clearance=float(zc - np.percentile(zr[idx], 25)),
            span=float(vv.max() - vv.min()),
            cover=float(np.median([ok_slices[k]["cover"] for k in run])),
            flat=float(np.median([ok_slices[k]["flat"] for k in run])),
            n_slices=len(run), n_points=int(len(idx)), points=idx,
            v_range=(float(vv.min()), float(vv.max())),
            bbox=(float(xyz[idx, 0].min()), float(xyz[idx, 0].max()),
                  float(xyz[idx, 1].min()), float(xyz[idx, 1].max())),
        ))
    bridges.sort(key=lambda b: -b["n_points"])
    # 桥只有一座：取点最多的那一个整体，不把相邻的零碎结构也当桥
    return bridges[:1]


def _runs(keys: list[int]) -> list[list[int]]:
    """把连续的切片号分成一段一段。"""
    out, cur = [], []
    for k in keys:
        if cur and k != cur[-1] + 1:
            out.append(cur)
            cur = []
        cur.append(k)
    if cur:
        out.append(cur)
    return out