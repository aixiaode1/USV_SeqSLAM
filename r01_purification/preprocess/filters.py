"""点云规格门限：自反射、超量程、仰角越界、水面带/水下分层。

输入：
  - `(N,3)` 去畸变后的点 `xyz`；可选 `GateConfig`
输出：
  - `keep` 布尔掩码与 `label` 数组（LABEL_KEEP/WATER/BELOW/OUT_OF_SPEC）
  - `estimate_water_height()` 返回水面高度 z
可调参数：
  - `r_min` 1.2 m（自反射，实测回波在 0.9~0.98 m）
  - `r_max` 70 m；`elev_min_deg` −7；`elev_max_deg` 52
  - `water_band` 1.0 m（水面层半厚）；`below_band` 1.0 m（水下判定）
  - `water_z` None = 自适应估计；给数值则强制
  - `drop_water=False`：**默认不预先剔除水面**（它是待识别的语义类）

数据侧经验（docs/数据说明.md）：
- 1.28% 的点在 0.9~0.98 m 环上、仰角 ~83°，是雷达支架自反射 → ``r < 1.2 m`` 一刀切；
- 有效视场仰角 −7°~+52°，规格保证 70 m；
- ``z ≈ 0`` 就是水面/码头面；水面镜面反射导致远处几乎无回波。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 点级过滤标签（与数据集既有 *_bg.csv 口径一致，便于交叉核对）
LABEL_KEEP = 0
LABEL_WATER = 2
LABEL_BELOW = 4
LABEL_OUT_OF_SPEC = 3

@dataclass
class GateConfig:
    r_min: float = 1.2
    r_max: float = 70.0
    elev_min_deg: float = -7.0
    elev_max_deg: float = 52.0
    water_band: float = 1.0        # 水面层半厚（米）
    below_band: float = 1.0        # 水面以下判定

def spherical(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """直角坐标 -> (斜距, 方位角, 仰角)，角度为弧度。"""
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    r = np.linalg.norm(p, axis=1)
    az = np.arctan2(p[:, 1], p[:, 0])
    el = np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))
    return r, az, el

def self_mask(xyz: np.ndarray, r_min: float = 1.2) -> np.ndarray:
    """支架自反射掩膜：``True`` 表示有效点。"""
    r = np.linalg.norm(np.asarray(xyz, dtype=np.float64).reshape(-1, 3), axis=1)
    return r >= r_min

def estimate_water_height(xyz: np.ndarray, water_band: float = 1.0,
                          r_max: float = 45.0, bin_size: float = 0.05,
                          z_range: tuple[float, float] = (-3.0, 3.0)) -> tuple[float, float]:
    """由 z 直方图主峰估计本帧水面高度，返回 ``(water_z, 置信度)``。

    置信度 = 主峰带内的点数占比（水面回波越密集越可信）。
    6666 的近场 4~7 m 环里一个点都没有（水面镜面反射），所以走全局直方图而不是近场环。
    """
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return 0.0, 0.0
    r = np.linalg.norm(p, axis=1)
    sel = p[(r < r_max) & (p[:, 2] > z_range[0]) & (p[:, 2] < z_range[1]), 2]
    if len(sel) < 200:
        return 0.0, 0.0
    edges = np.arange(z_range[0], z_range[1] + bin_size, bin_size)
    hist, _ = np.histogram(sel, bins=edges)
    k = np.ones(3) / 3.0
    smooth = np.convolve(hist.astype(np.float64), k, mode="same")
    i = int(np.argmax(smooth))
    water_z = float(edges[i] + bin_size / 2.0)
    conf = float(hist[max(i - 2, 0):i + 3].sum() / max(len(sel), 1))
    return water_z, conf

def classify_height(xyz: np.ndarray, water_z: float, cfg: GateConfig
                    ) -> tuple[np.ndarray, np.ndarray]:
    """L2 分层：返回 ``(labels, keep_mask)``。水面层与水面以下不参与语义/SLAM。"""
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    z_rel = p[:, 2] - water_z
    labels = np.full(len(p), LABEL_KEEP, dtype=np.int8)
    labels[np.abs(z_rel) <= cfg.water_band] = LABEL_WATER
    labels[z_rel < -cfg.below_band] = LABEL_BELOW
    keep = labels == LABEL_KEEP
    return labels, keep

def spec_gate(xyz: np.ndarray, cfg: GateConfig | None = None,
              water_z: float | None = None, drop_water: bool = False) -> dict:
    """L0 规格门限 + L2 分层，返回掩膜、标签与统计。

    ``drop_water=False``（默认）时水面层点**保留**在输出里、只打标签 —— 因为
    "水面"本身就是要交给六类语义去判的一类，不能被前置规则偷偷删掉；
    ``drop_water=True`` 则退回传统的"几何背景过滤"口径，便于做对照实验。
    """
    cfg = cfg or GateConfig()
    p = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    r, az, el = spherical(p)
    el_deg = np.rad2deg(el)
    out_of_spec = ((r < cfg.r_min) | (r > cfg.r_max) |
                   (el_deg < cfg.elev_min_deg) | (el_deg > cfg.elev_max_deg))
    labels = np.full(len(p), LABEL_KEEP, dtype=np.int8)
    labels[out_of_spec] = LABEL_OUT_OF_SPEC
    if water_z is None:
        water_z, conf = estimate_water_height(p, cfg.water_band)
    else:
        conf = 1.0
    z_rel = p[:, 2] - water_z
    water = (np.abs(z_rel) <= cfg.water_band) & ~out_of_spec
    labels[water] = LABEL_WATER
    below = (z_rel < -cfg.below_band) & ~out_of_spec & ~water
    labels[below] = LABEL_BELOW
    keep = labels == LABEL_KEEP
    if not drop_water:
        keep = keep | water
    return dict(labels=labels, keep=keep, water_z=float(water_z), water_conf=conf,
                r=r, az=az, el=el, z_rel=z_rel)

def boundary_hollow_below(points: np.ndarray, footprint: float = 1.0,
                          height_gate: float = 1.5) -> float:
    """"脚下是否悬空"：XY 栅格内低于 ``height_gate`` 的回波占比（越小越悬空）。

    论文用它判桥（桥下是水，几乎没有回波）。用于语义规则里的桥墩/泊位区分。
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return 1.0
    xy = np.floor(p[:, :2] / footprint).astype(np.int64)
    key = xy[:, 0] * 100003 + xy[:, 1]
    below = p[:, 2] < height_gate
    uniq_all = np.unique(key)
    uniq_below = np.unique(key[below])
    return float(len(uniq_below) / max(len(uniq_all), 1))