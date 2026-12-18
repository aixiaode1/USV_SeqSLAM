"""几何规则伪标签（可审计的「教师」）：水面/岸壁/桥墩/泊位/植被，动态类不在此处判。

输入：
  - `SupervoxelSet`（节点统计、节点 k-NN 图、超体素点数）
  - 可选 `water_z`（水面高度；不给就由 zrel 反算）
输出：
  - `node_labels`、`node_conf`、`reason`、`primitive`；`CLASS_NAMES`、`PURGE_CLASSES`
可调参数：
  - `RuleCfg` 分四组：水面拟合 / 竖直面片 / 水平板 / 植被
  - 关键几项：`water_band_px`（带宽随距离放大）、`patch_n_dot`（面片生长的法向一致度）、
    `bank_min_ext`（岸壁最小延伸）、`near_water_ratio`（"临水"的比例门限）

类别编号与数据集既有标注口径一致（``*_features.csv`` 的 label 列）：
    0 其他/保留   1 水面   2 岸壁   3 桥墩(含桥体)   4 泊位构筑物   5 植被   6 动态漂浮物

与第一版的差别（依据 ``outputs/stats_semantics.json`` 的体检结果）：

1. **水面**改成"对低处节点稳健拟合一个可倾斜的水面平面 + 距离自适应带宽"。
   远处激光束斑大、法向噪声大，固定 ±1 m 窗口必然漏判；带宽随距离线性放大
   （``0.02·r + 0.03``，下限 0.12 m）。另加**结构保护**：竖直节点贴根 1 m 内的
   "水面点"改为保留，避免把岸壁根部/码头台阶当水删掉（实测这类误删占 2.4–2.8%）。
2. **岸壁/泊位/桥墩**不再用"12 m 跨度"一刀切。实测那套判据把 8.9–16.6% 的点塞进
   泊位、置信度全是 0.45，而岸壁在两条航次里直接是 0%。现在先做**竖直面片**
   （按节点 k-NN 图区域生长，法向一致 + 高度连续），再按物理角色判：
   头顶有板且孤立 → 桥墩；顶部有平台 → 泊位；长而不带平台 → 岸壁；
   角色不明的竖直节点**留在"其他"**，不再硬塞进泊位。
3. 面片生长复用 `sv.nbr` 节点图、邻接一次算成 CSR，不再对全帧竖直节点
   重建 9-NN + 并查集（顺带把每帧耗时降下来）。

动态漂浮物仍然不在这里判（时序属性，见 ``tracking.NodeTracker``）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .supervoxel import NODE_STAT_NAMES
from ..legacy.berth import is_berth        # 停用中的泊位判据（USE_BERTH 控制）

# ============================ 可调参数（只改这一段） ============================
# ---- 水面 ----
# 水面 = 两侧岸壁线之间的空洞，由 r01_purification/semantics/water.py 给出；
# 本文件不再自己拟合水面平面（旧的"低处水平点"模型已废弃）。

# ---- 竖直面片 ----
VERT_NZ = 0.55               # |nz| 小于它算竖直
VERT_MIN_DZ = 0.6
VERT_MIN_ZREL = 0.5
PATCH_N_DOT = 0.70           # 生长：法向 |n·n'| 下限
PATCH_MAX_XY = 3.0
PATCH_MAX_DZ = 2.0
PATCH_MIN_NODES = 3          # 少于这么多个节点的面片丢弃
PATCH_MIN_PTS = 6            # 面片最少点数（少于它不进结构类，避免单点碎片成片）
PATCH_KNN = 10               # 面片生长用的近邻数
NEAR_WATER_XY = 3.0          # 判"临水"：与水面节点的水平距离（水面点稀疏，2 m 太紧）
NEAR_WATER_TOUCH_DZ = 1.5    # 判"临水"：节点自己必须够到水面以上这个高度以内
NEAR_WATER_RATIO = 0.35      # 面片内临水节点占比达到它才算临水
TOP_PLATFORM_DZ = (0.10, 1.5)   # 顶部平台高度窗（面片上沿往上）
UNDER_SLAB_DZ = (-0.5, 6.0)     # 头顶有板的高度窗（下界取负：桥墩顶就是桥面底面）
SLAB_XY = 2.5
BANK_MIN_EXT = 6.0           # 岸壁最小延伸长度（米）
BANK_TOUCH_ZMIN = 1.0        # 岸壁下沿必须在这个高度以内（相对水面，米）
PIER_MIN_HRANGE = 2.0        # 桥墩最小竖向跨度（米）：必须是一根柱子，不是碎块
# 桥面：成片的大块水平板（判桥墩用）
DECK_MIN_ZREL = 4.0          # 桥面最低高度（相对水面，米）
DECK_MIN_NODES = 12          # 一块桥面至少多少个连通节点（1 m 格 → 约 12 m²）
DECK_LINK_XY = 2.0           # 桥面连通半径（米）
DECK_LAYER_DZ = 1.5          # 按高度分层，不同层的板不连成一块
DECK_QUERY_XY = 3.0          # 在桥墩质心周围多大范围里找桥面
DECK_WATER_MARGIN = 1.0      # 判"桥横在水面上"时桥面外框的放宽量（米）
DECK_MIN_WATER_NODES = 3     # 桥面正下方至少要有这么多个水面节点，否则是屋顶不是桥
PIER_DECK_GAP = (0.0, 1.5)   # 桥墩顶到桥面底的间隙窗（米）
PIER_BELOW_DECK = 0.5        # 桥墩最低点必须比桥面底面再低这么多（米）
BERTH_TOUCH_ZMIN = 1.5       # 泊位下沿必须接水
BERTH_MAX_TOP = 4.0          # 泊位上沿不能太高（泊位是低矮构筑物，10 m 高的墙是岸壁不是泊位）
USE_BERTH = False            # 泊位识别暂时搁置：False 时这一类全部回落"其他"，不参与净化

# ---- 水平板（桥面）----
BRIDGE_MIN_ZREL = 1.8
SLAB_NZ = 0.60
HOLLOW = 0.45
BRIDGE_MIN_SPAN = 8.0

# ---- 植被 ----
VEG_SCATTER = 0.22
VEG_MIN_ZREL = 0.6
VEG_MIN_PLANARITY = 0.55
VEG_GREEN = 0.28             # 视频绿色富余度门限（render 模式恒 0，不生效）
# 树冠在 1 m 体素里平均只有 2 个点，dz 中位数 0.07 m，"dz > 0.8" 永远不成立，
# 所以原来的几何植被判据在实测数据上几乎不触发。改成邻域柱状统计：
# 树冠 = "又高、又不是一个平面"；岸壁/建筑 = "一个平面"。2.5 m 尺度上两者分得很开
# （实测：树冠平面度 0.12、竖向跨度 4.3 m；墙 0.51、0.6 m）。
VEG_COL_R = 2.5              # 邻域半径（米）
VEG_COL_MIN_N = 6            # 邻域内至少多少个节点
VEG_COL_PLANARITY = 0.35     # 邻域平面度低于它 → 不成平面
VEG_COL_MIN_HEIGH = 2.0      # 邻域内点的竖向跨度至少这么高（米）
VEG_COL_MIN_ZREL = 1.5       # 柱底至少离水面这么高（米）

# ---- 通用 ----
MIN_POINTS = 5               # 节点最少点数（低于它不参与判定）
WATER_MIN_PTS = 2            # 水面节点最少点数：1 m 体素里水面只有 2~3 个点，用 5 会漏掉七成水面
UNKNOWN_CONF = 0.30          # "角色不明"节点给的置信度
# ==============================================================================


CLASS_NAMES = {
    0: "其他/保留",
    1: "水面",
    2: "岸壁",
    3: "桥墩",
    4: "泊位构筑物",
    5: "植被",
    6: "动态漂浮物",
}
PURGE_CLASSES = (1, 5, 6)          # 语义净化要剔除的类别

_IDX = {n: i for i, n in enumerate(NODE_STAT_NAMES)}


@dataclass
class RuleCfg:
    """默认值全部取自文件顶部的常量，改一处即可。"""

    # ---- 水面 ----
    # 水面参数已移出：见 water.py 顶部的 WATER_* 常量

    # ---- 竖直面片 ----
    vert_nz: float = VERT_NZ
    vert_min_dz: float = VERT_MIN_DZ
    vert_min_zrel: float = VERT_MIN_ZREL
    patch_n_dot: float = PATCH_N_DOT
    patch_max_xy: float = PATCH_MAX_XY
    patch_max_dz: float = PATCH_MAX_DZ
    patch_min_nodes: int = PATCH_MIN_NODES
    patch_min_pts: int = PATCH_MIN_PTS
    patch_knn: int = PATCH_KNN
    near_water_xy: float = NEAR_WATER_XY
    near_water_touch_dz: float = NEAR_WATER_TOUCH_DZ
    near_water_ratio: float = NEAR_WATER_RATIO
    top_platform_dz: tuple[float, float] = TOP_PLATFORM_DZ
    under_slab_dz: tuple[float, float] = UNDER_SLAB_DZ
    slab_xy: float = SLAB_XY
    bank_min_ext: float = BANK_MIN_EXT
    bank_touch_zmin: float = BANK_TOUCH_ZMIN
    pier_min_hrange: float = PIER_MIN_HRANGE
    deck_min_zrel: float = DECK_MIN_ZREL
    deck_min_nodes: int = DECK_MIN_NODES
    deck_link_xy: float = DECK_LINK_XY
    deck_layer_dz: float = DECK_LAYER_DZ
    deck_query_xy: float = DECK_QUERY_XY
    deck_water_margin: float = DECK_WATER_MARGIN
    deck_min_water_nodes: int = DECK_MIN_WATER_NODES
    pier_deck_gap: tuple[float, float] = PIER_DECK_GAP
    pier_below_deck: float = PIER_BELOW_DECK
    berth_touch_zmin: float = BERTH_TOUCH_ZMIN
    berth_max_top: float = BERTH_MAX_TOP

    # ---- 水平板 ----
    bridge_min_zrel: float = BRIDGE_MIN_ZREL
    slab_nz: float = SLAB_NZ
    hollow: float = HOLLOW
    bridge_min_span: float = BRIDGE_MIN_SPAN

    # ---- 植被 ----
    veg_scatter: float = VEG_SCATTER
    veg_min_zrel: float = VEG_MIN_ZREL
    veg_min_planarity: float = VEG_MIN_PLANARITY
    veg_green: float = VEG_GREEN
    veg_col_planarity: float = VEG_COL_PLANARITY
    veg_col_min_height: float = VEG_COL_MIN_HEIGH
    veg_col_min_zrel: float = VEG_COL_MIN_ZREL

    min_points: int = MIN_POINTS
    water_min_pts: int = WATER_MIN_PTS


def _col(sv, name):
    return sv.node_stats[:, _IDX[name]]


def _vert_mask(sv, cfg: RuleCfg) -> np.ndarray:
    """竖直面 = 法向水平。

    这里**不看 dz**：`dz` 是"节点内点的高度跨度"，对扫描线点云它反映的是线间距
    （1 m 体素里中位只有 0.07 m），拿它当"竖不竖直"会把绝大多数竖直面筛掉，
    只剩近处线密的高墙——正是"岸壁浮在 5 m 高处"的来源。
    """
    return ((np.abs(_col(sv, "nz")) < cfg.vert_nz)
            & (_col(sv, "zrel_max") > cfg.vert_min_zrel))


# ---- 桥面 ----
WATER_LABEL_ZMAX = 0.25      # 水面点不会高过水面：只认水面以上这么多以内的回波
WATER_LABEL_ZMIN = -0.60     # 水面以下（涌浪/反射）允许多低
FLOAT_ZMAX = 2.0             # 水面带里、再高到这个高度的回波算"动态漂浮物"


def _bridge_deck_nodes(node_xyz: np.ndarray, bridges: list | None,
                       cfg: RuleCfg | None = None, region: dict | None = None,
                       nz: np.ndarray | None = None,
                       water_z: float | None = None) -> np.ndarray:
    """桥面节点：只取**水面上方**那一层，并且只保留一个连通整体。

    桥是横跨水面的一个整体（``bridge.detect_bridges`` 只给一座）。以前用
    外框 + ±2 m 高度窗去圈，会把两岸同一高度的房子也圈进来，图上就是
    "水两边各一簇红"。现在限制在两线之间，并只留最大连通块。
    """
    node_xyz = np.asarray(node_xyz, float)
    if not bridges:
        return np.zeros(len(node_xyz), bool)
    b = bridges[0]
    bb = b.get("bbox")
    if bb is None:
        return np.zeros(len(node_xyz), bool)
    # bbox 的字段顺序是 (xmin, xmax, ymin, ymax)。早先按 (xmin, ymin, xmax, ymax)
    # 去解析，框被放大成 33 m × 13 m，同一高度的岸边零散点就都被算成桥了。
    xmin, xmax, ymin, ymax = (float(v) for v in bb)
    # z_deck 是**相对水面**的高度，节点 z 是绝对高度，必须先换算
    z = float(b.get("z_deck", 0.0)) + (float(water_z) if water_z is not None else 0.0)
    inbox = ((node_xyz[:, 0] >= xmin) & (node_xyz[:, 0] <= xmax)
             & (node_xyz[:, 1] >= ymin) & (node_xyz[:, 1] <= ymax))
    slab = inbox & (np.abs(node_xyz[:, 2] - z) <= 1.5)
    if nz is not None:
        slab = slab & (np.abs(nz) > 0.35)    # 桥面是块面；竖直的岸边不是桥面
    deck = slab | _over_water(node_xyz, region, z, u_range=b.get("u_range"))
    # 桥墩：桥面正下方、从水面长上来的那些竖直支撑，和桥面连成一个整体
    sup = inbox & (node_xyz[:, 2] < z) & (node_xyz[:, 2] > z - 6.0)
    if nz is not None:
        sup = sup & (np.abs(nz) < 0.80)
    deck = deck | sup
    # 只认两条岸壁线之间的部分（线外同高的岸边结构不是桥）
    deck = deck & _between_lines(node_xyz, region, margin=0.2)
    return _largest_component(node_xyz, deck)


def _over_water(node_xyz: np.ndarray, region: dict | None, z_deck: float,
                z_tol: float = 0.9, u_range=None) -> np.ndarray:
    """桥面在水面上空那一段：**沿航道只认桥面自身的 u 范围**，高度贴桥面。

    之前这里只卡了"两线之间 + 高度 ±1.5 m"，没有沿航道限位，于是水面上方
    同一高度的岸顶、树冠、远处结构全被算成桥——就是那些零散的桥点。
    """
    out = np.zeros(len(node_xyz), bool)
    ax = (region or {}).get("axis")
    if not ax:
        return out
    n = np.asarray(ax["normal"], float)
    t = np.array([-n[1], n[0]])
    xy = node_xyz[:, :2]
    v = xy @ n
    u = xy @ t
    ln = [L for L in (ax.get("lines") or []) if L]
    if len(ln) == 2:
        vl = [L for L in ln if L["side"] == "左"][0]
        vr = [L for L in ln if L["side"] == "右"][0]
        lo_v = vr["a"] * u + vr["b"]
        hi_v = vl["a"] * u + vl["b"]
    else:
        lo_v, hi_v = float(ax["v_right"]), float(ax["v_left"])
    m = (v > lo_v) & (v < hi_v) & (np.abs(node_xyz[:, 2] - z_deck) <= z_tol)
    if u_range is not None:
        u0, u1 = float(u_range[0]) - 1.0, float(u_range[1]) + 1.0
        m &= (u >= u0) & (u <= u1)
    return m


WATER_PT_TOL = 0.30          # 点级：水面点最多高出（估计的）水位这么多，再高就是漂着的东西


def fix_water_points(point_labels: np.ndarray, xyz: np.ndarray,
                     water_z: float, region: dict | None) -> np.ndarray:
    """点级校正：水面点绝不高过水面。

    节点是 1 m 的体素，节点被判成"水面"时，落在该体素上沿的点会比水面高
    几十厘米。这里按**点**再卡一次：高出 water_z + WATER_PT_TOL 的水面点
    改成动态漂浮物；反过来，带内贴着水面的漂浮物点改回水面。
    """
    out = np.asarray(point_labels).copy()
    if region is None or not region.get("n_cells") or not len(xyz):
        return out
    inside = _region_nodes(xyz, region, water_z=None)
    dz = xyz[:, 2] - float(water_z)
    hi = inside & (dz > WATER_PT_TOL) & (out == 1)
    out[hi] = 6
    lo = inside & (dz <= WATER_PT_TOL) & (dz >= -0.60) & (out == 6)
    out[lo] = 1
    return out


def _between_lines(node_xyz: np.ndarray, region: dict | None,
                   margin: float = 0.2) -> np.ndarray:
    """横向是否落在两条岸壁线之间（含 margin 内缩）。"""
    out = np.zeros(len(node_xyz), bool)
    ax = (region or {}).get("axis")
    if not ax:
        return out
    n = np.asarray(ax["normal"], float)
    t = np.array([-n[1], n[0]])
    v = node_xyz[:, :2] @ n
    u = node_xyz[:, :2] @ t
    ln = [L for L in (ax.get("lines") or []) if L]
    if len(ln) == 2:
        vl = [L for L in ln if L["side"] == "左"][0]
        vr = [L for L in ln if L["side"] == "右"][0]
        hi_v = vl["a"] * u + vl["b"] - margin
        lo_v = vr["a"] * u + vr["b"] + margin
    else:
        hi_v = float(ax["v_left"]) - margin
        lo_v = float(ax["v_right"]) + margin
    return (v < hi_v) & (v > lo_v)


def _largest_component(node_xyz: np.ndarray, m: np.ndarray,
                       cell: float = 2.0) -> np.ndarray:
    """只保留最大连通块（2 m 栅格 8 邻域连通），桥就不会碎成几簇。"""
    out = np.zeros(len(node_xyz), bool)
    if int(m.sum()) < 2:
        return m
    idx = np.flatnonzero(m)
    key = np.floor(node_xyz[idx][:, :2] / cell).astype(np.int64)
    pos = {}
    for i, k in enumerate(map(tuple, key)):
        pos.setdefault(k, []).append(i)
    seen, best = set(), []
    for k in pos:
        if k in seen:
            continue
        stack, comp = [k], []
        seen.add(k)
        while stack:
            ck = stack.pop()
            comp.extend(pos[ck])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nk = (ck[0] + dx, ck[1] + dy)
                    if nk in pos and nk not in seen:
                        seen.add(nk)
                        stack.append(nk)
        if len(comp) > len(best):
            best = comp
    out[idx[np.asarray(best, int)]] = True
    return out


# ---- 岸壁 ----
BANK_W = 3.0                 # 水面带边界外多宽算岸壁（米）
BANK_ZREL_MIN = -0.5         # 岸壁下沿可以略低于水面（护岸脚）
BANK_ZREL_MAX = 12.0         # 岸壁上沿最高（米，相对水面）
BANK_IN = 1.0                # 允许岸壁探进水面带内多少（墙面厚度）


def _bank_by_region(node_xyz, region, water_z, cfg, exclude=None):
    """水面带两侧的竖直面 = 岸壁。返回 (掩码, 是否左侧)。"""
    node_xyz = np.asarray(node_xyz, float)
    m = np.zeros(len(node_xyz), bool)
    side = np.zeros(len(node_xyz), bool)
    if not region or not region.get("axis"):
        return m, side
    ax = region["axis"]
    n = np.asarray(ax["normal"], float)
    t = np.array([-n[1], n[0]])
    vr, vl = float(ax["v_right"]), float(ax["v_left"])
    xy = node_xyz[:, :2]
    v = xy @ n
    u = xy @ t
    zrel = node_xyz[:, 2] - float(water_z)
    cells = np.argwhere(region["mask"])
    lo, c = region["lo"], region["cell"]
    cu = np.column_stack([(cells[:, 0] + lo[0] + 0.5) * c,
                          (cells[:, 1] + lo[1] + 0.5) * c]) @ t
    u0, u1 = float(cu.min()) - 2.0, float(cu.max()) + 2.0
    in_u = (u >= u0) & (u <= u1)
    lines = (ax or {}).get("lines") or []
    left = right = None
    for L in lines:
        if not L:
            continue
        dv = v - (L["a"] * u + L["b"])
        # 每条线的"陆侧"方向不同：左岸的陆在 v 更大的一侧，右岸的陆在 v 更小的一侧。
        # 统一成 land>0：陆侧最多 BANK_W，水侧最多 BANK_IN（墙面厚度）。
        land = dv if L["side"] == "左" else -dv
        band = (land >= -BANK_IN) & (land <= BANK_W)
        if L["side"] == "左":
            left = band
        else:
            right = band
    if left is None or right is None:                 # 拟合失败就退回常数边
        left = (v >= vl - BANK_IN) & (v <= vl + BANK_W)
        right = (v <= vr + BANK_IN) & (v >= vr - BANK_W)
    h = (zrel >= BANK_ZREL_MIN) & (zrel <= BANK_ZREL_MAX)
    m = in_u & h & (left | right)
    if exclude is not None:
        m = m & ~np.asarray(exclude, bool)
    side = m & left
    return m, side


def _region_nodes(xyz: np.ndarray, region: dict, water_z: float | None = None,
                  zrel_max: float = WATER_LABEL_ZMAX) -> np.ndarray:
    """落在水面带格子里的节点（给了 water_z 就只取水面附近那一层）。"""
    xyz = np.asarray(xyz, float)
    m = np.zeros(len(xyz), bool)
    if not region or not region.get("n_cells"):
        return m
    wm, lo, c = region["mask"], region["lo"], region["cell"]
    ij = np.floor(xyz[:, :2] / c).astype(int) - lo
    ok = ((ij[:, 0] >= 0) & (ij[:, 1] >= 0)
          & (ij[:, 0] < wm.shape[0]) & (ij[:, 1] < wm.shape[1]))
    m[ok] = wm[ij[ok, 0], ij[ok, 1]]
    if water_z is not None:
        m &= (xyz[:, 2] - float(water_z)) < zrel_max
    return m


def _nodes_near_region(xyz: np.ndarray, region: dict, pad: float) -> np.ndarray:
    """水面带外扩 ``pad`` 米之后范围内有哪些节点——用它判"临水"。

    水面带的边界就是两侧岸壁线，所以外扩一圈正好罩住岸壁的竖直面。
    """
    xyz = np.asarray(xyz, float)
    out = np.zeros(len(xyz), bool)
    if not region or not region.get("n_cells") or not len(xyz):
        return out
    wm, lo, c = region["mask"], region["lo"], region["cell"]
    big = wm.copy()
    for _ in range(max(int(np.ceil(float(pad) / c)), 0)):
        nxt = big.copy()
        nxt[1:, :] |= big[:-1, :]; nxt[:-1, :] |= big[1:, :]
        nxt[:, 1:] |= big[:, :-1]; nxt[:, :-1] |= big[:, 1:]
        nxt[1:, 1:] |= big[:-1, :-1]; nxt[:-1, :-1] |= big[1:, 1:]
        nxt[1:, :-1] |= big[:-1, 1:]; nxt[:-1, 1:] |= big[1:, :-1]
        big = nxt
    ij = np.floor(xyz[:, :2] / c).astype(int) - lo
    ok = ((ij[:, 0] >= 0) & (ij[:, 1] >= 0)
          & (ij[:, 0] < big.shape[0]) & (ij[:, 1] < big.shape[1]))
    out[ok] = big[ij[ok, 0], ij[ok, 1]]
    return out


def _column_stats(xyz: np.ndarray, radius: float = VEG_COL_R,
                  min_n: int = VEG_COL_MIN_N) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """邻域柱状统计：每个节点周围 ``radius`` 内点的平面度 / 竖向跨度 / 柱底高度。

    树冠是"高、且不是一个平面"的一团；墙是"一个平面"。1 m 体素里点数太少
    （中位 2 个），单个体素算不出这两件事，放大到 2.5 m 邻域才分得开。
    只做距离筛选，用分块查表避免 O(N²)。
    """
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    n = len(xyz)
    pla = np.full(n, np.nan)
    hgt = np.zeros(n)
    zlo = np.full(n, np.nan)
    if n < min_n:
        return pla, hgt, zlo
    xy = xyz[:, :2]
    cell = radius
    lo = np.floor(xy.min(0) / cell).astype(int) - 1
    ij = np.floor(xy / cell).astype(int) - lo
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(ij):
        buckets.setdefault((int(a), int(b)), []).append(i)
    r2 = radius * radius
    for (a, b), me in buckets.items():
        near = []
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                near.extend(buckets.get((a + da, b + db), ()))
        if len(near) < min_n:
            continue
        near = np.asarray(near, dtype=int)
        d2 = ((xy[near] - xy[me[0]]) ** 2).sum(1)
        near = near[d2 <= r2]
        if len(near) < min_n:
            continue
        p = xyz[near]
        q = p - p.mean(0)
        w = np.linalg.eigvalsh(q.T @ q)
        w = np.maximum(w, 0.0)
        if w[2] <= 1e-9:
            continue
        pl = (w[1] - w[0]) / w[2]
        hg = float(np.percentile(p[:, 2], 95) - np.percentile(p[:, 2], 5))
        zl = float(np.percentile(p[:, 2], 5))
        for i in me:
            pla[i] = pl
            hgt[i] = hg
            zlo[i] = zl
    return pla, hgt, zlo


def _pad2(xy: np.ndarray) -> np.ndarray:
    """GridNN 只吃 (N,3)：把平面坐标补一列 0，做纯水平距离查询。"""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([xy, np.zeros(len(xy))])


def _xy_adjacency(xy: np.ndarray, radius: float, k: int = 8):
    """水平面内的近邻图（CRS 版），用于把"桥面"连成一块。"""
    P = len(xy)
    if P < 2:
        return np.zeros(P + 1, np.int64), np.zeros(0, np.int64)
    from common.utils.knn import GridNN
    idx, _ = GridNN(_pad2(xy), radius).query_knn(_pad2(xy), min(k + 1, P), max_r=radius)
    rows_list, cols_list = [], []
    for j in range(1, idx.shape[1]):
        c = idx[:, j]
        ok = c >= 0
        if not ok.any():
            continue
        r = np.flatnonzero(ok)
        rows_list.append(r)
        cols_list.append(c[ok])
    if not rows_list:
        return np.zeros(P + 1, np.int64), np.zeros(0, np.int64)
    rows = np.concatenate(rows_list + cols_list)
    cols = np.concatenate(cols_list + rows_list)
    o = np.argsort(rows, kind="stable")
    rows, cols = rows[o], cols[o]
    indptr = np.zeros(P + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=P), out=indptr[1:])
    return indptr, cols


# --------------------------------------------------------------------------- #
# 竖直面片：区域生长（节点图 → CSR）+ 角色判定
# --------------------------------------------------------------------------- #
def _adjacency(sv, vi: np.ndarray, xyz: np.ndarray, nrm: np.ndarray,
               cfg: RuleCfg) -> tuple[np.ndarray, np.ndarray]:
    """竖直节点之间的可行边，返回 CSR 的 (indptr, indices)。"""
    P = len(vi)
    empty = (np.zeros(P + 1, np.int64), np.zeros(0, np.int64))
    if P < 2:
        return empty
    # 单独给竖直节点建索引：sv.nbr 是 k=6 的 GAT 图，邻居里竖直点只占两成，
    # 直接拿它生长会碎成单点（实测 219 个竖直节点长成 151 片）。
    from common.utils.knn import GridNN
    k = min(cfg.patch_knn, P - 1)
    pv = xyz[vi]
    idx, d2 = GridNN(pv, cfg.patch_max_xy).query_knn(pv, k + 1, max_r=cfg.patch_max_xy)

    rows_list, cols_list = [], []
    n_j = nrm[vi]
    for j in range(1, idx.shape[1]):
        cand = idx[:, j]
        ok = cand >= 0
        if not ok.any():
            continue
        r = np.flatnonzero(ok)
        c = cand[ok]
        ok2 = (np.abs(np.einsum("ij,ij->i", n_j[c], n_j[r])) > cfg.patch_n_dot)
        dz = np.abs(pv[c, 2] - pv[r, 2]) <= cfg.patch_max_dz
        keep = ok2 & dz
        rows_list.append(r[keep])
        cols_list.append(c[keep])
    if not rows_list:
        return empty
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    # 无向：双向都加
    rows, cols = np.concatenate([rows, cols]), np.concatenate([cols, rows])
    order = np.argsort(rows, kind="stable")
    rows, cols = rows[order], cols[order]
    indptr = np.zeros(P + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=P), out=indptr[1:])
    return indptr, cols


def _grow(indptr: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """对 CSR 图做连通分量标记，返回每节点所属面片 id（-1 = 未分配）。"""
    P = len(indptr) - 1
    pid = np.full(P, -1, dtype=np.int64)
    cur = 0
    for s in range(P):
        if pid[s] >= 0:
            continue
        pid[s] = cur
        stack = [s]
        while stack:
            u = stack.pop()
            for j in indices[indptr[u]:indptr[u + 1]]:
                j = int(j)
                if pid[j] < 0:
                    pid[j] = cur
                    stack.append(j)
        cur += 1
    return pid


def vertical_roles(sv, water: np.ndarray, cfg: RuleCfg,
                   region: dict | None = None, bridges: list | None = None,
                   vert: np.ndarray | None = None,
                   water_z: float | None = None) -> dict:
    """把竖直节点聚成面片并判角色，返回 ``dict(pid, role, ext, h_range, ...)``。"""
    xyz = sv.node_xyz
    if vert is None:
        vert = _vert_mask(sv, cfg)
    vi = np.flatnonzero(vert)
    empty = dict(pid=np.full(len(xyz), -1, np.int64), role=np.zeros(len(xyz), np.int64),
                 ext=np.zeros(len(xyz)), h_range=np.zeros(len(xyz)),
                 near_water=np.zeros(len(xyz), bool), top_platform=np.zeros(len(xyz), bool),
                 under_slab=np.zeros(len(xyz), bool), n_patches=0)
    if len(vi) < cfg.patch_min_nodes:
        return empty

    nx, ny, nz = _col(sv, "nx"), _col(sv, "ny"), _col(sv, "nz")
    nrm = np.column_stack([nx, ny, nz])
    indptr, indices = _adjacency(sv, vi, xyz, nrm, cfg)
    loc_pid = _grow(indptr, indices)
    npatch = int(loc_pid.max()) + 1 if len(loc_pid) else 0

    cnt = np.bincount(loc_pid, minlength=npatch).astype(np.float64)
    order = np.argsort(loc_pid, kind="stable")
    pid_sorted = loc_pid[order]
    starts = np.searchsorted(pid_sorted, np.arange(npatch))
    p_xyz = xyz[vi][order]
    mins = np.minimum.reduceat(p_xyz, starts, axis=0)
    maxs = np.maximum.reduceat(p_xyz, starts, axis=0)
    ext = np.linalg.norm((maxs - mins)[:, :2], axis=1)
    h_range = (maxs - mins)[:, 2]
    top_z = maxs[:, 2]
    mean_z = np.add.reduceat(p_xyz[:, 2], starts) / np.maximum(cnt, 1)
    centroids = (mins[:, :2] + maxs[:, :2]) * 0.5

    # 临水：水平 2 m 内有水面节点 **且节点自己够得到水**。
    # 只看水平距离会把悬在水面上方 5~6 m 的外墙也算成临水（实测 45 个这样的
    # 单节点"面片"全被判成泊位）。
    near_water = np.zeros(npatch, bool)
    ratio = np.zeros(npatch)
    touch_h = _col(sv, "zrel_min")[vi] < cfg.near_water_touch_dz
    if region is not None and region.get("n_cells"):
        # 水面带的**边界外侧**就是岸壁线：把带子外扩 near_water_xy，
        # 落进这个外扩范围的竖直面片就是"临水"的岸壁/桥墩。
        near_h = _nodes_near_region(xyz[vi], region, pad=cfg.near_water_xy)
        hit = (near_h & touch_h)[order].astype(np.float64)
        ratio = np.bincount(loc_pid, weights=hit, minlength=npatch) / np.maximum(cnt, 1)
        near_water = ratio >= cfg.near_water_ratio
    elif water.any():
        from common.utils.knn import GridNN
        wi = np.flatnonzero(water)
        _, d2 = GridNN(_pad2(xyz[wi][:, :2]), cfg.near_water_xy).query_knn(
            _pad2(xyz[vi][:, :2]), 1, max_r=cfg.near_water_xy)
        near_h = (d2[:, 0] >= 0)
        hit = (near_h & touch_h)[order].astype(np.float64)
        ratio = np.bincount(loc_pid, weights=hit, minlength=npatch) / np.maximum(cnt, 1)
        near_water = ratio >= cfg.near_water_ratio


    # 顶部有平台 / 头顶有板：在水平节点里找
    top_platform = np.zeros(npatch, bool)
    under_slab = np.zeros(npatch, bool)
    horiz = np.abs(nz) > cfg.slab_nz
    if horiz.any():
        from common.utils.knn import GridNN
        hi = np.flatnonzero(horiz)
        kq = min(6, len(hi))
        idx, d2 = GridNN(_pad2(xyz[hi][:, :2]), cfg.slab_xy).query_knn(
            _pad2(centroids), kq, max_r=cfg.slab_xy)
        lo_t, hi_t = cfg.top_platform_dz
        lo_u, hi_u = cfg.under_slab_dz
        for p in range(npatch):
            sel = idx[p][idx[p] >= 0]
            if not len(sel):
                continue
            dzs = xyz[hi[sel], 2] - top_z[p]
            top_platform[p] = bool(np.any((dzs > lo_t) & (dzs < hi_t)))
            under_slab[p] = bool(np.any((dzs > lo_u) & (dzs < hi_u)))

    # 桥面：成片的大块水平板。桥墩只认"顶着**这种**桥面"，不认"头顶随便有水平点"，
    # 也不要求临水（引桥墩、桥台落在岸上一样是桥墩）。
    deck = _bridge_deck_nodes(sv.node_xyz, bridges, cfg, water_z=water_z)
    deck_above = np.zeros(npatch, bool)
    deck_bottom = np.zeros(npatch)                    # 附近桥面底面的高度
    if deck.any():
        from common.utils.knn import GridNN
        dk = np.flatnonzero(deck)
        kq = min(6, len(dk))
        idxd, _ = GridNN(_pad2(xyz[dk][:, :2]), cfg.deck_query_xy).query_knn(
            _pad2(centroids), kq, max_r=cfg.deck_query_xy)
        g_lo, g_hi = cfg.pier_deck_gap
        for p in range(npatch):
            sel = idxd[p][idxd[p] >= 0]
            if not len(sel):
                continue
            dz_deck = xyz[dk[sel], 2]
            gap = dz_deck - top_z[p]
            if np.any((gap >= g_lo) & (gap <= g_hi)):
                deck_above[p] = True
                deck_bottom[p] = float(dz_deck.min())

    zrel_min = _col(sv, "zrel_min")
    zmin_per_patch = np.minimum.reduceat(zrel_min[vi][order], starts)
    pts_per_patch = np.add.reduceat(sv.node_count[vi][order].astype(np.float64), starts)
    zmax_per_patch = np.maximum.reduceat(_col(sv, "zrel_max")[vi][order], starts)

    role = np.zeros(npatch, np.int64)
    for p in range(npatch):
        if pts_per_patch[p] < cfg.patch_min_pts:
            continue                                      # 点太少的碎片不进结构类
        # 桥墩：**桥底下的竖直支撑物**。不限水平形状：墩柱、墙式墩、桥台、拱肋
        # 都算——城市河道里墙式墩比圆柱墩常见。两条几何约束：
        #   ① 竖向撑起来（≥2 m）；
        #   ② 必须伸到桥面**底面以下**——顶在桥底、不往下走的东西是桥体腹板。
        if (deck_above[p] and h_range[p] > cfg.pier_min_hrange
                and zmin_per_patch[p] < deck_bottom[p] - cfg.pier_below_deck):
            role[p] = 3
        # 岸壁：沿水流方向长、有高差、**下沿接水**（这一条以前没有，才会把
        # 5~6 m 高的外墙判成岸壁）
        elif ext[p] >= cfg.bank_min_ext and h_range[p] >= 1.0 and zmin_per_patch[p] <= cfg.bank_touch_zmin:
            role[p] = 2
        # 泊位：判据已归档到 r01_purification/legacy/berth.py（含停用原因与重开条件）。
        # USE_BERTH=False 时短路，不参与净化，也就不可能误删。
        elif USE_BERTH and is_berth(near_water[p], ext[p],
                                     zmin_per_patch[p], zmax_per_patch[p], cfg):
            role[p] = 4
        else:
            role[p] = 0                                   # 角色不明 → 留在"其他"

    # 回填到节点级
    node_role = np.zeros(len(xyz), np.int64)
    node_pid = np.full(len(xyz), -1, np.int64)
    node_role[vi] = role[loc_pid]
    node_pid[vi] = loc_pid
    out = empty.copy()
    out.update(pid=node_pid, role=node_role, n_patches=npatch,
               near_water_nodes=np.zeros(len(xyz), bool),
               top_platform_nodes=np.zeros(len(xyz), bool),
               under_slab_nodes=np.zeros(len(xyz), bool))
    out["near_water_nodes"][vi] = near_water[loc_pid]
    out["top_platform_nodes"][vi] = top_platform[loc_pid]
    out["under_slab_nodes"][vi] = under_slab[loc_pid]
    out["patch_ext"] = ext
    out["patch_role"] = role
    out["patch_mean_z"] = mean_z
    # 面片级诊断量（测试和调参要按面片看，不能拿节点级数组当面片用）
    out["patch_near_water"] = near_water
    out["patch_under_slab"] = under_slab
    out["patch_top_platform"] = top_platform
    out["patch_h_range"] = h_range
    out["patch_zmin"] = zmin_per_patch
    out["patch_pts"] = pts_per_patch
    out["patch_ratio"] = ratio
    return out


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def pseudo_label_nodes(sv, cfg: RuleCfg | None = None,
                       water_z: float | None = None,
                       green: np.ndarray | None = None,
                       region: dict | None = None,
                       bridges: list | None = None) -> dict:
    """返回 ``dict(labels, conf, reason, primitive, vert, roles)``。

    ``green``：每节点的"绿色富余度"（视频分支的 ``green_excess`` 池化结果）。
    给了就在植被判据上**并联**一条颜色证据——几何区分不了稀疏枝叶和粗糙混凝土，
    颜色可以。``render`` 模式是灰度伪图，``green`` 恒为 0，等于自动关闭。

    ``region``：``water.water_region`` 给出的水面带（两侧岸壁线之间的空洞）。
    给了就以它为准判水面、并用它的边界判岸壁；没给就不判水面（旧模型已删）。

    ``bridges``：``bridge.detect_bridges`` 的结果。给了就把桥面点标成 3 类，
    让桥出现在语义结果里（以前只单独检测，图上没有）。
    """
    cfg = cfg or RuleCfg()
    M = len(sv)
    labels = np.zeros(M, dtype=np.int64)
    conf = np.zeros(M)
    reason = np.array([""] * M, dtype=object)
    prim = np.zeros(M, dtype=np.int64)      # 0 无 1 水 2 竖直 3 水平板 4 松散
    if M == 0:
        return dict(labels=labels, conf=conf, reason=reason, primitive=prim,
                    vert=None, roles=None)

    zrel = _col(sv, "zrel_mean")
    z = sv.node_xyz[:, 2]
    wz = float(water_z) if water_z is not None else float(np.median(z - zrel))
    nz = _col(sv, "nz")
    dz = _col(sv, "dz")
    sca = _col(sv, "scattering")
    pla = _col(sv, "planarity")
    lin = _col(sv, "linearity")
    npt = sv.node_count
    vert = _vert_mask(sv, cfg)

    # ---------- ① 水面 ----------
    # 水面 = "两条岸壁线之间的空洞"（water.water_region）：水面不回波，所以水面
    # 就是那条带子；带里落到回波的（涌浪、漂浮物）按高度分给水面/漂浮物。
    # 旧模型（低处水平点拟合水面平面）已整体删除，没有 region 就不判水面。
    in_strip = _region_nodes(sv.node_xyz, region, water_z=None)   # 带内全部回波
    if region is not None and region.get("n_cells"):
        dz = z - wz
        water = in_strip & (dz <= WATER_LABEL_ZMAX) & (dz >= WATER_LABEL_ZMIN)
        floating = in_strip & (dz > WATER_LABEL_ZMAX) & (dz <= FLOAT_ZMAX)
    else:
        water = np.zeros(M, dtype=bool)          # 没有水面带就不判水面（旧模型已删）
        floating = np.zeros(M, dtype=bool)
    labels[water] = 1
    prim[water] = 1
    conf[water] = 0.6 + 0.3 * np.clip(np.abs(nz[water]), 0, 1)
    reason[water] = "水面带内贴水面的回波"
    # 带里但离开水面一段的回波 = 漂在水上的东西（塑料袋、树枝、涌浪）→ 动态漂浮物
    labels[floating] = 6
    prim[floating] = 1
    conf[floating] = 0.55
    reason[floating] = "水面带内漂浮物"

    # ---------- ② 植被 ----------
    veg_geo = ((sca > cfg.veg_scatter) & (zrel > cfg.veg_min_zrel)
               & (lin < 0.75) & (pla < cfg.veg_min_planarity) & (dz > 0.8)
               & (npt >= cfg.min_points))
    # 邻域柱状：树冠高且不成平面。1 m 体素的 dz 太小，上面那条几乎不触发。
    cpla, chgt, czlo = _column_stats(sv.node_xyz)
    veg_col_geo = (np.isfinite(cpla) & (cpla < cfg.veg_col_planarity)
                   & (chgt > cfg.veg_col_min_height)
                   & ((czlo - float(wz)) > cfg.veg_col_min_zrel))
    veg_geo = veg_geo | veg_col_geo
    veg_col = np.zeros(M, dtype=bool)
    if green is not None and len(green) == M:
        veg_col = ((np.asarray(green) > cfg.veg_green) & (zrel > cfg.veg_min_zrel)
                   & (dz > 0.5) & (npt >= cfg.min_points))
    veg = (veg_geo | veg_col) & (~water)
    labels[veg] = 5
    prim[veg] = 4
    conf[veg] = 0.55 + 0.35 * np.clip(sca[veg] / 0.5, 0, 1)
    reason[veg] = "高散射/低平面度+离水"
    colv = veg & veg_col
    if colv.any():                       # 颜色命中的节点用颜色证据给置信度
        g = np.asarray(green, dtype=np.float64)
        conf[colv] = np.clip(0.6 + 0.3 * g[colv], 0.0, 0.95)
        reason[colv] = "视频绿色富余(植被)"

    # ---------- ③ 桥：一座整体（桥面 + 桥面下的支撑）→ 类 3 ----------
    # 桥面是**水平**的，桥墩是**竖直**的，但对外只有"桥"这一个类。
    # 桥面：来自 bridge.detect_bridges（沿航道剖面：横跨整条水道、竖向只有一层）。
    # 以前这里是"近水平节点 + 头顶悬空"的启发式，实测把两岸树冠全捞进来了。
    deck = _bridge_deck_nodes(sv.node_xyz, bridges, cfg, region=region, nz=nz,
                              water_z=wz)
    deck &= ~water
    labels[deck] = 3
    prim[deck] = 3
    conf[deck] = 0.75
    reason[deck] = "桥面(横跨水面)"

    # ---------- ④ 岸壁：水面带两条边外侧的竖直面 ----------
    # 用户的口径：岸壁就在水的两侧。所以不再用"面片够不够长"去猜，
    # 直接按**水面带的位置**判：带子左边界外 BANK_W 米、右边界外 BANK_W 米之内，
    # 高出水面、竖直的那些面，就是两侧岸壁。
    bank, bank_side = _bank_by_region(sv.node_xyz, region, wz, cfg,
                                      exclude=(labels == 5) | (labels == 3))
    # 岸壁 = 岸线本体：立着的挡墙 + 贴着水的岸顶，都算；竖直度只影响置信度
    bank &= (labels == 0)
    labels[bank] = 2
    prim[bank] = 2
    upright = np.abs(nz) < cfg.vert_nz
    conf[bank] = np.where(upright[bank], 0.85, 0.65)
    reason[bank] = np.where(bank_side & upright, "水面带左侧岸壁(竖面)",
                    np.where(bank_side, "水面带左侧岸壁(岸顶)",
                    np.where(upright, "水面带右侧岸壁(竖面)", "水面带右侧岸壁(岸顶)")))[bank]

    # ---------- ⑤ 桥墩：桥面下方的竖直支撑 ----------
    roles = vertical_roles(sv, water, cfg, vert=vert, region=region, bridges=bridges,
                           water_z=wz)
    role = roles["role"]
    todo = np.flatnonzero((role > 0) & (labels == 0))
    if len(todo):
        prim[todo] = 2
        labels[todo] = role[todo]
        pid = roles["pid"]
        for p in np.unique(pid[todo]):
            sel = todo[pid[todo] == p]
            pl = int(role[sel[0]])
            if pl == 3:
                conf[sel] = 0.70
                reason[sel] = "桥面下方的竖直支撑(桥墩)"
            else:
                labels[sel] = 0                       # 岸壁只由水面带两侧给出
                reason[sel] = ""

    # 角色不明的竖直节点：保留在"其他"，给一个低置信度（不进净化，但也不当结构）
    unknown = vert & (labels == 0)
    labels[unknown] = 0
    conf[unknown] = np.maximum(conf[unknown], UNKNOWN_CONF)
    reason[unknown] = "竖直但角色不明(保留)"
    prim[unknown] = 2

    return dict(labels=labels, conf=conf, reason=reason, primitive=prim,
                vert=vert, roles=roles)