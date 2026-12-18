# -*- coding: utf-8 -*-
"""水面 = **回波空洞**，用"船左右两侧的岸壁线"夹出来的一条水面带。

激光打到水面不反射，水面在点云里没有点；但船左右两侧一定有岸壁的回波。
做法不是"取第一个回波"（会被浮标、船自身索具、零散回波带偏），而是：

1. 取**竖直 + 低处**的回波（岸壁、护坡、桥墩、堤面），这些才是"从水里长出来的东西"；
2. 枚举航道方向 θ（0~180°，步长 ``WATER_AXIS_STEP``）：把点投影到垂直于 θ 的坐标 v 上，
   在 v 的直方图里找**船左、船右各一条最强的墙线**；
3. 取"两侧墙线总强度最大、且间距最紧"的那个 θ 作为航道方向；
4. 水面 = 两条墙线之间、避开 ``WATER_MARGIN`` 余量、船周围 ``WATER_MAX_RANGE`` 内的格子。

这样水面被两侧岸壁夹住：不会绕到岸后，也不会顺着河道一路延伸到扫描边缘；
桥墩/护岸凸出物会把某一侧墙线往前推，水面就在那里凹进去。
"""

from __future__ import annotations

import numpy as np

# ==== 可调参数 ====
WATER_CELL = 1.0            # 水面栅格边长（米）
WATER_AXIS_STEP = 2.0       # 航道方向枚举步长（度）
WATER_V_BIN = 0.5           # 垂直航道方向直方图 bin（米）
WATER_V_MAX = 32.0          # 墙线搜索的最大半宽（米）
WATER_U_MAX = 35.0          # 沿航道方向参与统计的最大半长（米）
WATER_WALL_NZ = 0.5         # 算"墙"的法向阈值：|nz| 小于它
WATER_WALL_ZMAX = 6.0       # 算"墙"的最高点：水面以上多少米
WATER_WALL_MIN_PTS = 12     # 一条墙线至少要有这么多回波
WATER_V_MIN = 4.0           # 墙线至少离船这么远（米）：排掉船体自身的回波
WATER_MIN_GAP = 4.0         # 两侧墙线最小间距（米）
WATER_MAX_WIDTH = 45.0      # 两侧墙线最大间距（米）：再宽说明只看到一边
WATER_HINT_W = 0.35          # 与上一帧航道方向的一致性权重（0=不参考）
WATER_MARGIN = 0.3          # 水面离墙线留多少余量（米）
WATER_RMIN = 2.0            # 船身范围内不算水面（米）
WATER_MAX_RANGE = 40.0      # 沿航道最远判到多少米
WATER_MIN_CELLS = 6         # 小于这个格数的碎片丢掉
# ---- 岸壁直线拟合 ----
WATER_LINE_HALF_W = 4.5      # 在带边两侧多宽的范围里挑点拟合这条岸壁线
WATER_LINE_MIN_PTS = 40      # 一条线至少多少个点
WATER_LINE_MAX_SLOPE = 0.30  # |dv/du| 超过它说明拟到斜岸/桥上了，退回平行航道
WATER_LINE_ZMAX = 8.0        # 参与拟合的最高点（相对水面）
WATER_LINE_MAX_OFF = 2.0     # 拟合出的线离粗定位的墙线超过它 → 认作不可信，退回常数
WATER_LINE_MIN_EVID = 2.0    # 线上的竖直点至少是"线平移 3 m"对照的这么多倍，才算这侧有真墙（只作说明）

WATER_LEVEL_PCT = 2.0       # 水面高度：取竖直面（岸壁/桥墩）下沿的低百分位
WATER_LEVEL_OFFSET = 0.10   # 墙面根部一般略低于水面


def _wall_pairs(p: np.ndarray, step: float, vbin: float, vmax: float,
                min_pts: int, hint_deg: float | None = None
                ) -> tuple[float, float, float, float] | None:
    """枚举航道方向，返回 (θ, v_left, v_right, score)。"""
    best = None
    edges = np.arange(-vmax, vmax + 1e-9, vbin)
    for th in np.radians(np.arange(0.0, 180.0, step)):
        n = np.array([-np.sin(th), np.cos(th)])
        t = np.array([np.cos(th), np.sin(th)])
        v = p @ n
        u = p @ t
        m = (np.abs(v) <= vmax) & (np.abs(u) <= WATER_U_MAX)
        if m.sum() < 4 * min_pts:
            continue
        h, _ = np.histogram(v[m], bins=edges)
        # 左（v>0）与右（v<0）各自最强的一根
        cen = 0.5 * (edges[:-1] + edges[1:])
        hl = h[cen > WATER_V_MIN]
        hr = h[cen < -WATER_V_MIN]
        if not len(hl) or not len(hr):
            continue
        il, ir = int(np.argmax(hl)), int(np.argmax(hr))
        vl, vr = cen[cen > WATER_V_MIN][il], cen[cen < -WATER_V_MIN][ir]
        sl, sr = int(hl[il]), int(hr[ir])
        if sl < min_pts or sr < min_pts:
            continue
        width = vl - vr
        if width < WATER_MIN_GAP or width > WATER_MAX_WIDTH:
            continue
        # 墙要密、间距要合理：太宽说明只看到一边的岸
        score = (sl + sr) * (width ** 0.35)
        if hint_deg is not None and WATER_HINT_W > 0:
            d = np.radians(2.0 * (np.degrees(th) - hint_deg))
            score *= (1.0 - WATER_HINT_W) + WATER_HINT_W * (0.5 + 0.5 * np.cos(d))
        if best is None or score > best[3]:
            best = (float(np.degrees(th)), float(vl), float(vr), float(score))
    return best


def _drop_small(mask: np.ndarray, min_cells: int) -> np.ndarray:
    if min_cells <= 1:
        return mask
    seen = np.zeros(mask.shape, bool)
    keep = np.zeros(mask.shape, bool)
    for si, sj in np.argwhere(mask):
        if seen[si, sj]:
            continue
        comp, st = [], [(si, sj)]
        seen[si, sj] = True
        while st:
            i, j = st.pop()
            comp.append((i, j))
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    st.append((a, b))
        if len(comp) >= min_cells:
            for i, j in comp:
                keep[i, j] = True
    return keep


# --------------------------------------------------------------------------- #
def water_region(xyz: np.ndarray, water_z: float, prior: np.ndarray | None = None,
                 hint_deg: float | None = None,
                 cell: float = WATER_CELL,
                 margin: float = WATER_MARGIN,
                 r_min: float = WATER_RMIN,
                 max_range: float = WATER_MAX_RANGE,
                 min_cells: int = WATER_MIN_CELLS) -> dict:
    """用船左右两侧的岸壁线框出水面带。

    返回 ``dict(mask, lo, cell, area, center_xyz, n_cells, axis)``；
    ``axis`` 里有航道方向 θ、两侧墙线位置与间隔，可用于画轮廓或诊断。
    """
    xyz = np.asarray(xyz, float)
    empty = dict(mask=np.zeros((0, 0), bool), lo=np.zeros(2, int), cell=cell,
                 area=0.0, center_xyz=np.zeros((0, 3)), n_cells=0, axis=None)
    if len(xyz) < 64:
        return empty

    if prior is not None and np.asarray(prior).shape[1] > 7:
        nz = np.abs(np.asarray(prior, float)[:, 7])
        wall = (nz < WATER_WALL_NZ) & ((xyz[:, 2] - float(water_z)) < WATER_WALL_ZMAX)
    else:
        wall = (xyz[:, 2] - float(water_z)) < WATER_WALL_ZMAX
    p = xyz[wall, :2]
    if len(p) < 4 * WATER_WALL_MIN_PTS:
        return empty

    got = _wall_pairs(p, WATER_AXIS_STEP, WATER_V_BIN, WATER_V_MAX, WATER_WALL_MIN_PTS,
                      hint_deg)
    if got is None:
        return empty
    th, vl, vr, score = got
    n = np.array([-np.sin(np.radians(th)), np.cos(np.radians(th))])

    lo = np.floor(xyz[:, :2].min(0) / cell).astype(int) - 1
    hi = np.ceil(xyz[:, :2].max(0) / cell).astype(int) + 1
    shape = (int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1)
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    cx = (ii.ravel() + lo[0] + 0.5) * cell
    cy = (jj.ravel() + lo[1] + 0.5) * cell
    v = cx * n[0] + cy * n[1]
    r = np.hypot(cx, cy)
    mask = (v > vr + margin) & (v < vl - margin) & (r >= r_min) & (r <= max_range)
    mask = _drop_small(mask.reshape(shape), min_cells)

    cells = np.argwhere(mask)
    center = (np.column_stack([(cells[:, 0] + lo[0] + 0.5) * cell,
                               (cells[:, 1] + lo[1] + 0.5) * cell,
                               np.full(len(cells), float(water_z))])
              if len(cells) else np.zeros((0, 3)))
    axis = dict(theta_deg=th, v_left=vl, v_right=vr,
                width=vl - vr, score=score, normal=n)
    # 两条岸壁线：v = a·u + b（u 沿航道）。上面给的是常数 v 的近似，
    # 这里用带边附近的竖直点真拟合，后续判岸壁直接量到线的距离。
    axis["lines"] = fit_bank_lines(xyz, axis, prior, water_z)
    # 一条真墙都没拟合出来（两侧都是弱的）→ 这帧判不出水道，不给水面带
    strong = [L for L in axis["lines"] if L and not L.get("weak")]
    if not strong:
        return empty
    # 拟出两条岸壁线之后，水面带直接用线来界定：线之内就是水。
    ln = [L for L in axis["lines"] if L]
    if len(ln) == 2:
        left = [L for L in ln if L["side"] == "左"][0]
        right = [L for L in ln if L["side"] == "右"][0]
        cxx = ((ii.ravel() + lo[0] + 0.5) * cell)
        cyy = ((jj.ravel() + lo[1] + 0.5) * cell)
        uu = cxx * (-n[1]) + cyy * n[0]
        vv = cxx * n[0] + cyy * n[1]
        vl_u = left["a"] * uu + left["b"]
        vr_u = right["a"] * uu + right["b"]
        mask = (vv > vr_u + margin) & (vv < vl_u - margin) & (r >= r_min) & (r <= max_range)
        mask = _drop_small(mask.reshape(shape), min_cells)
        cells = np.argwhere(mask)
        center = (np.column_stack([(cells[:, 0] + lo[0] + 0.5) * cell,
                                   (cells[:, 1] + lo[1] + 0.5) * cell,
                                   np.full(len(cells), float(water_z))])
                  if len(cells) else np.zeros((0, 3)))
        axis["width"] = float(np.median(vl_u - vr_u))
    return dict(mask=mask, lo=lo, cell=cell,
                area=float(mask.sum() * cell * cell),
                center_xyz=center, n_cells=int(mask.sum()),
                axis=axis)


def fit_bank_lines(xyz: np.ndarray, axis: dict, prior: np.ndarray | None,
                   water_z: float,
                   half_w: float = WATER_LINE_HALF_W,
                   min_pts: int = WATER_LINE_MIN_PTS,
                   max_slope: float = WATER_LINE_MAX_SLOPE) -> list:
    """把两侧岸壁各拟合成一条直线（在 u–v 坐标系里：v = a·u + b）。

    取带边附近 half_w 米内的竖直点，最小二乘 + 三轮剔野。拟合出来的线
    就是"水的两侧"：岸壁点 = 到线的距离小于带宽的那些点。
    返回 [左线, 右线]，每条都是 dict(a, b, rms, n, u0, u1, p0, p1, theta_deg)；
    p0/p1 是线段两端的世界坐标 xy。
    """
    xyz = np.asarray(xyz, float)
    out = []
    if axis is None or not len(xyz):
        return out
    n = np.asarray(axis["normal"], float)
    t = np.array([-n[1], n[0]])
    xy = xyz[:, :2]
    u = xy @ t
    v = xy @ n
    zr = xyz[:, 2] - float(water_z)
    if prior is not None and np.asarray(prior).shape[1] > 7:
        vert = np.abs(np.asarray(prior, float)[:, 7]) < 0.65
    else:
        vert = np.ones(len(xyz), bool)
    ok_h = (zr > -1.0) & (zr < WATER_LINE_ZMAX) & vert
    for edge, sign in ((float(axis["v_left"]), 1.0), (float(axis["v_right"]), -1.0)):
        # 先在粗定位墙线附近找竖直点的"峰"，再在峰附近 ±1.5 m 拟线：
        # 两侧流程完全一样，不会因为某侧点稀就拟到窗口边缘上去。
        near = ok_h & (np.abs(v - edge) <= half_w)
        if int(near.sum()) < min_pts:
            out.append(None)
            continue
        hist, be = np.histogram(v[near], bins=np.arange(edge - half_w, edge + half_w + 1.0, 1.0))
        anchor = float(0.5 * (be[int(np.argmax(hist))] + be[int(np.argmax(hist)) + 1]))
        if abs(anchor - edge) > 1.5:      # 峰离粗定位墙线太远 → 那多半是船/水中物，不认
            anchor = edge
        sel = ok_h & (np.abs(v - anchor) <= 1.5)
        if int(sel.sum()) < min_pts:
            sel = near
        uu, vv = u[sel], v[sel]
        A = np.column_stack([uu, np.ones(len(uu))])
        sol = np.linalg.lstsq(A, vv, rcond=None)[0]
        for _ in range(3):                                # IRLS 剔野
            r = vv - A @ sol
            s = float(np.median(np.abs(r))) * 1.4826 + 1e-6
            keep = np.abs(r) < 2.5 * s
            if int(keep.sum()) < min_pts:
                break
            sol = np.linalg.lstsq(A[keep], vv[keep], rcond=None)[0]
        a, b = float(sol[0]), float(sol[1])
        if abs(a) > max_slope:                            # 拟到斜岸/桥上了，退回平行航道
            a, b = 0.0, float(np.median(vv))
        if abs(b - anchor) > WATER_LINE_MAX_OFF:          # 拟散了：退回峰位，保持平行航道
            a, b = 0.0, anchor
        r = vv - (a * uu + b)
        inl = np.abs(r) < 0.5
        # 有没有真的墙：线的位置 vs 把线平移 3 m 的对照
        u_all, v_all = u[ok_h], v[ok_h]
        near = int((np.abs(v_all - (a * u_all + b)) < 0.5).sum())
        ctrl = int((np.abs(v_all - (a * u_all + b + 3.0)) < 0.5).sum())
        evid = near / max(ctrl, 1)
        # 证据只作为"这侧有没有真墙"的说明，不再因此让某侧退回常数线：
        # 两侧都是同一条直线模型（v = a·u + b），这样才对称。
        u0, u1 = float(np.percentile(uu, 1)), float(np.percentile(uu, 99))
        p0 = t * u0 + n * (a * u0 + b)
        p1 = t * u1 + n * (a * u1 + b)
        out.append(dict(a=a, b=b, edge=edge, side=("左" if sign > 0 else "右"),
                        rms=float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("nan"),
                        n=int(sel.sum()), n_inlier=int(inl.sum()),
                        u0=u0, u1=u1,
                        p0=(float(p0[0]), float(p0[1])),
                        p1=(float(p1[0]), float(p1[1])),
                        theta_deg=float(np.degrees(np.arctan(a))),
                        inlier_ratio=float(inl.mean()),
                        evidence=float(evid),
                        weak=bool(evid < WATER_LINE_MIN_EVID)))
    return out


def estimate_water_level(xyz: np.ndarray, prior: np.ndarray | None = None,
                         pct: float = WATER_LEVEL_PCT,
                         offset: float = WATER_LEVEL_OFFSET) -> float | None:
    """用**岸壁/桥墩的下沿**估计水面高度。

    水面不反射，所以水面本身没有点；但岸壁、护坡、桥墩是从水里长出来的，
    它们"消失"的高度就是水线。取竖直面点高度的低百分位即可，
    比"拟合低处水平点"稳得多（后者在 7777/8888888 上偏高 0.5~1.0 m）。
    """
    xyz = np.asarray(xyz, float)
    if prior is None or len(xyz) < 64:
        return None
    nz = np.abs(np.asarray(prior, float)[:, 7])
    vert = nz < 0.3
    if vert.sum() < 50:
        return None
    return float(np.percentile(xyz[vert, 2], pct) + offset)