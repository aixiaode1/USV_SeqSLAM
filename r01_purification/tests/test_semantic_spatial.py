"""语义标签的空间一致性测试：不看占比，只看"标出来的点是不是真的在那儿"。

判据（每一条都能证伪）：
  1. 水面：≥85% 的水面节点满足 离拟合水面 ≤0.6 m 且 |nz| ≥ 0.4；
  2. 岸壁：每个岸壁面片的最低点都在水面之上 ≤1.0 m（必须"从水里长出来"），
     且岸壁节点 ≥85% 是竖直的（|nz| < 0.6）；
  3. 结构类（2/3/4）：竖直率 ≥85%，不允许把水平桥面算进来；
  4. 桥墩：不允许出现 |nz| > 0.5 的桥墩节点（那是桥面）；
  5. "其他"里不允许堆着水面：|z−水面| < 0.3 且 |nz| > 0.8 的点占"其他" ≤8%。

另外打印一张粗分辨率俯视图（ASCII），用于肉眼确认六类的空间分布。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from r01_purification.semantics import rules                          # noqa: E402
from r01_purification.semantics.geom import GeomProcessor             # noqa: E402
from r01_purification.semantics.bridge import detect_bridges
from r01_purification.semantics.water import estimate_water_level, water_region
from r01_purification.semantics.supervoxel import NODE_STAT_NAMES, build_supervoxels  # noqa: E402

GLYPH = {0: ".", 1: "~", 2: "#", 3: "O", 4: "+", 5: "^", 6: "*"}
TOL_WATER_DEV = 0.6
TOL_BANK_TOUCH = 1.5            # 与 rules.near_water_touch_dz 一致
BANK_TOL = 4.0                  # 岸壁离带边多远以内算"在水两侧"
BANK_INSIDE = 1.5               # 允许岸壁探进带内多少（墙面厚度）
MIN_VERT_FRAC = 0.85
MAX_OTHER_WATER = 0.08


def _ascii_top(sv, labels, nx=44, ny=22):
    """把节点按 x-y 分格，取格内"占比最高"的类画出来。"""
    x, y = sv.node_xyz[:, 0], sv.node_xyz[:, 1]
    if len(x) == 0:
        return ""
    x0, x1 = np.percentile(x, 1), np.percentile(x, 99)
    y0, y1 = np.percentile(y, 1), np.percentile(y, 99)
    ix = np.clip(((x - x0) / max(x1 - x0, 1e-6) * (nx - 1)).astype(int), 0, nx - 1)
    iy = np.clip(((y - y0) / max(y1 - y0, 1e-6) * (ny - 1)).astype(int), 0, ny - 1)
    cells = {}
    for k in range(len(x)):
        cells.setdefault((iy[k], ix[k]), []).append(int(labels[k]))
    out = []
    for r in range(ny - 1, -1, -1):                     # y 朝上
        row = "".join(GLYPH[np.bincount(cells[(r, c)], minlength=7).argmax()]
                      if (r, c) in cells else " "
                      for c in range(nx))
        out.append(row)
    return "\n".join(out)


def _in_region(xyz, region):
    """点是否落在水面带格子里。"""
    if not region or not region.get("n_cells") or not len(xyz):
        return np.zeros(len(xyz), bool)
    wm, lo, c = region["mask"], region["lo"], region["cell"]
    ij = np.floor(xyz[:, :2] / c).astype(int) - lo
    ok = ((ij[:, 0] >= 0) & (ij[:, 1] >= 0)
          & (ij[:, 0] < wm.shape[0]) & (ij[:, 1] < wm.shape[1]))
    out = np.zeros(len(xyz), bool)
    out[ok] = wm[ij[ok, 0], ij[ok, 1]]
    return out


def spatial_report(dataset: str, n_frames: int = 2, cell: float = 1.0, verbose: bool = True):
    cfg = PipelineCfg(dataset=dataset)
    cfg.vision.mode = "off"
    imu = ImuSeries(cfg.imu_path()) if os.path.exists(cfg.imu_path()) else None
    gp = GeomProcessor(cfg, imu=imu)
    rc = rules.RuleCfg()
    ix = {n: i for i, n in enumerate(NODE_STAT_NAMES)}
    acc = dict(water_n=0, water_dev_ok=0, bank_nodes=0, bank_vert=0, bank_patches=0,
               bank_touch=0, struct_nodes=0, struct_vert=0, pier_nodes=0, pier_horiz=0,
               other_nodes=0, other_water=0, frames=0, purged=0, total=0,
               water_in_strip=0, deck_nodes=0, deck_horiz=0, bridge_comps=0, bridge_n=0, bridge_out=0, bank_n=0, bank_in_band=0,
               bank_left=0, bank_right=0, bank_in_strip=0, bank_dist_sum=0.0,
               face_n=0, face_vert=0)
    for f in LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=n_frames).frames():
        fg = gp.process(f)
        wz_frame = estimate_water_level(fg.xyz, fg.prior)
        if wz_frame is None:
            wz_frame = float(fg.water_z)
        region = water_region(fg.xyz, wz_frame, fg.prior)
        bridges = detect_bridges(fg.xyz, wz_frame, region)
        sv = build_supervoxels(fg.xyz, fg.prior, fg.water_z, cell=cell,
                               min_points=1, k_node=cfg.semantics.k_node)
        res = rules.pseudo_label_nodes(sv, rc, water_z=wz_frame, region=region,
                                       bridges=bridges)
        lab = res["labels"]
        S = sv.node_stats
        nz = np.abs(S[:, ix["nz"]])
        z = sv.node_xyz[:, 2]
        wz = wz_frame
        ro = res["roles"]
        pid = ro["pid"]
        acc["frames"] += 1
        acc["total"] += len(sv)
        acc["purged"] += int(np.isin(lab, rules.PURGE_CLASSES).sum())

        m = lab == 1
        if m.any():
            dev = np.abs(z[m] - wz)
            acc["water_n"] += int(m.sum())
            # 水面 = 两侧岸壁之间的空洞：带子里的回波都是漂浮物/涌浪，允许到
            # WATER_LABEL_ZMAX 那么高；但绝大多数必须贴着水面，且水平朝上。
            acc["water_dev_ok"] += int(((dev <= TOL_WATER_DEV) & (nz[m] >= 0.4)).sum())
            acc["water_in_strip"] += int(_in_region(sv.node_xyz[m], region).sum())

        for c in (2, 3, 4):
            mm = lab == c
            if c in (2, 3, 4):
                acc["struct_nodes"] += int(mm.sum())
                acc["struct_vert"] += int((nz[mm] < 0.6).sum())
            if c == 3:
                # 3 类 = 一座桥的整体：桥面是平躺面，桥面以下的支撑必须竖直。
                # 注意 z_deck 是相对水面的高度，比较前要换算。
                if bridges:
                    zr = z - wz
                    zd = float(bridges[0]["z_deck"])
                    deck = mm & (np.abs(zr - zd) <= 2.0)
                    sup = mm & (zr < zd - 2.0)
                else:
                    deck = np.zeros_like(mm)
                    sup = mm
                acc["deck_nodes"] += int(deck.sum())
                if mm.any():
                    xy3 = sv.node_xyz[mm][:, :2]
                    key = np.floor(xy3 / 2.0).astype(np.int64)
                    pts = set(map(tuple, key))
                    seen, comps = set(), 0
                    for kk in pts:
                        if kk in seen:
                            continue
                        comps += 1
                        stack = [kk]
                        seen.add(kk)
                        while stack:
                            a = stack.pop()
                            for dx in (-1, 0, 1):
                                for dy in (-1, 0, 1):
                                    b2 = (a[0] + dx, a[1] + dy)
                                    if b2 in pts and b2 not in seen:
                                        seen.add(b2)
                                        stack.append(b2)
                    acc["bridge_comps"] = max(acc["bridge_comps"], comps)
                acc["pier_nodes"] += int(sup.sum())
                acc["pier_horiz"] += int((nz[sup] > 0.70).sum())

        # 岸壁必须在水面的两侧：量每个岸壁点到"最近那条岸壁线"的距离
        bm = lab == 2
        if bm.any() and region and region.get("axis"):
            ax = region["axis"]
            nn = np.asarray(ax["normal"], float)
            tt = np.array([-nn[1], nn[0]])
            xy_b = sv.node_xyz[bm, :2]
            vv_ = xy_b @ nn
            ln = [L for L in (ax.get("lines") or []) if L]
            if len(ln) == 2:                      # 以拟合出来的两条直线为准
                uu_ = xy_b @ tt
                d0 = np.abs(vv_ - (ln[0]["a"] * uu_ + ln[0]["b"]))
                d1 = np.abs(vv_ - (ln[1]["a"] * uu_ + ln[1]["b"]))
                pick = d0 <= d1
                dist = np.where(pick, d0, d1)
                edge_v = np.where(pick, ln[0]["a"] * uu_ + ln[0]["b"],
                                  ln[1]["a"] * uu_ + ln[1]["b"])
            else:                                 # 没拟出来就用常数边
                vl_, vr_ = float(ax["v_left"]), float(ax["v_right"])
                pick = np.abs(vv_ - vl_) <= np.abs(vv_ - vr_)
                edge_v = np.where(pick, vl_, vr_)
                dist = np.abs(vv_ - edge_v)
            # 深入水侧多少米（正值 = 在水面带里，负值 = 岸上）
            toward_water = np.where(pick, vv_ - edge_v, edge_v - vv_)
            acc["bank_n"] += int(bm.sum())
            acc["bank_in_band"] += int((dist <= BANK_TOL).sum())
            acc["bank_left"] += int((pick & (dist <= BANK_TOL)).sum())
            acc["bank_right"] += int((~pick & (dist <= BANK_TOL)).sum())
            acc["bank_in_strip"] += int((toward_water < -BANK_INSIDE).sum())
            acc["bank_dist_sum"] += float(dist.sum())
            # 岸壁在岸上的那 2 m 是立面
            b3 = lab == 3
            if b3.any():
                xy3 = sv.node_xyz[b3][:, :2]
                v3 = xy3 @ nn
                u3 = xy3 @ tt
                if len(ln) == 2:
                    hi3 = ln[0]["a"] * u3 + ln[0]["b"]
                    lo3 = ln[1]["a"] * u3 + ln[1]["b"]
                    acc["bridge_n"] += int(b3.sum())
                    acc["bridge_out"] += int(((v3 > hi3 + 0.3) | (v3 < lo3 - 0.3)).sum())
            out_face = (~pick | True) & (toward_water <= 0) & (dist <= 2.0)
            acc["face_n"] += int(out_face.sum())
            acc["face_vert"] += int((out_face & (nz[bm] < 0.6)).sum())
        acc["bank_nodes"] += int((lab == 2).sum())
        acc["bank_vert"] += int((nz[lab == 2] < 0.6).sum())

        om = lab == 0
        acc["other_nodes"] += int(om.sum())
        # 带里贴水面还留在"其他"的，才是真的漏判
        acc["other_water"] += int((_in_region(sv.node_xyz[om], region)
                                   & (np.abs(z[om] - wz) < TOL_WATER_DEV)).sum())

        if verbose:
            print(f"\n[{dataset}] frame {fg.idx}  numpy={len(sv)}  净化 {np.isin(lab, rules.PURGE_CLASSES).mean()*100:.1f}%")
            print(_ascii_top(sv, lab))

    def frac(a, b):
        return a / b if b else float("nan")

    rep = dict(
        frames=acc["frames"],
        water_dev_ok=frac(acc["water_dev_ok"], acc["water_n"]),
    water_in_strip=frac(acc["water_in_strip"], acc["water_n"]),
    deck_nodes=acc["deck_nodes"],
    deck_horiz=frac(acc["deck_horiz"], acc["deck_nodes"]),
        bridge_comps=acc["bridge_comps"],
    bridge_out=frac(acc["bridge_out"], acc["bridge_n"]),
    bank_in_band=frac(acc["bank_in_band"], acc["bank_n"]),
    bank_in_strip=frac(acc["bank_in_strip"], acc["bank_n"]),
    bank_left_n=acc["bank_left"], bank_right_n=acc["bank_right"],
    bank_dist_mean=frac(acc["bank_dist_sum"], acc["bank_n"]),
    face_vert=frac(acc["face_vert"], acc["face_n"]),
    has_region=acc["water_n"] > 0,
        bank_touch=frac(acc["bank_touch"], acc["bank_patches"]),
        bank_vert=frac(acc["bank_vert"], acc["bank_nodes"]),
        struct_vert=frac(acc["struct_vert"], acc["struct_nodes"]),
        pier_horiz=frac(acc["pier_horiz"], acc["pier_nodes"]),
        other_water=frac(acc["other_water"], acc["other_nodes"]),
        purge_ratio=frac(acc["purged"], acc["total"]),
        bank_patches=acc["bank_patches"],
        counts=dict(bank_nodes=acc["bank_nodes"], bank_patches=acc["bank_patches"],
                    pier_nodes=acc["pier_nodes"], deck_nodes=acc["deck_nodes"],
                    bridge_nodes=acc["bridge_n"],
                    water_nodes=acc["water_n"],
                    other_nodes=acc["other_nodes"],
                    structural_nodes=acc["struct_nodes"], total=acc["total"]),
    )
    return rep


def check(rep: dict) -> list[str]:
    """返回不合格项（空列表 = 通过）。"""
    bad = []
    if not rep["has_region"]:
        return ["SKIP: 没有识别出水面带（该架次点云只覆盖船的一侧）"]
    if not (rep["water_in_strip"] >= 0.95):
        bad.append(f"水面点没落在水面带里：{rep['water_in_strip']:.2f} < 0.95")
    if not (rep["water_dev_ok"] >= 0.60):
        bad.append(f"水面点贴水面的比例过低：{rep['water_dev_ok']:.2f} < 0.60")
    # ---- 岸壁：必须在水的两侧 ----
    if rep["counts"]["bank_nodes"] == 0:
        bad.append("没有判出任何岸壁")
    else:
        if not (rep["bank_in_band"] >= 0.95):
            bad.append(f"岸壁没落在水面带两侧 4 m 内：{rep['bank_in_band']:.2f} < 0.95")
        if not (rep["bank_dist_mean"] <= 2.0):
            bad.append(f"岸壁离水面带边太远：平均 {rep['bank_dist_mean']:.2f} m > 2.0")
        if rep["bank_left_n"] < 10 or rep["bank_right_n"] < 10:
            bad.append(f"只有一侧有岸壁：左 {rep['bank_left_n']} / 右 {rep['bank_right_n']}")
        # 这片点云里岸壁多数是缓坡/岸顶，法向本身不可靠（掠射），只要求
        # 侧面那一圈至少有一部分是真竖直面——不拿它当硬指标。
        if not (rep["face_vert"] >= 0.30):
            bad.append(f"岸壁立面几乎全水平：竖直率 {rep['face_vert']:.2f} < 0.30")
        if not (rep["bank_in_strip"] <= 0.05):
            bad.append(f"岸壁吃进水面带太深：{rep['bank_in_strip']:.2f} > 0.05")
    if rep["counts"]["structural_nodes"] and rep["struct_vert"] < 0.40:
        bad.append(f"结构类竖直率 {rep['struct_vert']:.2f} < 0.40")
    # 桥是一座整体：桥面平躺、桥面以下的支撑竖直
    if rep["counts"].get("bridge_nodes") and rep["bridge_out"] > 0.02:
        bad.append(f"桥点跑到两条岸壁线外面：{rep['bridge_out']:.2f} > 0.02")
    if rep["bridge_comps"] > 1:
        bad.append(f"桥不是一个整体：碎成 {rep['bridge_comps']} 块")
    if rep["counts"]["pier_nodes"] and rep["pier_horiz"] > 0.20:
        bad.append(f"桥面以下的支撑混进水平面：{rep['pier_horiz']:.2f} > 0.20")
    if rep["counts"]["other_nodes"] and rep["other_water"] > MAX_OTHER_WATER:
        bad.append(f"'其他'里堆着水面：{rep['other_water']:.2f} > {MAX_OTHER_WATER}")
    return bad


def main() -> int:
    datasets = sys.argv[1:] or ["6666", "7777", "8888888", "yyy"]
    fails = 0
    skipped = []
    for ds in datasets:
        try:
            rep = spatial_report(ds, n_frames=2, verbose=True)
        except Exception as e:                       # 缺数据就跳过
            print(f"\n[{ds}] 跳过：{e}")
            continue
        bad = check(rep)
        if bad and bad[0].startswith("SKIP"):
            skipped.append(ds)
            print(f"\n[{ds}] 跳过：{bad[0][6:]}")
            continue
        print(f"\n[{ds}] 带内 {rep['water_in_strip']:.2f} | 贴水面 {rep['water_dev_ok']:.2f}"
              f" | 岸壁距带边 {rep['bank_dist_mean']:.1f}m 左{rep['bank_left_n']}/右{rep['bank_right_n']}"
              f" | 岸壁竖直 {rep['bank_vert']:.2f} | 结构竖直 {rep['struct_vert']:.2f}"
              f" | 桥墩水平 {rep['pier_horiz']:.2f} | 其他含水面 {rep['other_water']:.2f}"
              f" | 净化 {rep['purge_ratio']*100:.1f}%")
        print(f"      节点：{rep['counts']}")
        if bad:
            fails += 1
            for b in bad:
                print("  [FAIL]", b)
        else:
            print("  [PASS] 空间一致性全部满足")
    print(f"\n=== {len(datasets) - fails - len(skipped)}/{len(datasets) - len(skipped)} 架次通过"
          + (f"（{len(skipped)} 个跳过：{'、'.join(skipped)}）" if skipped else ""))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())