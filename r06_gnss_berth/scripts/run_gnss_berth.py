"""r06 合成实验：GNSS 遮挡 → 降级递推 → 回切 GNSS + 近泊位输出。

为什么用合成：
  三架次数据里没有 GNSS（`check_data` 报 WARN：缺 `GNSS/*.nmea|csv`），
  也没有带时间戳的泊位标注。本脚本按真实遮挡的物理特征（卫星数骤降、
  PDOP 飙升、坐标跳变）合成一段 GNSS 序列，验证状态机与融合/泊位逻辑，
  并给出可复现的量化结果；真实数据到位后同一套代码直接换输入即可。

输入：
  - 无外部数据（合成）
输出：
  - `outputs/gnss_berth.json`：状态分布、切换事件、轨迹误差、泊位事件
可调参数：
  - `--frames`、`--occlude`（遮挡起止帧）、`--noise`、`--seed`

    python r06_gnss_berth/scripts/run_gnss_berth.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r06_gnss_berth.fusion import (BerthCfg, BerthDetector, BerthPayload, FusionCfg,
                                   FusedTrajectory, collect_static_points, ll_to_xy)
from r06_gnss_berth.monitor import GnssCfg, GnssMonitor, GnssObs, SourceState
from common.utils.ply import write_ply

OUT_JSON = "outputs/gnss_berth.json"

def make_world(n: int, rng: np.random.Generator):
    """合成一条沿河道往返的航迹（局部 x 东、y 北），并布置一片泊位点。"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # 沿河道折返：x 前进 + 轻微摆动；最后 25% 回到起点附近靠泊
    x = 30.0 * np.sin(t / 2.0)
    y = 12.0 * np.sin(t)
    gt = np.column_stack([x, y])
    # 航向 = 轨迹切向（供近泊位输出的位姿使用）
    yaw = np.arctan2(np.gradient(y), np.gradient(x))
    gt = np.column_stack([gt, yaw])
    # 泊位：一段岸线上的密集点（类 4），在 (0, -12) 附近
    berth = np.column_stack([np.linspace(-4, 4, 20), np.full(20, -12.0)])
    return gt, berth

def make_static_cloud(berth: np.ndarray, rng: np.random.Generator):
    """合成世界系"静态构筑物点云 + 语义标签"，模拟语义净化后的输出。

    标签约定（与 `r01_purification/semantics/rules.py` 一致）：
      1 水面 / 2 岸壁 / 3 桥墩 / 4 泊位构筑物 / 5 植被 / 6 动态漂浮物。
    这里放岸壁(2)、桥墩(3)、泊位(4) 作为"应输出的静态点"，并混入水面(1) 与
    植被(5) 作为干扰 —— 用来验证 `collect_static_points` 只挑静态类。
    """
    pts, labs = [], []
    wall = np.column_stack([np.linspace(-55, 55, 600), np.full(600, -18.0),
                            rng.normal(1.0, 0.15, 600)])
    pts.append(wall); labs.append(np.full(len(wall), 2))
    pier = np.column_stack([np.linspace(-50, 50, 40), np.full(40, -26.0),
                            rng.normal(0.6, 0.1, 40)])
    pts.append(pier); labs.append(np.full(len(pier), 3))
    bpts = np.column_stack([berth[:, 0], berth[:, 1],
                            rng.normal(0.4, 0.08, len(berth))])
    pts.append(bpts); labs.append(np.full(len(bpts), 4))
    water = np.column_stack([rng.uniform(-55, 55, 400), rng.uniform(-12, 12, 400),
                             np.full(400, -0.1)])
    pts.append(water); labs.append(np.full(len(water), 1))
    veg = np.column_stack([rng.uniform(-40, 40, 120), rng.uniform(-40, -22, 120),
                           rng.normal(2.0, 0.5, 120)])
    pts.append(veg); labs.append(np.full(len(veg), 5))
    return np.vstack(pts), np.concatenate(labs)

def gnss_from_truth(gt: np.ndarray, occlude: tuple[int, int], rng: np.random.Generator):
    """真值轨迹 → GNSS 观测；遮挡区间内卫星数/PDOP 恶化。"""
    out = []
    for k, (x, y) in enumerate(gt[:, :2]):
        occ = occlude[0] <= k < occlude[1]
        if occ:
            n_sat = int(rng.integers(2, 6))
            pdop = float(rng.uniform(8.0, 20.0))
            hdop = float(rng.uniform(4.0, 10.0))
            quality = int(rng.choice([0, 1]))
            noise = 4.0
        else:
            n_sat = int(rng.integers(9, 15))
            pdop = float(rng.uniform(0.8, 2.5))
            hdop = float(rng.uniform(0.5, 1.5))
            quality = 4
            noise = 0.6
        out.append(GnssObs(t=k * 0.1,
                           # 与 fusion.ll_to_xy 一致：x → 东(经度)、y → 北(纬度)
                           lat=y / 111320.0 + 30.5,
                           lon=x / (111320.0 * np.cos(np.radians(30.5))) + 114.3,
                           quality=quality, n_sat=n_sat, hdop=hdop, pdop=pdop,
                           speed=1.2))
        out[-1]._noise = noise
        out[-1]._true = (x, y)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--occlude", default="60,120", help="遮挡起止帧，如 60,120")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--berth-ply", default="outputs/berth_static_6666.ply",
                    help="近泊位静态构筑物点云（船体系）输出路径")
    args = ap.parse_args()
    a, b = (int(v) for v in args.occlude.split(","))
    rng = np.random.default_rng(args.seed)

    gt, berth = make_world(args.frames, rng)
    obs_list = gnss_from_truth(gt, (a, b), rng)

    # 局部原点取**首帧有效 GNSS**：这正是真实系统的做法（否则绝对坐标会把轨迹
    # 整体拉偏几十米，观察到的"误差"其实是坐标系不一致）。
    first_good = next((o for o in obs_list if o.good), obs_list[0])
    fcfg = FusionCfg(lat0=first_good.lat, lon0=first_good.lon)
    mon = GnssMonitor(GnssCfg())
    traj = FusedTrajectory(fcfg)
    # 起点设为首帧真值；`project()` 首次拿到有效 GNSS 时用 `_offset` 把绝对
    # 坐标平移到同一坐标系，所以这里不需要手工换算。
    traj.x, traj.y = float(gt[0, 0]), float(gt[0, 1])
    bd = BerthDetector(BerthCfg())

    # SLAM 相对位移 = 真值差分（船体系近似：这里直接用世界系小步长代替）
    prev = gt[0, :2]
    err = []
    # 合成"世界系静态构筑物点云 + 语义标签"，用于论文要求的近泊位点云输出。
    # 岸壁(2)沿泊位后方、泊位构筑物(4)沿泊位线、水面(1)与植被(5)混入作干扰。
    static_xyz, static_lab = make_static_cloud(berth, rng)
    payloads: list[BerthPayload] = []
    for k, obs in enumerate(obs_list):
        mon.step(obs, to_xy=lambda la, lo: ll_to_xy(la, lo, fcfg))
        step = gt[k, :2] - prev if k > 0 else np.zeros(2)
        prev = gt[k, :2]
        # GNSS 可用时加一点正常观测噪声；遮挡段靠递推（不加噪）
        if mon.state == SourceState.GNSS:
            step = step + rng.normal(0, 0.02, 2)
        fused = traj.project((step[0], step[1]), mon, dt=0.1)
        e = np.linalg.norm(np.array([fused["x"], fused["y"]]) - gt[k, :2])
        err.append(e)
        ev = bd.step(k, k * 0.1, fused["x"], fused["y"], berth)
        # 近泊位阶段（进入泊位后）输出位姿 + 静态构筑物点云
        if bd.in_berth:
            pts = collect_static_points(static_xyz, static_lab,
                                        (fused["x"], fused["y"]),
                                        float(gt[k, 2]), radius=20.0)
            payloads.append(BerthPayload(idx=k, t=k * 0.1,
                                         pose=(fused["x"], fused["y"], float(gt[k, 2])),
                                         points_body=pts,
                                         nearest_berth_dist=bd.min_dist,
                                         state=mon.state.value))

    err = np.asarray(err)
    occ_mask = np.zeros(args.frames, dtype=bool)
    occ_mask[a:b] = True
    summary = dict(
        dataset="synthetic", frames=args.frames, occlude=[a, b], seed=args.seed,
        monitor=mon.summary(),
        fusion=dict(err_all=float(np.sqrt(np.mean(err ** 2))),
                    err_gnss=float(np.sqrt(np.mean(err[~occ_mask] ** 2))) if (~occ_mask).any() else None,
                    err_occluded=float(np.sqrt(np.mean(err[occ_mask] ** 2))) if occ_mask.any() else None,
                    err_max=float(err.max())),
        berth=bd.summary(),
        berth_events=[e.as_row() for e in bd.events],
        # 论文内容 6 的"近泊位输出位姿与静态构筑物点云"：记录每帧负载摘要，
        # 并把第一帧的静态点写成 PLY，供靠泊控制/CloudCompare 直接查看。
        berth_payload=dict(n_frames=len(payloads),
                           frames=[p.summary() for p in payloads[:5]],
                           ply=os.path.abspath(args.berth_ply) if payloads else None),
        final_row=traj.rows[-1] if traj.rows else None,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if payloads:
        first = payloads[0]
        n_static = len(first.points_body)
        write_ply(args.berth_ply, first.points_body,
                  scalars={"cls": np.full(n_static, 0.0)})     # 已按静态类筛过
        print(f"近泊位输出：{len(payloads)} 帧；首帧 {n_static} 个静态点 → {args.berth_ply}")

    print(f"帧数 {args.frames}，遮挡区间 [{a},{b})")
    print(f"状态分布 {mon.summary()['counts']}；切换事件 {len(mon.events)} 次")
    for e in mon.events:
        print(f"  t={e.t:6.2f}s  {e.frm.value:>15s} → {e.to.value:<15s} ({e.reason})")
    print(f"轨迹误差：全程 RMS {summary['fusion']['err_all']:.2f} m，"
          f"GNSS 段 {summary['fusion']['err_gnss']:.2f} m，"
          f"遮挡段 {summary['fusion']['err_occluded']:.2f} m")
    print(f"泊位事件 {summary['berth']}：{summary['berth_events']}")
    print(f"输出 {args.out}")

if __name__ == "__main__":
    main()