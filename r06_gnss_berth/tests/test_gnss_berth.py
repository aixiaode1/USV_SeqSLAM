"""r06 GNSS 降级切换 + 近泊位：单测（无外部数据，全部合成）。

覆盖：
  1. 单帧质量判据：好/坏观测分类正确；
  2. 状态机迟滞：进入降级要连续 N 帧，回切要连续 M 帧，不抖动；
  3. 遮挡过程：GNSS → WEAK → DEAD_RECKONING → LOST，恢复后回 GNSS；
  4. 融合权重：GNSS 可用 1.0、weak 0.5、降级 0；
  5. 经纬度 ↔ 局部坐标往返；
  6. 泊位双阈值：进入/离开事件各一次，边界不抖；
  7. 匹配跳变保护：单帧位移超上限被截断。

    python r06_gnss_berth/tests/test_gnss_berth.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r06_gnss_berth import fusion as F          # noqa: E402
from r06_gnss_berth import monitor as M         # noqa: E402

PASS = 0
FAIL = 0

def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[OK ] {name} {detail}")
    else:
        FAIL += 1
        print(f"[FAIL] {name} {detail}")

def good_obs(t=0.0, quality=4, n_sat=12, hdop=1.0, pdop=1.5):
    return M.GnssObs(t=t, lat=30.5, lon=114.3, quality=quality, n_sat=n_sat,
                     hdop=hdop, pdop=pdop, speed=1.0)

def bad_obs(t=0.0):
    return M.GnssObs(t=t, lat=float("nan"), lon=float("nan"), quality=0, n_sat=3,
                     hdop=8.0, pdop=15.0, speed=1.0)

def test_judge():
    mon = M.GnssMonitor(M.GnssCfg())
    o = mon.judge(good_obs())
    check("好观测判为 good", o.good and not o.reasons)
    o2 = mon.judge(bad_obs())
    check("坏观测判为 not good", (not o2.good) and "quality=0" in "|".join(o2.reasons))
    o3 = mon.judge(M.GnssObs(t=0, lat=30.5, lon=114.3, quality=4, n_sat=2,
                             hdop=1.0, pdop=1.5, speed=1.0))
    check("卫星数不足判为 not good", not o3.good)
    o4 = mon.judge(M.GnssObs(t=0, lat=30.5, lon=114.3, quality=4, n_sat=12,
                             hdop=1.0, pdop=99.0, speed=1.0))
    check("PDOP 过大判为 not good", not o4.good)

def test_hysteresis():
    cfg = M.GnssCfg(weak_enter=3, demote_enter=5, recover_enter=4, lost_enter=100)
    mon = M.GnssMonitor(cfg)
    for k in range(10):
        mon.step(good_obs(t=k * 0.1))
    check("连续有效进入 GNSS", mon.state == M.SourceState.GNSS)
    # 前两帧无效：还不该降级
    mon.step(bad_obs(t=1.0))
    mon.step(bad_obs(t=1.1))
    check("无效 2 帧不抖动", mon.state == M.SourceState.GNSS,
          f"state={mon.state.value}")
    mon.step(bad_obs(t=1.2))
    check("无效 3 帧进入 WEAK", mon.state == M.SourceState.GNSS_WEAK)
    mon.step(bad_obs(t=1.3))
    mon.step(bad_obs(t=1.4))
    check("无效 5 帧降级 DR", mon.state == M.SourceState.DEAD_RECKONING)
    # 回切需要 4 帧
    for k in range(3):
        mon.step(good_obs(t=1.5 + k * 0.1))
    check("有效 3 帧仍不回切", mon.state == M.SourceState.DEAD_RECKONING)
    mon.step(good_obs(t=1.8))
    check("有效 4 帧回切 GNSS", mon.state == M.SourceState.GNSS)

def test_occlusion_sequence():
    cfg = M.GnssCfg(weak_enter=2, demote_enter=4, lost_enter=10, recover_enter=3)
    mon = M.GnssMonitor(cfg)
    for k in range(20):
        mon.step(good_obs(t=k * 0.1))
    seen = []
    for k in range(30):
        mon.step(bad_obs(t=2.0 + k * 0.1))
        seen.append(mon.state)
    check("遮挡过程到达 LOST", M.SourceState.LOST in seen)
    # 状态必须按 GNSS→WEAK→DR→LOST 单调推进，不允许回跳
    order = ["GNSS", "GNSS_WEAK", "DEAD_RECKONING", "LOST"]
    idx = [order.index(s.value) for s in seen]
    check("降级顺序单调不回跳", all(b >= a for a, b in zip(idx, idx[1:])),
          f"states={[s.value for s in seen[:14]]}")
    for k in range(10):
        mon.step(good_obs(t=5.0 + k * 0.1))
    check("遮挡结束回切 GNSS", mon.state == M.SourceState.GNSS)

def test_weights():
    # 回切需要连续 recover_enter 帧，这里给足帧数再测权重
    mon = M.GnssMonitor(M.GnssCfg(weak_enter=1, demote_enter=2, recover_enter=3))
    for k in range(5):
        mon.step(good_obs(t=k * 0.1))
    check("恢复后 GNSS 权重 1", mon.gnss_weight == 1.0, f"state={mon.state.value}")
    mon.state = M.SourceState.GNSS_WEAK
    check("WEAK 权重 0.5", mon.gnss_weight == 0.5)
    mon.state = M.SourceState.DEAD_RECKONING
    check("DR 权重 0", mon.gnss_weight == 0.0)
    check("DR 协方差随时间膨胀", mon.covariance(100.0) > mon.covariance(0.0))

def test_ll_roundtrip():
    cfg = F.FusionCfg(lat0=30.5, lon0=114.3)
    x, y = F.ll_to_xy(30.5001, 114.3001, cfg)
    lat = y / F.M_PER_DEG_LAT + 30.5
    lon = x / (F.M_PER_DEG_LAT * np.cos(np.radians(30.5))) + 114.3
    check("经纬度往返一致", abs(lat - 30.5001) < 1e-9 and abs(lon - 114.3001) < 1e-9)
    check("局部坐标正北为正", F.ll_to_xy(30.51, 114.3, cfg)[1] > 0)

def test_berth_events():
    bd = F.BerthDetector(F.BerthCfg(enter_dist=8.0, exit_dist=14.0,
                                    min_stay=3, min_leave=3))
    berth = np.array([[0.0, 0.0]])
    # 远处 10 帧
    for k in range(10):
        bd.step(k, k * 0.1, 30.0, 0.0, berth)
    check("远离泊位无事件", not bd.events and not bd.in_berth)
    # 靠近 6 帧
    for k in range(10, 16):
        bd.step(k, k * 0.1, 2.0, 0.0, berth)
    check("靠近产生 enter", bd.in_berth and len(bd.events) == 1
          and bd.events[0].kind == "enter")
    # 在边界抖 2 帧（14.5 < exit 14? 不，取 13.5 在 enter/exit 之间）
    for k in range(16, 18):
        bd.step(k, k * 0.1, 13.5, 0.0, berth)
    check("迟滞区内不产生 exit", len(bd.events) == 1)
    # 远离 5 帧
    for k in range(18, 23):
        bd.step(k, k * 0.1, 40.0, 0.0, berth)
    check("离开产生 exit", len(bd.events) == 2 and bd.events[1].kind == "exit")

def test_jump_guard():
    traj = F.FusedTrajectory(F.FusionCfg(max_step=2.0))
    mon = M.GnssMonitor(M.GnssCfg())
    mon.state = M.SourceState.DEAD_RECKONING       # 无 GNSS 校正
    row = traj.project((100.0, 0.0), mon, dt=0.1)
    check("单帧跳变被截断", abs(row["x"] - 2.0) < 1e-9, f"x={row['x']}")

def test_berth_payload():
    """论文内容 6：近泊位输出"位姿 + 静态构筑物点云"。"""
    # 世界系：岸壁(2)、桥墩(3)、泊位(4)、水面(1)、植被(5)
    xyz = np.array([
        [1.0, 5.0, 1.0], [2.0, 6.0, 1.2],        # 岸壁 2
        [3.0, 7.0, 0.5],                         # 桥墩 3
        [4.0, 8.0, 0.3], [5.0, 8.5, 0.3],        # 泊位 4
        [6.0, 9.0, -0.1],                        # 水面 1
        [7.0, 10.0, 2.0],                        # 植被 5
        [80.0, 80.0, 1.0],                       # 远处的岸壁（超出半径）
    ])
    labels = np.array([2, 2, 3, 4, 4, 1, 5, 2])
    body = F.collect_static_points(xyz, labels, (0.0, 0.0), 0.0, radius=30.0)
    # 只保留静态类 2/3/4，共 5 个（远处那个被半径筛掉）
    check("泊位点云只含静态构筑物", len(body) == 5, f"n={len(body)}")
    check("水面/植被被排除", np.all(np.abs(body[:, 2] - (-0.1)) > 1e-9)
          and np.all(np.abs(body[:, 2] - 2.0) > 1e-9))
    # 船体 yaw=90°：世界点 (1,5) 在船体系应为 (5,-1)
    body90 = F.collect_static_points(xyz, labels, (0.0, 0.0), np.pi / 2, radius=30.0)
    check("点云按船体系旋转",
          abs(body90[0, 0] - 5.0) < 1e-9 and abs(body90[0, 1] + 1.0) < 1e-9,
          f"xy=({body90[0,0]:.2f},{body90[0,1]:.2f})")
    p = F.BerthPayload(idx=1, t=0.1, pose=(1.0, 2.0, 0.3),
                       points_body=body, nearest_berth_dist=7.2, state="GNSS")
    s = p.summary()
    check("负载摘要含位姿与点数", s["n_points"] == 5 and len(s["pose"]) == 3)

def main():
    print("=== r06 GNSS 降级 + 近泊位 ===")
    test_judge()
    test_hysteresis()
    test_occlusion_sequence()
    test_weights()
    test_ll_roundtrip()
    test_berth_events()
    test_jump_guard()
    test_berth_payload()
    print(f"\n=== {PASS}/{PASS + FAIL} passed ===")
    sys.exit(0 if FAIL == 0 else 1)

if __name__ == "__main__":
    main()