"""采集程序校验：Livox 包解码、NMEA 解析、模拟采集落盘格式。

输入：
  - 构造的二进制包 / NMEA 文本（无需硬件）
输出：
  - 控制台 PASS/FAIL；`OUT_DIR` 下的模拟采集文件（跑完删除）
可调参数：
  - `TMP = outputs/_acq_test`（模拟落盘目录）、`SIM_SECONDS = 3.0`

    python r07_dataset/tests/test_acq.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from r07_dataset.acquisition import protocol, sources, streams    # noqa: E402

TMP = os.path.join(ROOT, "outputs", "_acq_test")
TMP_STREAMS = os.path.join(ROOT, "outputs", "_acq_test_streams")
SIM_SECONDS = 3.0
STREAM_SECONDS = 1.5


def build_points_packet(points, ts_ns=1_700_000_000_000_000, data_type=0x01):
    hdr = struct.pack("<BBBBIBBQ", 0, 1, 1, 0, 0, data_type, 0, ts_ns)
    body = b"".join(struct.pack("<iiiBB", int(x * 1000), int(y * 1000), int(z * 1000),
                                int(r), 0) for x, y, z, r in points)
    return hdr + body


def build_imu_packet(gyro, acc, ts_ns=1_700_000_000_000_000):
    hdr = struct.pack("<BBBBIBBQ", 0, 0, 1, 0, 0, 0x00, 0, ts_ns)
    return hdr + struct.pack("<6f", *gyro, *acc)


def test_protocol():
    print("=== Livox 包解码 ===")
    pts = [(1.234, -2.5, 0.06, 80), (10.0, 0.0, 1.0, 200), (0.0, 0.0, 0.0, 1)]
    pkt = build_points_packet(pts)
    kind, pl = protocol.decode_livox(pkt)
    assert kind == "points", kind
    assert pl["n_ok"] == 3, pl["n_ok"]
    err = np.abs(pl["xyz"] - np.array([[p[0], p[1], p[2]] for p in pts])).max()
    assert err < 1e-3, err
    assert int(pl["t_ns"]) == 1_700_000_000_000_000
    print(f"  点云包：3 点，坐标误差 {err*1e3:.3f} mm，refl={pl['refl'].tolist()}  OK")

    imu = build_imu_packet((0.01, -0.02, 0.03), (0.1, 0.2, 9.81))
    kind, pl = protocol.decode_livox(imu)
    assert kind == "imu", kind
    assert abs(pl["acc"][2] - 9.81) < 1e-5
    print(f"  IMU 包：gyro={tuple(round(v,3) for v in pl['gyro'])} acc_z={pl['acc'][2]:.2f}  OK")

    # 超量程点应被过滤
    bad = build_points_packet([(500.0, 0, 0, 10), (1.0, 1.0, 1.0, 10)])
    kind, pl = protocol.decode_livox(bad)
    assert pl["n_ok"] == 1, pl["n_ok"]
    print("  超量程点被剔除（500 m → 剩 1 点）  OK")

    kind, pl = protocol.decode_livox(b"\x01\x02")
    assert kind == "unknown"
    print("  短包不崩溃  OK")


def test_nmea():
    print("=== NMEA 解析 ===")

    def cs(s):
        c = 0
        for ch in s[1:]:
            c ^= ord(ch)
        return f"{s}*{c:02X}"

    gga = cs("$GNGGA,082134.00,3032.1234,N,11418.5678,E,4,18,0.7,5.0,M,0,M,,")
    rec = protocol.parse_nmea(gga)
    assert rec["kind"] == "GGA" and rec["quality"] == 4 and rec["n_sat"] == 18
    assert abs(rec["lat"] - (30 + 32.1234 / 60)) < 1e-9, rec["lat"]
    assert abs(rec["lon"] - (114 + 18.5678 / 60)) < 1e-9
    print(f"  北纬/东经：{rec['lat']:.6f}, {rec['lon']:.6f}  卫 {rec['n_sat']} Q{rec['quality']}  OK")

    gga_s = cs("$GNGGA,082134.00,3032.1234,S,11418.5678,W,1,6,4.2,5.0,M,0,M,,")
    r2 = protocol.parse_nmea(gga_s)
    assert r2["lat"] < 0 and r2["lon"] < 0
    print("  南纬/西经取负  OK")

    rmc = cs("$GNRMC,082134.00,A,3032.1234,N,11418.5678,E,2.00,45.0,061226,,A")
    r3 = protocol.parse_nmea(rmc)
    assert r3["kind"] == "RMC" and abs(r3["speed_knots"] - 2.0) < 1e-9
    print(f"  RMC：{r3['speed_knots']*protocol.KNOT:.2f} m/s，航向 {r3['course']:.0f}°  OK")

    bad = gga[:-2] + "00"
    assert protocol.parse_nmea(bad) is None
    print("  校验和错误被拒  OK")

    epoch = protocol.nmea_to_epoch("082134.00", "061226")
    assert epoch is not None and epoch > 1.7e9
    print(f"  UTC→epoch：{epoch:.1f}  OK")


def test_sim_capture():
    print("=== 模拟采集落盘 ===")
    from r07_dataset.acquisition import acq
    if os.path.exists(TMP):
        shutil.rmtree(TMP)
    cfg = acq.load_cfg("")
    cfg.update(raw_root=TMP, session="_t", simulate=True, camera_fps=5,
               video_size="320x180", duration=SIM_SECONDS + 1, status_period=0)
    app = acq.Acq(cfg)
    app.run(SIM_SECONDS)

    d = os.path.join(TMP, "LIDAR", "_t_radar.csv")
    assert os.path.exists(d), d
    head = open(d, encoding="utf-8").readline().strip()
    assert head == "x,y,z,power,timestamp", head
    n_rows = sum(1 for _ in open(d, encoding="utf-8")) - 1
    assert n_rows > 10000, n_rows
    print(f"  点云 CSV：{n_rows} 行，表头正确  OK")

    imu = os.path.join(TMP, "IMU", "_t_imu.csv")
    h2 = open(imu, encoding="utf-8").readline().strip()
    assert h2.startswith("timestamp,pitch,roll,yaw,angular_velocity_x"), h2
    print("  IMU CSV 列名与现有架次一致  OK")

    vid = os.path.join(TMP, "videoi", "_t.mp4")
    assert os.path.exists(vid) and os.path.getsize(vid) > 1000
    fr = os.path.join(TMP, "camera", "_t_frames.csv")
    n_frame = sum(1 for _ in open(fr, encoding="utf-8")) - 1
    print(f"  视频 {os.path.getsize(vid)/1e3:.0f} KB，时间戳 {n_frame} 行  OK")

    gn = os.path.join(TMP, "GNSS", "_t_gnss.csv")
    d2 = open(gn, encoding="utf-8").read().splitlines()
    assert d2[0].startswith("utc,lat,lon"), d2[0]
    print(f"  GNSS：{len(d2)-1} 条（含 GGA+RMC+GSA 合并）  OK")

    meta = os.path.join(TMP, "acq_logs", "_t_session.json")
    m = json.load(open(meta, encoding="utf-8"))
    assert m["stats"]["frames"] > 0 and m["clock_offset_wall_minus_lidar_s"] is not None
    assert m["streams"] == {key: True for key in streams.STREAM_KEYS}, m["streams"]
    assert set(m["files"]) == {"lidar", "imu", "video", "camera_frames",
                               "gnss_nmea", "gnss_csv"}, set(m["files"])
    print(f"  session.json：{m['stats']['frames']} 帧，全选=四路一起采，"
          f"墙钟-雷达偏移 {m['clock_offset_wall_minus_lidar_s']:.2f}s  OK")

    calib = os.path.join(TMP, "calib", "_t.json")
    assert os.path.exists(calib)
    print("  calib 模板已生成  OK")

    shutil.rmtree(TMP, ignore_errors=True)


def test_camera_open_failure_retries():
    print("=== 相机打不开时不崩溃 ===")
    src = sources.CameraRtsp("rtsp://example.invalid/stream", fps=5, reconnect_s=0.01)
    calls = {"n": 0}
    orig = sources.open_rtsp

    def fake_open(_cv2, _url, timeout_ms=5000):
        calls["n"] += 1
        if calls["n"] >= 2:
            src.stop_event.set()
        return None

    sources.open_rtsp = fake_open
    try:
        src.run()
    finally:
        sources.open_rtsp = orig
    assert calls["n"] >= 2, calls["n"]
    assert src.stats["errors"] >= 2, src.stats
    print("  RTSP 返回 None 时记录错误并重试，不抛异常  OK")


def test_stream_selection():
    print("=== 分开采集 / 任意组合 ===")
    from r07_dataset.acquisition import acq
    if os.path.exists(TMP_STREAMS):
        shutil.rmtree(TMP_STREAMS)

    assert streams.parse("lidar,gnss") == {
        "lidar": True, "camera": False, "gnss": True, "imu": False}
    assert streams.parse("all") == streams.all_true()
    assert streams.parse("点云+IMU") == {
        "lidar": True, "camera": False, "gnss": False, "imu": True}
    old_cfg = {"imu": False}
    old_selected = streams.ensure(old_cfg)
    assert old_selected["imu"] is False
    assert all(old_selected[key] for key in ("lidar", "camera", "gnss"))
    print("  streams 解析/全选/旧 imu 配置兼容  OK")

    modes = ("lidar", "camera", "gnss", "imu")
    expected_paths = {
        "lidar": [("LIDAR", "{name}_radar.csv")],
        "camera": [("videoi", "{name}.mp4"), ("camera", "{name}_frames.csv")],
        "gnss": [("GNSS", "{name}_gnss.nmea"), ("GNSS", "{name}_gnss.csv")],
        "imu": [("IMU", "{name}_imu.csv")],
    }
    expected_files = {
        "lidar": {"lidar"},
        "camera": {"video", "camera_frames"},
        "gnss": {"gnss_nmea", "gnss_csv"},
        "imu": {"imu"},
    }
    stat_key = {"lidar": "frames", "camera": "video_frames",
                "gnss": "gnss_lines", "imu": "imu"}

    for mode in modes:
        name = f"_s_{mode}"
        root = os.path.join(TMP_STREAMS, mode)
        cfg = acq.load_cfg("")
        cfg.update(raw_root=root, session=name, simulate=True, camera_fps=5,
                   video_size="320x180", duration=STREAM_SECONDS + 1,
                   status_period=0)
        cfg["streams"] = streams.parse(mode)
        app = acq.Acq(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            app.run(STREAM_SECONDS)

        meta = os.path.join(root, "acq_logs", f"{name}_session.json")
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        assert m["streams"] == streams.parse(mode), m["streams"]
        assert set(m["files"]) == expected_files[mode], set(m["files"])
        assert m["stats"][stat_key[mode]] > 0, m["stats"]
        for other_mode in modes:
            for subdir, pattern in expected_paths[other_mode]:
                path = os.path.join(root, subdir, pattern.format(name=name))
                if other_mode == mode:
                    assert os.path.exists(path) and os.path.getsize(path) > 0, path
                else:
                    assert not os.path.exists(path), path
        print(f"  仅采 {mode:<6}：只生成 {sorted(expected_files[mode])}  "
              f"（{m['stats'][stat_key[mode]]} 条/帧）  OK")

    # 一路都不选时必须拒绝启动，避免生成空文件
    cfg = acq.load_cfg("")
    cfg.update(raw_root=os.path.join(TMP_STREAMS, "_none"), session="_none",
               simulate=True)
    cfg["streams"] = {key: False for key in streams.STREAM_KEYS}
    try:
        acq.Acq(cfg).start()
    except RuntimeError:
        pass
    else:
        raise AssertionError("一路都不选时必须拒绝启动")
    print("  一路都不选时拒绝启动  OK")

    shutil.rmtree(TMP_STREAMS, ignore_errors=True)


def main():
    t0 = time.time()
    test_protocol()
    test_nmea()
    test_camera_open_failure_retries()
    test_sim_capture()
    test_stream_selection()
    print(f"\n=== PASS ===（耗时 {time.time()-t0:.1f}s）")
    return 0


if __name__ == "__main__":
    sys.exit(main())