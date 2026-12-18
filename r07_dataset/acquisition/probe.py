"""采集前自检：按本次选择的数据，检查磁盘、Livox UDP、相机 RTSP、GNSS 串口/TCP。

输入：
  - 与 `acq.py` 相同的配置字典（端口/URL/串口）；只检查 streams 里选中的路
输出：
  - 控制台清单（[OK]/[WARN]/[FAIL] + 建议），返回码 0=所选数据可采，1=有 FAIL
可调参数：
  - `LIDAR_WAIT_S = 6`（等包时间）、`CAMERA_FRAMES = 5`、`GNSS_WAIT_S = 3`

用法：
    python -m r07_dataset.acquisition.acq --probe
    python -m r07_dataset.acquisition.acq --probe --streams camera,gnss
    python -m r07_dataset.acquisition.acq --probe --streams imu
"""

from __future__ import annotations

import os
import socket
import time

from . import protocol, sources, streams

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

LIDAR_WAIT_S = 6.0
CAMERA_FRAMES = 5
GNSS_WAIT_S = 3.0

FAILS = []


def _p(level: str, item: str, note: str):
    print(f"  {'[OK]  ' if level == 'OK' else '[WARN]' if level == 'WARN' else '[FAIL]'} "
          f"{item:<14} {note}")
    if level == "FAIL":
        FAILS.append(item)


def probe_disk(cfg: dict):
    import shutil
    root = os.path.splitdrive(os.path.abspath(cfg["raw_root"]))[0] + os.sep
    try:
        free = shutil.disk_usage(root).free / 1e9
        _p("OK" if free > 5 else "WARN", "磁盘", f"{root} 剩余 {free:.0f} GB（1 分钟约 0.25 GB）")
    except OSError as e:
        _p("FAIL", "磁盘", str(e))


def probe_lidar(cfg: dict):
    selected = streams.ensure(cfg)
    port = int(cfg["lidar_port"])
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.settimeout(0.5)
    try:
        sock.bind((cfg.get("lidar_host") or "", port))
    except OSError as e:
        _p("FAIL", "LiDAR 端口", f"UDP {port} 绑定失败：{e}（可能被其他程序占用）")
        return
    print(f"  … 等待 Livox 数据 {LIDAR_WAIT_S:.0f}s（UDP {port}）")
    t0 = time.time()
    n = pts = imu = unknown = 0
    dts = set()
    while time.time() - t0 < LIDAR_WAIT_S:
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        n += 1
        kind, pl = protocol.decode_livox(data)
        if kind == "points":
            pts += pl["n_ok"]
            dts.add(pl["data_type"])
        elif kind == "imu":
            imu += 1
        else:
            unknown += 1
    sock.close()
    if n == 0:
        _p("FAIL", "Livox 数据", f"{LIDAR_WAIT_S:.0f}s 无包。查：网线/网卡 IP 192.168.1.x、"
                               f"防火墙放行 UDP {port}、Livox 上位机目的 IP=本机")
    else:
        rate = pts / max(time.time() - t0, 1e-6)
        _p("OK", "Livox 数据", f"{n} 包/{rate/1000:.0f}k 点每秒，data_type={sorted(dts)}，"
                              f"IMU 包 {imu}，未识别 {unknown}")
        if selected["lidar"] and pts == 0:
            _p("FAIL", "LiDAR 点云", "收到 Livox 包但没有点云数据")
        if selected["imu"] and imu == 0:
            _p("FAIL", "IMU 数据", "收到 Livox 包但没有 IMU 数据")
        if unknown:
            _p("WARN", "LiDAR 解码", f"{unknown} 个包解不出（可能固件布局不同，用 --dump-packets 落盘）")


def probe_camera(cfg: dict):
    url = cfg.get("camera_url")
    if not url:
        _p("FAIL", "相机", "已选择相机，但未配置 camera_url")
        return
    import cv2
    from .sources import open_rtsp
    t0 = time.time()
    cap = open_rtsp(cv2, url, timeout_ms=6000)
    if cap is None or not cap.isOpened():
        _p("FAIL", "相机 RTSP", "打开失败（6 s 超时）。查：IP/账号密码、通道号 101、防火墙、RTSP 端口 554")
        return
    ok_n = 0
    frame = None
    while ok_n < CAMERA_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        ok_n += 1
    cap.release()
    if ok_n == 0:
        _p("FAIL", "相机 RTSP", "连上但取不到帧（检查编码 H.264/H.265 与带宽）")
    else:
        h, w = frame.shape[:2]
        _p("OK", "相机 RTSP", f"{w}×{h}，取 {ok_n} 帧耗时 {time.time()-t0:.2f}s "
                              f"（≈{ok_n/max(time.time()-t0,1e-6):.1f} fps）")


def probe_gnss(cfg: dict):
    fm = cfg.get("gnss_fieldmap")
    if cfg.get("gnss_tcp"):
        host, _, port = str(cfg["gnss_tcp"]).partition(":")
        try:
            s = socket.create_connection((host, int(port or 9000)), timeout=3)
            s.settimeout(1.0)
            n = 0
            kinds, last = {}, None
            t0 = time.time()
            framer = sources._LineFramer()
            while time.time() - t0 < GNSS_WAIT_S:
                try:
                    chunk = s.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                for txt in framer.feed(chunk):
                    n += 1
                    rec = protocol.parse_any(txt, fm)
                    if rec:
                        kinds[rec["kind"]] = kinds.get(rec["kind"], 0) + 1
                        if rec["role"] == "pos":
                            last = rec
            s.close()
            _gnss_verdict(n, kinds, last, "GNSS TCP")
        except Exception as e:
            _p("FAIL", "GNSS TCP", str(e))
        return
    port = cfg.get("gnss_port")
    if not port:
        _p("FAIL", "GNSS", "已选择 GNSS，但未配置串口/TCP")
        return
    try:
        import serial
    except ImportError:
        _p("FAIL", "GNSS 串口", "缺 pyserial：pip install pyserial")
        return
    try:
        ser = serial.Serial(port, int(cfg.get("gnss_baud") or 115200),
                            timeout=0.4, bytesize=8, parity="N", stopbits=1)
    except Exception as e:
        _p("FAIL", "GNSS 串口", f"打不开 {port}：{e}（设备管理器看 COM 号；"
                                f"若船控程序正开着同一 COM 口，会一直占用）")
        return
    n = 0
    kinds, last = {}, None
    framer = sources._LineFramer()
    t0 = time.time()
    while time.time() - t0 < GNSS_WAIT_S:
        chunk = ser.read(max(1, ser.in_waiting or 1))
        if not chunk:
            continue
        for txt in framer.feed(chunk):
            n += 1
            rec = protocol.parse_any(txt, fm)
            if rec:
                kinds[rec["kind"]] = kinds.get(rec["kind"], 0) + 1
                if rec["role"] == "pos":
                    last = rec
    ser.close()
    _gnss_verdict(n, kinds, last, "GNSS 串口")


def _gnss_verdict(n: int, kinds: dict, last: dict | None, label: str):
    if n == 0:
        _p("FAIL", label, f"{GNSS_WAIT_S:.0f}s 无数据（波特率不对？试 115200/9600/38400；"
                          f"或 COM 口被别的程序占用）")
        return
    if not kinds:
        sample = "、".join(list(kinds)[:6])
        _p("WARN", label, f"收到 {n} 行但没有可识别的定位句（{sample or '全是未知语句'}）；"
                          f"用 --dump-gps 存一段原始数据发我")
        return
    src = "、".join(f"{k}×{v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1]))
    if last is None:
        _p("WARN", label, f"{n} 行，只有辅助语句（{src}），没有位置")
        return
    sp = last.get("speed_mps", float("nan"))
    sp_txt = f"{sp:.2f} m/s" if sp == sp else "速度无"
    _p("OK", label, f"{n} 行；{src}；卫 {last.get('n_sat', '?')}；"
                    f"{sp_txt}；纬度 {last.get('lat', float('nan')):.6f} "
                    f"经度 {last.get('lon', float('nan')):.6f}")


def main(cfg: dict) -> int:
    selected = streams.ensure(cfg)
    FAILS.clear()
    print(f"=== 采集前自检（{streams.describe(selected)}）===")
    probe_disk(cfg)
    if not any(selected.values()):
        _p("FAIL", "数据选择", "没有选择任何数据")
    else:
        if selected["lidar"] or selected["imu"]:
            probe_lidar(cfg)
        if selected["camera"]:
            probe_camera(cfg)
        if selected["gnss"]:
            probe_gnss(cfg)
    print()
    if FAILS:
        print(f"结论：{len(FAILS)} 项必须修复后才能采集：{', '.join(FAILS)}")
        return 1
    print(f"结论：所选数据（{streams.describe(selected)}）都通，可以开始采集。")
    return 0