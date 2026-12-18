"""采集源：Livox UDP、海康 RTSP、GNSS 串口/TCP，以及无硬件时的模拟源。

输入：
  - 网络/串口：Livox 数据端口（默认 57000）、相机 RTSP URL、GNSS 串口（COMx, 115200）
输出：
  - 通过回调把数据交给 `acq.py` 的写入器（本模块不落盘）
可调参数：
  - `LidarUdp(frame_dt=0.1, rcvbuf_mb=16, dump_n=0)`
  - `CameraRtsp(fps=25, size=None, reconnect_s=2.0)`
  - `GnssSerial(port, baud=115200, timeout=0.2)` / `GnssTcp(host, port)`
  - `Simulator(fps=10, points_per_frame=20000, video_fps=15)`

所有源都是线程，统一用 `stop_event` 退出；`stats` 字典由主程序读取展示。
"""

from __future__ import annotations

import os
import socket
import struct
import threading
import time

import numpy as np

from . import protocol

# RTSP 走 TCP + 5 s 超时：默认 UDP 在内网丢包时 OpenCV 会卡 30 s 才报错
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")


def _safe_url(url: str) -> str:
    """日志里不打印 RTSP 密码，只留主机和路径。"""
    return url.rsplit("@", 1)[-1] if "@" in url else url


def open_rtsp(cv2, url: str, timeout_ms: int = 5000):
    """带超时的 RTSP 打开。

    OpenCV 的 FFmpeg 后端在连不上时会阻塞 30 s 左右，且 params 重载在不同版本行为不一致，
    这里用守护线程兜底：超时返回 None。等待期间线程若又打开了连接，会被取消并释放，
    避免断网时每次重试都在后台泄漏一个 VideoCapture。
    """
    box: dict = {}
    cancelled = threading.Event()

    def _open():
        cap = None
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap is not None and not cap.isOpened():
                cap.release()
                cap = None
            if cancelled.is_set() and cap is not None:
                cap.release()
                cap = None
            box["cap"] = cap
        except Exception as e:                     # noqa: BLE001
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            box["err"] = e
            box["cap"] = None

    th = threading.Thread(target=_open, daemon=True)
    th.start()
    th.join(timeout_ms / 1000.0)
    if th.is_alive():
        cancelled.set()
        th.join(0.2)                               # 给刚拿到连接的后台线程收尾时间
        cap = box.get("cap")
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        return None
    return box.get("cap")


class Source(threading.Thread):
    """所有采集源的公共骨架。"""

    name = "source"

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_event = threading.Event()
        self.stats: dict = {"n": 0, "errors": 0}
        self.last_error = ""

    def stop(self):
        self.stop_event.set()

    def _err(self, msg: str):
        self.stats["errors"] += 1
        self.last_error = msg
        print(f"[{self.name}] {msg}")


# ---------------------------------------------------------------- LiDAR
class LidarUdp(Source):
    """接收 Livox Mid-360 的 UDP 点云/IMU 包，按 100 ms 组帧后回调。

    Mid-360 出厂默认把点云发到主机 UDP 57000；若改了目的地址，在 Livox 上位机里改回来。
    """

    name = "lidar"

    def __init__(self, port: int = 57000, host: str = "", frame_dt: float = 0.1,
                 on_frame=None, on_imu=None, dump_n: int = 0, dump_path: str = "",
                 rcvbuf_mb: int = 16):
        super().__init__()
        self.port = port
        self.host = host
        self.frame_dt = frame_dt
        self.on_frame = on_frame
        self.on_imu = on_imu
        self.dump_n = dump_n
        self.dump_path = dump_path
        self.rcvbuf_mb = rcvbuf_mb
        self._dump_fp = None

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf_mb * 1024 * 1024)
        except OSError:
            pass
        sock.settimeout(0.5)
        try:
            sock.bind((self.host, self.port))
        except OSError as e:
            self._err(f"绑定 UDP {self.port} 失败：{e}（端口被占用或权限不足）")
            return
        print(f"[lidar] 监听 UDP 0.0.0.0:{self.port}，等待 Mid-360 数据…")

        if self.dump_n and self.dump_path:
            self._dump_fp = open(self.dump_path, "wb")
            print(f"[lidar] 原始包落盘 → {self.dump_path}（前 {self.dump_n} 个）")

        buf_xyz, buf_refl, buf_ts = [], [], []
        cur_frame = None
        t_first = None
        n_dump = 0

        while not self.stop_event.is_set():
            try:
                data, _addr = sock.recvfrom(65535)
            except socket.timeout:
                self.stats["idle_s"] = self.stats.get("idle_s", 0) + 0.5
                if self.stats["n"] == 0 and self.stats.get("idle_s", 0) in (5.0, 15.0):
                    print("[lidar] 5 s 内没收到包：检查网线/网卡 IP（应为 192.168.1.x）、"
                          "防火墙入站规则、Livox 上位机的目的 IP/端口。")
                continue
            except OSError:
                break

            if self._dump_fp and n_dump < self.dump_n:
                self._dump_fp.write(struct.pack("<I", len(data)) + data)
                n_dump += 1
                if n_dump >= self.dump_n:
                    self._dump_fp.close()
                    self._dump_fp = None

            kind, pl = protocol.decode_livox(data)
            if kind == "imu":
                if self.on_imu:
                    self.on_imu(pl["t_ns"] * 1e-9, pl["gyro"], pl["acc"])
                continue
            if kind != "points" or pl["n_ok"] == 0:
                continue
            if self.on_frame is None:              # 只采 IMU 时不拼点云帧
                continue

            t = pl["t_ns"] * 1e-9
            if t <= 0 or t_first is None:
                t = time.time() if t <= 0 else t
            t_first = t if t_first is None else t_first
            fid = int(t / self.frame_dt)

            if cur_frame is None:
                cur_frame = fid
            if fid != cur_frame:
                if buf_xyz:
                    xyz = np.vstack(buf_xyz)
                    refl = np.concatenate(buf_refl)
                    if self.on_frame:
                        self.on_frame(cur_frame * self.frame_dt, xyz, refl)
                    self.stats["n"] += 1
                    self.stats["points"] = self.stats.get("points", 0) + len(xyz)
                buf_xyz, buf_refl = [], []
                cur_frame = fid
            buf_xyz.append(pl["xyz"])
            buf_refl.append(pl["refl"])

        # 收尾：把最后一帧发出去
        if buf_xyz:
            xyz = np.vstack(buf_xyz)
            refl = np.concatenate(buf_refl)
            if self.on_frame and cur_frame is not None:
                self.on_frame(cur_frame * self.frame_dt, xyz, refl)
        if self._dump_fp:
            self._dump_fp.close()
        sock.close()
        print(f"[lidar] 结束：{self.stats['n']} 帧，{self.stats.get('points', 0)/1e6:.2f} M 点")


# ---------------------------------------------------------------- Camera
class CameraRtsp(Source):
    """海康 RTSP 取流 → 逐帧写 mp4 + 时间戳。支持断流重连与限帧率。"""

    name = "camera"

    def __init__(self, url: str, fps: float = 25.0, size: tuple[int, int] | None = None,
                 on_frame=None, reconnect_s: float = 2.0):
        super().__init__()
        self.url = url
        self.fps = fps
        self.size = size
        self.on_frame = on_frame
        self.reconnect_s = reconnect_s

    def run(self):
        try:
            import cv2
        except ImportError:
            self._err("缺 opencv-python：pip install opencv-python")
            return
        cap = None
        period = 1.0 / max(self.fps, 1e-6)
        while not self.stop_event.is_set():
            if cap is None:
                cap = open_rtsp(cv2, self.url, timeout_ms=5000)
                if cap is None:
                    self._err(f"打开 RTSP 超时/失败，{self.reconnect_s:.0f}s 后重试："
                              f"{_safe_url(self.url)}")
                    if self.stop_event.wait(self.reconnect_s):
                        break
                    continue
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    self._err(f"打开 RTSP 失败，{self.reconnect_s:.0f}s 后重试："
                              f"{_safe_url(self.url)}")
                    if self.stop_event.wait(self.reconnect_s):
                        break
                    continue
                print(f"[camera] 已连接 {_safe_url(self.url)}")

            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                self._err("取帧失败（断流），重连中…")
                cap.release()
                cap = None
                if self.stop_event.wait(self.reconnect_s):
                    break
                continue

            if self.size:
                frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
            if self.on_frame:
                self.on_frame(time.time(), frame)
            self.stats["n"] += 1
            dt = time.time() - t0
            if dt < period:
                time.sleep(period - dt)

        if cap is not None:
            cap.release()
        print(f"[camera] 结束：{self.stats['n']} 帧")


# ---------------------------------------------------------------- GNSS
class _LineFramer:
    """把串口/TCP 的字节流切成句子。

    现场 GPS 是组合导航：`$GPCHC`、`#INSPVAX`、`#HEADINGA` 混发（CRLF 结尾），
    有些实现还会夹 `GPS;lat;N;lng;E;heading;pitch;speed`（可能不带换行）。
    所以既按换行切，也在缓冲里按 `GPS;` 再切一刀，防止长流黏成一句。
    """

    def __init__(self, max_buf: int = 8192):
        self.buf = ""
        self.max_buf = max_buf

    def feed(self, chunk: bytes) -> list[str]:
        self.buf += chunk.decode("ascii", errors="ignore")
        out = []
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.strip("\r\x00 ")
            if line:
                out.append(line)
        # 没有换行的 `GPS;...` 粘连：留最后一段，前面按 "GPS;" 切开
        if len(self.buf) > self.max_buf:
            parts = self.buf.split("GPS;")
            keep = parts[-1]
            for p in parts[1:-1]:
                out.append("GPS;" + p.strip("\r\x00 "))
            self.buf = ("GPS;" + keep) if len(parts) > 1 else parts[-1][-2048:]
        return out


class GnssSerial(Source):
    """读串口组合导航/接收机：115200 8N1，NMEA 与 # 语句混发。需要 pyserial。"""

    name = "gnss"

    def __init__(self, port: str, baud: int = 115200, on_line=None, timeout: float = 0.2):
        super().__init__()
        self.port = port
        self.baud = baud
        self.on_line = on_line
        self.timeout = timeout
        self.kinds: dict[str, int] = {}

    def run(self):
        try:
            import serial
        except ImportError:
            self._err("缺 pyserial：pip install pyserial（或改用 --gnss-tcp）")
            return
        framer = _LineFramer()
        fails = 0
        while not self.stop_event.is_set():
            try:
                ser = serial.Serial(self.port, self.baud, timeout=self.timeout,
                                    bytesize=8, parity="N", stopbits=1)
                try:
                    ser.set_buffer_size(rx_size=16384)      # Windows 有效
                except Exception:
                    pass
            except Exception as e:
                fails += 1
                # 线没插/口被占用时不要每 2 s 刷一行：前两次提示，之后每 30 s 提一次
                if fails <= 2 or fails % 15 == 0:
                    self._err(f"打开 {self.port} 失败：{e}（第 {fails} 次；不接 GPS 可把 "
                              f"gnss_port 留空，其余三路照常录）")
                time.sleep(min(2.0 * fails, 30.0))
                continue
            fails = 0
            print(f"[gnss] 已打开 {self.port} @ {self.baud} 8N1")
            try:
                while not self.stop_event.is_set():
                    chunk = ser.read(max(1, ser.in_waiting or 1))
                    if not chunk:
                        continue
                    for txt in framer.feed(chunk):
                        self.stats["n"] += 1
                        if self.on_line:
                            self.on_line(txt)
            finally:
                ser.close()
                print("[gnss] 串口关闭")


class GnssTcp(Source):
    """从 TCP 读（串口服务器 / 船控转发的 GPS 行）。"""

    name = "gnss"

    def __init__(self, host: str, port: int, on_line=None):
        super().__init__()
        self.host = host
        self.port = port
        self.on_line = on_line
        self.kinds: dict[str, int] = {}

    def run(self):
        while not self.stop_event.is_set():
            try:
                s = socket.create_connection((self.host, self.port), timeout=3.0)
                s.settimeout(1.0)
                print(f"[gnss] TCP 已连接 {self.host}:{self.port}")
                framer = _LineFramer()
                while not self.stop_event.is_set():
                    try:
                        chunk = s.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    for txt in framer.feed(chunk):
                        self.stats["n"] += 1
                        if self.on_line:
                            self.on_line(txt)
                s.close()
            except Exception as e:
                self._err(f"GNSS TCP 失败：{e}")
            time.sleep(2.0)


# ---------------------------------------------------------------- 模拟源
class Simulator:
    """无硬件自测：生成与真机同口径的点云/IMU/图像/NMEA，验证全链路与落盘格式。"""

    def __init__(self, fps: float = 10.0, points_per_frame: int = 20000,
                 video_fps: float = 15.0, video_size=(1280, 720), seed: int = 0,
                 gps_style: str = "nmea"):
        self.dt = 1.0 / fps
        self.n_pts = points_per_frame
        self.video_fps = video_fps
        self.video_size = video_size
        self.gps_style = (gps_style or "nmea").lower()
        self.rng = np.random.default_rng(seed)
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    # ---- 场景：水面 + 右岸壁 + 左桥墩 + 前方泊位，随"船"缓慢前进
    def _frame(self, s: float):
        n = self.n_pts
        rng = self.rng
        x = rng.uniform(-15, 15, n)
        y = rng.uniform(-15, 15, n)
        water = np.column_stack([x, y, np.full(n, -0.35) + rng.normal(0, 0.03, n)])

        y_wall = 9.0
        wall = np.column_stack([rng.uniform(-40, 40, n // 3), y_wall + rng.normal(0, 0.05, n // 3),
                                rng.uniform(-0.3, 4.0, n // 3)])
        pillar = np.column_stack([rng.normal(0, 0.35, n // 6) + 2.0,
                                  rng.normal(0, 0.35, n // 6) - 6.0,
                                  rng.uniform(-0.3, 6.0, n // 6)])
        berth = np.column_stack([rng.uniform(20, 30, n // 8) - s * 0.6,
                                 rng.uniform(2, 8, n // 8), rng.uniform(-0.3, 1.2, n // 8)])
        xyz = np.vstack([water, wall, pillar, berth])
        refl = rng.integers(0, 255, len(xyz)).astype(np.uint8)
        return xyz, refl

    def run(self, on_frame=None, on_imu=None, on_line=None, on_video=None):
        t0 = time.time()
        s = 0.0
        next_video = t0
        imu_next = t0
        gnss_next = t0
        while not self.stop_event.is_set():
            now = time.time()
            s += self.dt * 1.2                     # 1.2 m/s 前进
            if on_frame:
                xyz, refl = self._frame(s)
                on_frame(now, xyz, refl)
            if on_imu:
                for k in range(int(200 * self.dt)):
                    yaw = np.radians(1.5)
                    on_imu(now + k / 200.0,
                           (0.01 * np.sin(s), 0.01 * np.cos(s), yaw),
                           (0.02, 0.0, 9.81))
            if on_video and now >= next_video:
                on_video(now, self._image(now - t0))
                next_video += 1.0 / self.video_fps
            if on_line and now >= gnss_next:
                for sentence in self._nmea(now, s).splitlines():
                    if sentence.strip():
                        on_line(sentence)
                gnss_next += 0.2
            time.sleep(max(0.0, self.dt - (time.time() - now)))

    def _image(self, k: float):
        import cv2
        w, h = self.video_size
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.rectangle(img, (0, int(h * 0.45)), (w, h), (90, 70, 60), -1)
        cv2.rectangle(img, (int(w * 0.1), int(h * 0.15)), (int(w * 0.9), int(h * 0.5)),
                      (150, 160, 170), -1)
        x = int(w * ((k * 0.05) % 1.0))
        cv2.rectangle(img, (x, int(h * 0.55)), (x + 60, int(h * 0.75)), (30, 200, 255), -1)
        cv2.putText(img, f"SIM t={k:7.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2)
        return img

    def _nmea(self, now: float, s: float) -> str:
        lat = 30.5 + s * 1e-5
        lon = 114.3 + s * 1.2e-5
        n_sat = 18 if (int(now) % 60) < 45 else 6
        quality = 4 if n_sat > 12 else 1
        hdop = 0.7 if n_sat > 12 else 4.2

        def dm(v, deg_width=2):
            d = int(v)
            return f"{d:0{deg_width}d}{(v - d) * 60:09.7f}"

        t = time.strftime("%H%M%S", time.gmtime(now)) + ".00"
        d = time.strftime("%d%m%y", time.gmtime(now))
        gga = (f"$GNGGA,{t},{dm(lat)},N,{dm(lon,3)},E,{quality},{n_sat:02d},{hdop:.1f},5.0,M,0,M,,")
        rmc = (f"$GNRMC,{t},A,{dm(lat)},N,{dm(lon,3)},E,{1.2*1.94384:.2f},45.0,{d},,A")
        pdop = "0.9" if n_sat > 12 else "6.5"
        gsa = (f"$GNGSA,A,3,01,02,03,04,05,06,07,08,,,,,{pdop},{hdop:.1f},0.9")

        def cs(sentence):
            c = 0
            for ch in sentence[1:]:
                c ^= ord(ch)
            return f"{sentence}*{c:02X}"

        style = self.gps_style
        if style in ("gpchc", "mixed"):
            # 组合导航主语句：21 段，航向/俯仰/横滚/经纬/ENU 速度/卫星数
            week = int(now / 604800) % 1024 + 2200
            ve, vn, vu = 1.2, 0.0, 0.0
            gpchc = (f"$GPCHC,{week},{now % 604800:011.4f},45.0,-1.2,0.8,"
                     f"0.010,0.012,0.011,0.02,0.01,9.81,"
                     f"{lat:.8f},{lon:.8f},5.32,{ve:.3f},{vn:.3f},{vu:.3f},"
                     f"0,0,{n_sat}")
            out = [cs(gpchc)]
            if style == "mixed":
                out += [cs(gga), cs(rmc), cs(gsa)]
            return "\n".join(out)
        if style == "boat":
            # 船控外发：GPS;lat;N;lng;E;heading;pitch;speed(m/s，GPCHC 分支)
            return f"GPS;{lat:.8f};N;{lon:.8f};E;45.0;-1.2;{1.2:.2f}"
        return cs(gga) + "\n" + cs(rmc) + "\n" + cs(gsa)