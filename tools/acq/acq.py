"""船载数据采集主程序：点云 + 视频 + GNSS + IMU 四路同步落盘（Win10 工控机可跑）。

输入：
  - 配置文件 `tools/acq/config.json`（或用命令行参数覆盖）
  - 硬件：Livox Mid-360L（UDP 57000）、海康 DS-2DF7C440MXR-D/EPC（RTSP 554）、GNSS（串口）
输出：写到 `--raw-root`，默认 `E:/pycharm project/pacp——csv/数据处理/raw_data`）：
  - `LIDAR/<session>_radar.csv`、`IMU/<session>_imu.csv`、`videoi/<session>.mp4`、
    `camera/<session>_frames.csv`、`GNSS/<session>_gnss.nmea|csv`、`acq_logs/<session>_session.json`
可调参数：
  - `--session` 本次架次名（默认时间戳）；`--duration` 采集时长秒（0=手动停）
  - `--lidar-port 57000` `--camera-url` `--camera-fps 15` `--video-size 1280x720`
  - `--gnss-port COM3` `--gnss-baud 115200` `--gnss-tcp 192.168.1.64:9000`
  - `--simulate` 无硬件自测；`--gui` 图形界面；`--no-imu` 不存 IMU

用法：
    python -m tools.acq.acq --config tools/acq/config.json
    python -m tools.acq.acq --simulate --duration 20 --raw-root D:\\acq_test
    python -m tools.acq.acq --gui
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback

if __package__ in (None, ""):                       # 允许 python tools\acq\acq.py 直接跑
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from tools.acq import protocol, sources, writers      # noqa: E402
else:
    from . import protocol, sources, writers              # noqa: E402

DEFAULT_RAW_ROOT = r"E:/pycharm project/pacp——csv/数据处理/raw_data"
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")


def load_cfg(path: str) -> dict:
    cfg = dict(raw_root=DEFAULT_RAW_ROOT, session="", duration=0.0,
               lidar_port=57000, lidar_host="", frame_dt=0.1, dump_packets=0,
               camera_url="", camera_fps=15.0, video_size=None, video_fourcc="mp4v",
               gnss_port="", gnss_baud=115200, gnss_tcp="", imu=True, simulate=False,
               gui=False, status_period=2.0, split_minutes=5.0,
               preview_fps=5.0, show_video=True, show_cloud=True)
    if path and os.path.exists(path):
        # utf-8-sig：记事本另存会带 BOM，带上就直接崩了
        with open(path, encoding="utf-8-sig") as f:
            cfg.update(json.load(f))
    return cfg


def parse_size(s) -> tuple[int, int] | None:
    if not s:
        return None
    if isinstance(s, (list, tuple)):
        return int(s[0]), int(s[1])
    a, _, b = str(s).lower().partition("x")
    return int(a), int(b)


def disk_free_gb(path: str) -> float:
    root = os.path.splitdrive(os.path.abspath(path))[0] + os.sep
    try:
        return shutil.disk_usage(root).free / 1e9
    except OSError:
        return float("nan")


class Acq:
    """把四路源、四个写入器、一个会话串起来。"""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.raw_root = cfg["raw_root"]
        self.base_name = cfg["session"] or time.strftime("%Y%m%d_%H%M%S")
        self.part = 1
        self.parts: list[str] = []
        self._wlock = threading.Lock()
        self.seg_t0 = time.time()

        # 供界面显示的"最新一帧"（不排队，覆盖式）
        from . import view
        self._view = view
        self.cloud_latest = view.Latest()
        self.video_latest = view.Latest()

        self._open_writers()

        self.src_lidar = None
        self.src_cam = None
        self.src_gnss = None
        self.sim = None
        self.stop = threading.Event()
        self.started = time.time()
        self.error = ""

        # 分段线程：CLI 与 GUI 共用（GUI 不跑 run() 循环）
        self._split_th = threading.Thread(target=self._split_loop, daemon=True)
        self._split_th.start()

    # -------------------------------------------------- 会话分段
    def _split_loop(self):
        """按 split_minutes 定时切段；GUI 模式下也生效。"""
        while not self.stop.is_set():
            time.sleep(1.0)
            split_s = float(self.cfg.get("split_minutes") or 0) * 60.0
            if split_s > 0 and (time.time() - self.seg_t0) >= split_s:
                try:
                    self.rotate("自动分段")
                except Exception as e:                      # noqa: BLE001
                    print(f"[分段] 失败：{e}")
    def _open_writers(self):
        name = self.base_name if self.part == 1 else f"{self.base_name}_p{self.part}"
        self.part_name = name
        self.parts.append(name)
        d = writers.ensure_dirs(self.raw_root)
        self.session = writers.Session(self.raw_root, name, self.cfg)
        self.lidar_w = writers.LidarWriter(os.path.join(d["LIDAR"], f"{name}_radar.csv"))
        self.imu_w = writers.ImuWriter(os.path.join(d["IMU"], f"{name}_imu.csv"))
        self.gnss_w = writers.GnssWriter(
            os.path.join(d["GNSS"], f"{name}_gnss.nmea"),
            os.path.join(d["GNSS"], f"{name}_gnss.csv"),
            fieldmap=self.cfg.get("gnss_fieldmap"))
        self.cam_w = writers.CameraWriter(
            os.path.join(d["videoi"], f"{name}.mp4"),
            os.path.join(d["camera"], f"{name}_frames.csv"),
            fps=float(self.cfg.get("camera_fps") or 25),
            fourcc=self.cfg.get("video_fourcc") or "mp4v")
        self.seg_t0 = time.time()

    def _close_writers(self) -> dict:
        stats = dict(frames=self.lidar_w.n_frames, points=self.lidar_w.n_points,
                     imu=self.imu_w.n, gnss_lines=self.gnss_w.n_lines,
                     gnss_fixes=self.gnss_w.n, video_frames=self.cam_w.n)
        self.lidar_w.close()
        self.imu_w.close()
        self.gnss_w.close()
        self.cam_w.close()
        return stats

    def rotate(self, reason: str = "分段"):
        """切段：关掉当前段的所有文件，开新段，采集不中断。"""
        with self._wlock:
            old = self.part_name
            stats = self._close_writers()
            self.session.save(stats)
            writers.write_calib_template(self.raw_root, old,
                                         parse_size(self.cfg.get("video_size")))
            self.part += 1
            self._open_writers()
        print(f"\n[{reason}] {old} 已封段（{stats['frames']} 帧），"
              f"新段 {self.part_name} 开始")

    # -------------------------------------------------- 回调
    def on_frame(self, t, xyz, refl):
        self.cloud_latest.set((t, xyz))
        with self._wlock:
            self.session.note_lidar(t)
            self.lidar_w.write(t, xyz, refl)

    def on_imu(self, t, gyro, acc):
        with self._wlock:
            self.imu_w.write(t, gyro, acc)

    def on_video(self, t, frame):
        self.video_latest.set((t, frame))
        with self._wlock:
            self.session.note_camera(t)
            self.cam_w.write(t, frame)

    def on_line(self, line):
        if self.session.gnss_t_first is None:
            self.session.gnss_t_first = time.time()
        with self._wlock:
            for sentence in str(line).splitlines():        # 兼容一次给多句的实现
                if sentence.strip():
                    self.gnss_w.write_line(sentence, time.time())

    # -------------------------------------------------- 启动
    def start(self):
        cfg = self.cfg
        if cfg.get("simulate"):
            self.sim = sources.Simulator(fps=1.0 / float(cfg["frame_dt"]),
                                         video_fps=float(cfg.get("camera_fps") or 15),
                                         video_size=parse_size(cfg.get("video_size")) or (1280, 720),
                                         gps_style=str(cfg.get("gps_style") or "nmea"))
            th = threading.Thread(target=self.sim.run, kwargs=dict(
                on_frame=self.on_frame, on_imu=self.on_imu, on_line=self.on_line,
                on_video=self.on_video), daemon=True)
            th.start()
            print(f"[sim] 模拟源启动：{1.0/float(cfg['frame_dt']):.0f} Hz 点云 / "
                  f"{cfg.get('camera_fps')} fps 视频 / 5 Hz GNSS")
            return

        if cfg.get("dump_packets"):
            p = os.path.join(self.session.dirs["logs"], f"{self.part_name}_udp.bin")
            self.src_lidar = sources.LidarUdp(
                port=int(cfg["lidar_port"]), host=cfg.get("lidar_host", ""),
                frame_dt=float(cfg["frame_dt"]), on_frame=self.on_frame,
                on_imu=self.on_imu if cfg.get("imu", True) else None,
                dump_n=int(cfg["dump_packets"]), dump_path=p)
        else:
            self.src_lidar = sources.LidarUdp(
                port=int(cfg["lidar_port"]), host=cfg.get("lidar_host", ""),
                frame_dt=float(cfg["frame_dt"]), on_frame=self.on_frame,
                on_imu=self.on_imu if cfg.get("imu", True) else None)

        if cfg.get("camera_url"):
            self.src_cam = sources.CameraRtsp(cfg["camera_url"], fps=float(cfg["camera_fps"]),
                                              size=parse_size(cfg.get("video_size")),
                                              on_frame=self.on_video)
        if cfg.get("gnss_tcp"):
            host, _, port = str(cfg["gnss_tcp"]).partition(":")
            self.src_gnss = sources.GnssTcp(host, int(port or 9000), on_line=self.on_line)
        elif cfg.get("gnss_port"):
            self.src_gnss = sources.GnssSerial(cfg["gnss_port"], int(cfg["gnss_baud"]),
                                               on_line=self.on_line)

        for s in (self.src_lidar, self.src_cam, self.src_gnss):
            if s is not None:
                s.start()

    # -------------------------------------------------- 状态
    def status_snapshot(self) -> dict:
        """给界面用的结构化状态（键：cloud/imu/video/gnss/speed/size/disk/gnss_color）。"""
        el = max(time.time() - self.started, 1e-3)
        pts = self.lidar_w.n_points
        rate = pts / el
        out = {
            "cloud": f"{self.lidar_w.n_frames} 帧 / {rate/1000:.1f} k点每秒",
            "imu": f"{self.imu_w.n} 条",
            "video": f"{self.cam_w.n} 帧",
            "gnss": "无数据",
            "gnss_color": "#8b94a3",
            "speed": "—",
            "size": "—",
            "disk": "",
        }
        L = self.gnss_w.last or {}
        kinds = self.gnss_w.kinds or {}
        if L:
            src = max(kinds, key=kinds.get) if kinds else "?"
            q = int(L.get("quality", -1))
            sats = L.get("n_sat")
            pdop = L.get("pdop")
            qtxt = f"Q{q}" if q >= 0 else src          # 组合导航没有 NMEA 质量字段
            out["gnss"] = f"{sats if sats not in (None, -1) else '?'} 卫 · {qtxt}" + \
                          (f" · PDOP {float(pdop):.1f}" if pdop not in (None, "") else "")
            good = (q >= 4) if q >= 0 else (sats or 0) >= 12
            out["gnss_color"] = "#39b06a" if good else ("#d9a13b" if (sats or 0) >= 6
                                                        else "#d9534f")
            sp = L.get("speed_mps")
            co = L.get("heading", L.get("course"))
            if sp not in (None, ""):
                out["speed"] = f"{float(sp):.2f} m/s" + \
                               (f" · {float(co):.0f}°" if co not in (None, "") else "")
        try:
            out["size"] = f"{os.path.getsize(self.lidar_w.path)/1e6:.0f} MB"
        except OSError:
            pass
        free = disk_free_gb(self.raw_root)
        out["disk"] = f"磁盘 {free:.0f} GB 可用" if free == free else ""
        return out

    def status_line(self) -> str:
        el = time.time() - self.started
        parts = [f"{el:6.1f}s"]
        if self.src_lidar is not None:
            st = self.src_lidar.stats
            parts.append(f"点云 {st['n']} 帧/{st.get('points', 0)/1e6:.2f}M 点")
        if self.sim is not None:
            parts.append(f"点云 {self.lidar_w.n_frames} 帧/{self.lidar_w.n_points/1e6:.2f}M 点")
        if self.cfg.get("imu", True):
            parts.append(f"IMU {self.imu_w.n}")
        if self.cam_w.n or self.src_cam:
            parts.append(f"视频 {self.cam_w.n} 帧")
        if self.gnss_w.n_lines:
            L = self.gnss_w.last
            kinds = self.gnss_w.kinds or {}
            src = max(kinds, key=kinds.get) if kinds else "?"
            q = int(L.get("quality", -1))
            sats = L.get("n_sat")
            sats_txt = "?" if sats in (None, -1) else sats
            parts.append(f"GNSS {self.gnss_w.n} 行/{src}/卫 {sats_txt}"
                         + (f"/Q{q}" if q >= 0 else "")
                         + (f"/PDOP {float(L['pdop']):.1f}" if L.get("pdop") else ""))
        else:
            parts.append("GNSS 0 行")
        try:
            mb = os.path.getsize(self.lidar_w.path) / 1e6
            parts.append(f"点云 {mb:.0f} MB/盘余 {disk_free_gb(self.raw_root):.0f} GB")
        except OSError:
            pass
        return " | ".join(parts)

    def run(self, duration: float = 0.0):
        self.start()
        t0 = time.time()
        last = 0.0
        try:
            while not self.stop.is_set():
                time.sleep(0.2)
                el = time.time() - t0
                if cfg_period := float(self.cfg.get("status_period") or 2.0):
                    if el - last >= cfg_period:
                        last = el
                        print("  " + self.status_line())
                if duration and el >= duration:
                    print(f"\n到达设定时长 {duration:.0f}s，自动停止。")
                    break
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，正在收尾…")
        finally:
            self.close()

    def close(self):
        self.stop.set()
        for s in (self.src_lidar, self.src_cam, self.src_gnss, self.sim):
            if s is not None and hasattr(s, "stop"):
                s.stop()
        time.sleep(0.4)
        with self._wlock:
            stats = self._close_writers()
            stats.update(
                dropped=self.lidar_w.dropped,
                lidar_errors=(self.src_lidar.stats.get("errors", 0) if self.src_lidar else 0),
                camera_errors=(self.src_cam.stats.get("errors", 0) if self.src_cam else 0),
                gnss_errors=(self.src_gnss.stats.get("errors", 0) if self.src_gnss else 0))
            meta_path = self.session.save(stats)
            calib = writers.write_calib_template(self.raw_root, self.part_name,
                                                 parse_size(self.cfg.get("video_size")))
        print("\n=== 采集结束 ===")
        for k, v in stats.items():
            print(f"  {k:14s} {v}")
        print(f"  元数据     {meta_path}")
        print(f"  标定模板   {calib}（内参待填）")
        if len(self.parts) > 1:
            print(f"  本次共 {len(self.parts)} 段：{', '.join(self.parts)}")
        print(f"  数据目录   {os.path.abspath(self.raw_root)}")


def check_environment(cfg: dict) -> list[str]:
    warns = []
    free = disk_free_gb(cfg["raw_root"])
    if free == free and free < 5:
        warns.append(f"磁盘剩余仅 {free:.1f} GB，建议清理或换盘（1 分钟点云约 0.25 GB）")
    if not cfg.get("simulate"):
        if not cfg.get("camera_url"):
            warns.append("未配置 camera_url，将不录视频")
        if not cfg.get("gnss_port") and not cfg.get("gnss_tcp"):
            warns.append("未配置 GNSS 串口/TCP，将不录 GNSS")
    return warns


def main(argv=None):
    ap = argparse.ArgumentParser(description="无人船四路数据采集")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--session", default="")
    ap.add_argument("--raw-root", default="")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--lidar-port", type=int, default=0)
    ap.add_argument("--camera-url", default="")
    ap.add_argument("--camera-fps", type=float, default=0.0)
    ap.add_argument("--video-size", default="")
    ap.add_argument("--gnss-port", default="")
    ap.add_argument("--gnss-baud", type=int, default=0)
    ap.add_argument("--gnss-tcp", default="")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--no-imu", action="store_true")
    ap.add_argument("--dump-packets", type=int, default=0)
    ap.add_argument("--gps-style", default="",
                    help="模拟 GPS 风格：nmea/gpchc/boat/mixed（仅 --simulate 有效）")
    ap.add_argument("--split-minutes", type=float, default=0.0,
                    help="自动分段间隔（分钟），0=不分段；默认取配置 5")
    ap.add_argument("--gui-check", default="", help="界面自检：跑几秒后截图到该路径并退出")
    ap.add_argument("--gui-seconds", type=float, default=9.0, help="界面自检运行时长")
    args = ap.parse_args(argv)

    cfg = load_cfg(args.config)
    for k, v in (("session", args.session), ("raw_root", args.raw_root),
                 ("camera_url", args.camera_url), ("gnss_port", args.gnss_port),
                 ("gnss_tcp", args.gnss_tcp), ("video_size", args.video_size)):
        if v:
            cfg[k] = v
    for k, v in (("duration", args.duration), ("lidar_port", args.lidar_port),
                 ("camera_fps", args.camera_fps), ("gnss_baud", args.gnss_baud),
                 ("dump_packets", args.dump_packets)):
        if v:
            cfg[k] = v
    if args.simulate:
        cfg["simulate"] = True
    if args.gui:
        cfg["gui"] = True
    if args.no_imu:
        cfg["imu"] = False
    if args.gps_style:
        cfg["gps_style"] = args.gps_style
    if args.split_minutes:
        cfg["split_minutes"] = args.split_minutes
    if args.gui_check:
        cfg["gui"] = True

    if args.probe:
        from tools.acq import probe
        return probe.main(cfg)

    for w in check_environment(cfg):
        print("[警告]", w)
    print(f"架次：{cfg['session'] or '(自动)'}   数据根：{cfg['raw_root']}")

    app = Acq(cfg)
    if cfg.get("gui"):
        from tools.acq import gui
        if args.gui_check:
            return gui.run(app, autoclose_s=args.gui_seconds, shot=args.gui_check)
        return gui.run(app)
    app.run(float(cfg.get("duration") or 0))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)