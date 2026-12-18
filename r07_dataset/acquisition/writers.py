"""采集落盘：与现有管线完全兼容的文件布局（raw_data/LIDAR、IMU、videoi、camera、GNSS）。

输入：
  - 点云帧 (t, xyz, refl)、IMU 采样、视频帧、NMEA 行
输出：默认写到 `<raw_root>`，与 `common.io` 读取器一致）：
  - `LIDAR/<session>_radar.csv`        x,y,z,power,timestamp
  - `IMU/<session>_imu.csv`            t,angular_velocity_*,linear_acceleration_*
  - `videoi/<session>.mp4`
  - `camera/<session>_frames.csv`      frame,timestamp
  - `GNSS/<session>_gnss.nmea` 原始行
  - `GNSS/<session>_gnss.csv`          utc,lat,lon,alt,quality,n_sat,hdop,pdop,speed_mps,course_deg,pc_time
  - `acq_logs/<session>_session.json`  本次采集元数据（含各路时钟偏移与本次选择的 streams）
  说明：只选了一部分数据时，未选的数据不生成文件，session.json 的 files 也只列出已选路。
可调参数：
  - `LidarWriter(queue_max=200, flush_every=10)`
  - `CameraWriter(fourcc="mp4v", fps=25)`
  - `GnssWriter(min_interval=0.0)`（限制 CSV 行频，原始 nmea 不受限）
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time

import numpy as np

from . import protocol, streams


def ensure_dirs(raw_root: str) -> dict:
    dirs = {k: os.path.join(raw_root, k)
            for k in ("LIDAR", "IMU", "videoi", "camera", "GNSS")}
    logs = os.path.join(raw_root, "acq_logs")
    for d in list(dirs.values()) + [logs]:
        os.makedirs(d, exist_ok=True)
    dirs["logs"] = logs
    return dirs


class LidarWriter:
    """点云写 CSV：后台线程 + 批量化，避免阻塞接收。"""

    HEADER = "x,y,z,power,timestamp\n"

    def __init__(self, path: str, flush_every: int = 10, queue_max: int = 400):
        self.path = path
        self.flush_every = flush_every
        self.q: queue.Queue = queue.Queue(maxsize=queue_max)
        self.n_frames = 0
        self.n_points = 0
        self.dropped = 0
        self._stop = threading.Event()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fp = open(path, "w", encoding="utf-8", newline="")
        self._fp.write(self.HEADER)
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def write(self, t: float, xyz: np.ndarray, refl: np.ndarray):
        try:
            self.q.put_nowait((t, xyz, refl))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        batch = []
        while not self._stop.is_set() or not self.q.empty():
            try:
                item = self.q.get(timeout=0.2)
                batch.append(item)
            except queue.Empty:
                pass
            if len(batch) >= self.flush_every or (self.q.empty() and batch):
                for t, xyz, refl in batch:
                    arr = np.empty((len(xyz), 5), dtype=np.float64)
                    arr[:, :3] = xyz
                    arr[:, 3] = refl
                    arr[:, 4] = t
                    np.savetxt(self._fp, arr, fmt="%.3f,%.3f,%.3f,%d,%.4f")
                    self.n_frames += 1
                    self.n_points += len(xyz)
                batch.clear()
                self._fp.flush()

    def close(self):
        self._stop.set()
        self._th.join(timeout=10)
        self._fp.flush()
        self._fp.close()


class ImuWriter:
    # 列名与 `common/io/dataset.py:ImuSeries` 及现有架次 CSV 保持一致
    HEADER = ("timestamp,pitch,roll,yaw,angular_velocity_x,angular_velocity_y,"
              "angular_velocity_z,linear_acceleration_x,linear_acceleration_y,"
              "linear_acceleration_z,magnetic_field_x,magnetic_field_y,magnetic_field_z\n")

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fp = open(path, "w", encoding="utf-8", newline="")
        self._fp.write(self.HEADER)
        self.n = 0

    def write(self, t: float, gyro, acc):
        # pitch/roll/yaw 与磁力计本机不提供，留空列占位（读取器按列名取，不受影响）
        self._fp.write("%.6f,,,,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,,,\n" %
                       (t, gyro[0], gyro[1], gyro[2], acc[0], acc[1], acc[2]))
        self.n += 1

    def flush(self):
        self._fp.flush()

    def close(self):
        self._fp.flush()
        self._fp.close()


class GnssWriter:
    """GNSS 落盘：原始行全留 + 归一后的 CSV。

    兼容四种来源（见 `protocol.parse_any`）：NMEA(GGA/RMC/GSA/GSV)、`$GPCHC`、
    `#INSPVAX`/`#HEADINGA`、船控 ASCII 行 `GPS;lat;N;lng;E;heading;pitch;speed`。
    CSV 前 11 列与旧版完全一致（下游脚本不用改），后面追加 src/heading/pitch/speed_kmh。
    """

    HEADER = ("utc,lat,lon,alt,quality,n_sat,hdop,pdop,speed_mps,course_deg,pc_time,"
              "src,heading_deg,pitch_deg,speed_kmh")

    def __init__(self, nmea_path: str, csv_path: str, fieldmap: dict | None = None):
        os.makedirs(os.path.dirname(nmea_path) or ".", exist_ok=True)
        self._raw = open(nmea_path, "w", encoding="utf-8", newline="")
        self._csv = open(csv_path, "w", encoding="utf-8", newline="")
        self._csv.write(self.HEADER + "\n")
        self.fieldmap = fieldmap or {}
        self.n = 0
        self.n_lines = 0
        self.kinds: dict[str, int] = {}
        self.last = {}
        self._last_rmc_t = 0.0

    def write_line(self, line: str, pc_time: float):
        self._raw.write(line.rstrip() + "\n")
        self.n_lines += 1
        rec = protocol.parse_any(line, self.fieldmap)
        if not rec:
            return
        kind = rec["kind"]
        self.kinds[kind] = self.kinds.get(kind, 0) + 1

        L = self.last
        for k, v in rec.items():
            if k in ("kind", "role") or v is None or v == "":
                continue
            if isinstance(v, float) and v != v:
                continue
            if k == "n_sat" and int(v) < 0 and int(L.get("n_sat", -1) or -1) >= 0:
                continue                    # RMC/BOAT 没有卫星数，别把已知值冲掉
            if k == "quality" and int(v) < 0 and int(L.get("quality", -1) or -1) >= 0:
                continue
            L[k] = v
        L["pc_time"] = pc_time
        L["src"] = kind
        if rec["role"] != "pos":
            return

        # GGA 与 RMC 属于同一历元，优先用 RMC（带速度航向），避免重复行
        if kind == "RMC":
            self._last_rmc_t = pc_time
        elif kind == "GGA" and (pc_time - self._last_rmc_t) < 0.5:
            return
        lat = L.get("lat")
        if lat is None or lat != lat:
            return

        def fmt(v, spec):
            try:
                return spec % float(v)
            except (TypeError, ValueError):
                return ""

        sp = float(L.get("speed_mps", float("nan")))
        self._csv.write(",".join([
            str(L.get("utc", "")),
            fmt(lat, "%.8f"), fmt(L.get("lon"), "%.8f"),
            fmt(L.get("alt"), "%.2f"),
            str(L.get("quality", "")), str(L.get("n_sat", "")),
            fmt(L.get("hdop"), "%.2f"), fmt(L.get("pdop"), "%.2f"),
            fmt(sp, "%.3f"), fmt(L.get("course", L.get("heading")), "%.2f"),
            "%.3f" % pc_time, kind,
            fmt(L.get("heading"), "%.2f"), fmt(L.get("pitch"), "%.2f"),
            fmt(sp * 3.6, "%.2f"),
        ]) + "\n")
        self.n += 1

    def close(self):
        self._raw.flush()
        self._csv.flush()
        self._raw.close()
        self._csv.close()


class CameraWriter:
    def __init__(self, mp4_path: str, csv_path: str, fps: float = 25.0,
                 size: tuple[int, int] | None = None, fourcc: str = "mp4v"):
        self.mp4_path = mp4_path
        self.size = size
        self.fps = fps
        self._vw = None
        self._fourcc = fourcc
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        self._fp = open(csv_path, "w", encoding="utf-8", newline="")
        self._fp.write("frame,timestamp\n")
        self.n = 0

    def write(self, t: float, frame):
        import cv2
        if self._vw is None:
            h, w = frame.shape[:2]
            w -= w % 2
            h -= h % 2
            self.size = (w, h)
            self._vw = cv2.VideoWriter(self.mp4_path, cv2.VideoWriter_fourcc(*self._fourcc),
                                       self.fps, (w, h))
            if not self._vw.isOpened():
                raise RuntimeError(f"无法创建视频 {self.mp4_path}（换 fourcc 试试，如 avc1/mjpg）")
        fr = frame
        if self.size and (frame.shape[1], frame.shape[0]) != self.size:
            fr = cv2.resize(frame, self.size)
        elif frame.shape[0] % 2 or frame.shape[1] % 2:
            fr = cv2.resize(frame, (frame.shape[1] - frame.shape[1] % 2,
                                    frame.shape[0] - frame.shape[0] % 2))
        self._vw.write(fr)
        self._fp.write("%d,%.6f\n" % (self.n, t))
        self.n += 1

    def close(self):
        if self._vw is not None:
            self._vw.release()
        self._fp.flush()
        self._fp.close()


class Session:
    """会话元数据：把所有路的时钟关系记下来，供后处理对齐。"""

    def __init__(self, raw_root: str, name: str, cfg: dict):
        self.raw_root = raw_root
        self.name = name
        self.cfg = cfg
        self.t_start = time.time()
        self.t_end = None
        self.lidar_ts_first = None
        self.lidar_ts_last = None
        self.camera_t_first = None
        self.gnss_t_first = None
        self.extra: dict = {}
        self.dirs = ensure_dirs(raw_root)

    def note_lidar(self, t: float):
        if self.lidar_ts_first is None:
            self.lidar_ts_first = t
        self.lidar_ts_last = t

    def note_camera(self, t: float):
        if self.camera_t_first is None:
            self.camera_t_first = t

    def save(self, stats: dict) -> str:
        self.t_end = time.time()
        off = None
        if self.lidar_ts_first is not None:
            off = self.t_start - self.lidar_ts_first
        selected = streams.ensure(self.cfg)
        files = {}
        if selected["lidar"]:
            files["lidar"] = os.path.join(self.dirs["LIDAR"], f"{self.name}_radar.csv")
        if selected["imu"]:
            files["imu"] = os.path.join(self.dirs["IMU"], f"{self.name}_imu.csv")
        if selected["camera"]:
            files["video"] = os.path.join(self.dirs["videoi"], f"{self.name}.mp4")
            files["camera_frames"] = os.path.join(
                self.dirs["camera"], f"{self.name}_frames.csv")
        if selected["gnss"]:
            files["gnss_nmea"] = os.path.join(
                self.dirs["GNSS"], f"{self.name}_gnss.nmea")
            files["gnss_csv"] = os.path.join(
                self.dirs["GNSS"], f"{self.name}_gnss.csv")
        meta = dict(
            session=self.name, raw_root=os.path.abspath(self.raw_root),
            t_start=self.t_start, t_end=self.t_end,
            duration_s=round(self.t_end - self.t_start, 3),
            lidar_ts_first=self.lidar_ts_first, lidar_ts_last=self.lidar_ts_last,
            clock_offset_wall_minus_lidar_s=off,
            camera_t_first=self.camera_t_first, gnss_t_first=self.gnss_t_first,
            streams=dict(selected), stats=stats, config=self.cfg, extra=self.extra,
            files=files,
        )
        path = os.path.join(self.dirs["logs"], f"{self.name}_session.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return path


def write_calib_template(raw_root: str, session: str, camera_size=None) -> str:
    """生成 calib/<session>.json 模板（内参待填），供 check_data 与在线标定使用。"""
    path = os.path.join(raw_root, "calib", f"{session}.json")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w, h = camera_size or (1920, 1080)
    tpl = {
        "camera": {"width": w, "height": h, "fx": 0.0, "fy": 0.0,
                   "cx": w / 2.0, "cy": h / 2.0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0},
        "T_bL": {"rpy_deg": [0.0, 0.0, 0.0], "t": [0.0, 0.0, 0.0]},
        "T_cb": {"rpy_deg": [0.0, -90.0, 0.0], "t": [0.15, 0.0, 0.05]},
        "tau": 0.0,
        "notes": "内参需棋盘格标定后填入 fx/fy/k1/k2；T_cb/T_bL 给粗值即可",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tpl, f, ensure_ascii=False, indent=2)
    return path