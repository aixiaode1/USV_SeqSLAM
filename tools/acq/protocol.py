"""Livox Mid-360 数据包解码 + NMEA 解析（纯标准库 + numpy，无厂商 SDK 依赖）。

输入：
  - UDP 数据报（bytes）：Livox SDK2 点云包 / IMU 包
  - NMEA 0183 文本行（GGA/RMC/GSA/GSV）
输出：
  - `decode_livox()` → (kind, dict)；kind ∈ {"points","imu","unknown"}
  - `parse_nmea()` → dict（含 lat/lon/quality/n_sat/hdop/pdop/speed/course/utc）
可调参数：
  - `POINT_BYTES`：点结构长度候选（14 / 8 / 10），自动探测顺序见 `detect_layout()`
  - `valid_point()` 的坐标上限 `MAX_RANGE_M = 200`、反射率上限 `REFL_MAX = 255`

Livox SDK2 包结构（公开协议，18 字节头）：

    offset 0  version(u8) | 1 slot(u8) | 2 lidar_id(u8) | 3 rsvd(u8)
    offset 4  status_code(u32) | 8 data_type(u8) | 9 timestamp_type(u8)
    offset 10 timestamp(u64, ns) | 18 起为 data[]

data_type：0x00=IMU(6×float32)，0x01=笛卡尔高精度(14 B/点)，
0x02=笛卡尔低精度(8 B/点)，0x03=球坐标(10 B/点)。
若实测机型布局不同，用 `--lidar-dump` 落地原始包，再按 `decode_livox(..., force_layout=...)` 调整。
"""

from __future__ import annotations

import struct

import numpy as np

HEADER = 18
MAX_RANGE_M = 200.0
REFL_MAX = 255

DT_IMU, DT_XYZ_HI, DT_XYZ_LO, DT_SPH = 0x00, 0x01, 0x02, 0x03

# 候选布局：名字 → (类型, 每点字节)
LAYOUTS = {
    "xyz_hi": (DT_XYZ_HI, 14),
    "xyz_lo": (DT_XYZ_LO, 8),
    "sph": (DT_SPH, 10),
}


def _header(dgram: bytes) -> dict:
    if len(dgram) < HEADER:
        return {}
    status = struct.unpack_from("<I", dgram, 4)[0]
    ts_type = dgram[9]
    ts = struct.unpack_from("<Q", dgram, 10)[0]
    return dict(version=dgram[0], slot=dgram[1], lidar_id=dgram[2],
                status=status, data_type=dgram[8], ts_type=ts_type, ts_ns=ts,
                body=dgram[HEADER:])


def decode_livox(dgram: bytes, force_layout: str | None = None) -> tuple[str, dict]:
    """解一个 UDP 包。返回 (kind, payload)。"""
    h = _header(dgram)
    if not h:
        return "unknown", {"reason": "short packet", "n": len(dgram)}

    dt = h["data_type"]
    body = h["body"]

    if dt == DT_IMU or (force_layout == "imu"):
        if len(body) < 24:
            return "unknown", {"reason": "imu body too short", "n": len(body)}
        gx, gy, gz, ax, ay, az = struct.unpack_from("<6f", body, 0)
        return "imu", dict(t_ns=h["ts_ns"], gyro=(gx, gy, gz), acc=(ax, ay, az))

    if force_layout in LAYOUTS:
        dt = LAYOUTS[force_layout][0]

    if dt in (DT_XYZ_HI, DT_XYZ_LO):
        nbytes = 14 if dt == DT_XYZ_HI else 8
        n = len(body) // nbytes
        if n <= 0:
            return "unknown", {"reason": "no points", "data_type": dt}
        buf = np.frombuffer(body[: n * nbytes], dtype=np.uint8).reshape(n, nbytes)
        if nbytes == 14:
            xyz = buf[:, 0:12].copy().view(np.int32).reshape(n, 3).astype(np.float64) * 1e-3
        else:
            xyz = buf[:, 0:6].copy().view(np.int16).reshape(n, 3).astype(np.float64) * 1e-3
        refl = buf[:, nbytes - 2]
        tag = buf[:, nbytes - 1]
        ok = (np.abs(xyz).max(axis=1) < MAX_RANGE_M) & (refl <= REFL_MAX)
        return "points", dict(xyz=xyz[ok], refl=refl[ok], tag=tag[ok],
                              t_ns=h["ts_ns"], data_type=dt, n_raw=n, n_ok=int(ok.sum()))

    if dt == DT_SPH:
        nbytes = 10
        n = len(body) // nbytes
        if n <= 0:
            return "unknown", {"reason": "no points", "data_type": dt}
        buf = np.frombuffer(body[: n * nbytes], dtype=np.uint8).reshape(n, nbytes)
        depth = buf[:, 0:4].copy().view(np.uint32).reshape(n).astype(np.float64) * 1e-3
        theta = buf[:, 4:6].copy().view(np.uint16).reshape(n).astype(np.float64) * 0.01
        phi = buf[:, 6:8].copy().view(np.uint16).reshape(n).astype(np.float64) * 0.01
        tr, pr = np.radians(theta), np.radians(phi)
        xyz = np.column_stack([depth * np.cos(tr) * np.cos(pr),
                               depth * np.cos(tr) * np.sin(pr),
                               depth * np.sin(tr)])
        refl = buf[:, 8]
        ok = (np.abs(xyz).max(axis=1) < MAX_RANGE_M) & (refl <= REFL_MAX)
        return "points", dict(xyz=xyz[ok], refl=refl[ok], tag=buf[:, 9][ok],
                              t_ns=h["ts_ns"], data_type=dt, n_raw=n, n_ok=int(ok.sum()))

    return "unknown", {"reason": f"data_type 0x{dt:02x}", "n": len(body), "data_type": dt}


def detect_layout(payloads: list[bytes]) -> str:
    """根据若干包的大小与内容猜布局；猜不出返回 'xyz_hi'（Mid-360 默认）。"""
    scores = {}
    for name, (_dt, nbytes) in LAYOUTS.items():
        good = 0
        for p in payloads[:50]:
            h = _header(p)
            if not h:
                continue
            if len(h["body"]) % nbytes == 0 and h["data_type"] in (DT_XYZ_HI, DT_XYZ_LO, DT_SPH):
                good += 1
        scores[name] = good
    best = max(scores, key=scores.get) if scores else "xyz_hi"
    return best if scores.get(best, 0) > 0 else "xyz_hi"


# ------------------------------------------------------------------ NMEA
def _checksum_ok(line: str) -> bool:
    if "*" not in line:
        return True                     # 有些记录仪不写校验
    body, _, cs = line.partition("*")
    body = body.lstrip("$#")            # NovAtel 用 # 开头，校验同样只算正文
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return int(cs[:2], 16) == calc
    except ValueError:
        return False


def nmea_deg(ddmm: str, hemi: str) -> float:
    """ddmm.mmmm / dddmm.mmmm + 半球 → 十进制度。"""
    if not ddmm:
        return float("nan")
    v = float(ddmm)
    deg = int(v // 100)
    minutes = v - deg * 100
    out = deg + minutes / 60.0
    return -out if hemi in ("S", "W") else out


def parse_nmea(line: str) -> dict | None:
    """解析一行 NMEA。返回字段子集，未知语句返回 None。"""
    line = line.strip()
    if not line.startswith("$") or len(line) < 9:
        return None
    if not _checksum_ok(line):
        return None
    body = line[1:].split("*")[0]
    f = body.split(",")
    typ = f[0][2:]                        # 跳过 talker（GP/GN/BD/GL）

    if typ == "GGA" and len(f) >= 15:
        return dict(kind="GGA", utc=f[1],
                    lat=nmea_deg(f[2], f[3]), lon=nmea_deg(f[4], f[5]),
                    quality=int(f[6] or 0), n_sat=int(f[7] or 0),
                    hdop=float(f[8] or "nan"), alt=float(f[9] or "nan"))
    if typ == "RMC" and len(f) >= 10:
        return dict(kind="RMC", utc=f[1], status=f[2],
                    lat=nmea_deg(f[3], f[4]), lon=nmea_deg(f[5], f[6]),
                    speed_knots=float(f[7] or "nan"),
                    course=float(f[8] or "nan"), date=f[9])
    if typ == "GSA" and len(f) >= 18:
        return dict(kind="GSA", mode=f[1], fix_type=int(f[2] or 0),
                    pdop=float(f[15] or "nan"), hdop=float(f[16] or "nan"),
                    vdop=float(f[17] or "nan"))
    if typ == "GSV" and len(f) >= 4:
        return dict(kind="GSV", n_sat=int(f[3] or 0))
    return None


KNOT = 0.514444

# ---------------------------------------------------------------- 船载组合导航（ASV_pc 同款）
# 现场 GPS 不是纯 NMEA 接收机，而是组合导航（NovAtel/华测一类）：
#   $GPCHC      —— 21 段以上，航向/横滚/俯仰/经纬/ENU 速度/卫星数
#   #INSPVAX    —— 分号前是头、分号后是解算结果
#   #HEADINGA   —— 双天线航向 + 卫星数
# 再加无人船控制程序自己往外发的 ASCII 行：GPS;lat;N;lng;E;heading;pitch;speed
# 字段下标全部可配置（config.json 的 gnss_fieldmap），默认值来自
# 《GPS 配置信息导出（ASV_pc）》对 LowerDevice.cs 的实测索引。
GPCHC_MAP = dict(heading=3, pitch=4, roll=5, lat=12, lon=13, alt=14,
                 ve=15, vn=16, vu=17, speed=18, sats=20)
INSPVAX_MAP = dict(lat=2, lon=3, ve=6, vn=7, vu=8, heading=11)
HEADINGA_MAP = dict(heading=3, sats=12)

SPEED_UNITS = {"m/s": 1.0, "mps": 1.0, "km/h": 1.0 / 3.6, "kmh": 1.0 / 3.6,
               "knot": KNOT, "kn": KNOT}


def _num(fields: list[str], i: int, default: float = float("nan")) -> float:
    try:
        s = fields[i].strip()
        return float(s) if s else default
    except (IndexError, ValueError):
        return default


def deg_maybe_ddmm(v: float, limit: float = 90.0) -> float:
    """经纬度兼容两种口径：已是十进制度则原样，像 ddmm.mmmm 就换算。

    判定：|v| <= limit 认为是十进制度；否则按 ddmm 读，并检查"分"必须 <60，
    不合格返回 NaN（防止把 999 这类垃圾当成 9°99′ 混过去）。
    """
    if v != v:                                     # NaN
        return float("nan")
    if abs(v) <= limit:
        return v
    a = abs(v)
    if a >= 10000.0:                               # ddmm×100 的整数化写法
        a /= 100.0
    d = int(a // 100)
    m = a - d * 100
    if m >= 60.0:
        return float("nan")
    out = d + m / 60.0
    if out > limit:
        return float("nan")
    return -out if v < 0 else out


def _enu_speed(ve: float, vn: float, vu: float) -> float:
    if ve != ve or vn != vn:
        return float("nan")
    return float(np.sqrt(ve * ve + vn * vn + (vu * vu if vu == vu else 0.0)))


def parse_gpchc(line: str, fm: dict | None = None) -> dict | None:
    """$GPCHC：组合导航主语句（航向、姿态、经纬、ENU 速度、卫星数）。"""
    fm = {**GPCHC_MAP, **(fm or {})}
    body = line.lstrip("$").split("*")[0]
    f = body.split(",")
    if len(f) < 21:
        return None
    lat = deg_maybe_ddmm(_num(f, fm["lat"]), 90.0)
    lon = deg_maybe_ddmm(_num(f, fm["lon"]), 180.0)
    if not (1.0 <= abs(lat) <= 90.0 and 1.0 <= abs(lon) <= 180.0):
        return None                                # 索引不对时不写垃圾进去
                                                   # （下限 1° 与船控单帧解析同口径）
    sp = _enu_speed(_num(f, fm["ve"]), _num(f, fm["vn"]), _num(f, fm["vu"]))
    if sp != sp and "speed" in fm:
        sp = _num(f, fm["speed"])
    utm = ""
    gt = _num(f, 2)
    if gt == gt and 0.0 <= gt < 604800.0:          # GPSTime：周内秒 → 时分秒
        sec = gt % 86400.0
        utm = "%02d%02d%06.3f" % (int(sec // 3600), int(sec % 3600 // 60), sec % 60)
    return dict(kind="GPCHC", role="pos", lat=lat, lon=lon,
                alt=_num(f, fm.get("alt", 14)), heading=_num(f, fm.get("heading", 3)),
                pitch=_num(f, fm.get("pitch", 4)), roll=_num(f, fm.get("roll", 5)),
                speed_mps=sp, n_sat=int(_num(f, fm.get("sats", 20), 0.0)),
                quality=-1, hdop=float("nan"), pdop=float("nan"), utc=utm)


def parse_novatel(line: str, fm: dict | None = None) -> dict | None:
    """#INSPVAX / #HEADINGA：# 开头、分号前是头，分号后是结果字段。"""
    fm = fm or {}
    if not line.startswith("#") or not _checksum_ok(line):
        return None
    body = line[1:].split("*")[0]
    if "," not in body:
        return None
    kind = body.split(",")[0].strip().upper()
    tail = body.split(";", 1)[1] if ";" in body else ""
    if not tail:
        return None
    f = tail.split(",")

    if kind == "INSPVAX":
        m = {**INSPVAX_MAP, **fm}
        lat, lon = _num(f, m["lat"]), _num(f, m["lon"])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            # 不同固件的字段数会差一两个：错位一格再试一次
            lat, lon = _num(f, m["lat"] + 1), _num(f, m["lon"] + 1)
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return None
            m = {**m, "lat": m["lat"] + 1, "lon": m["lon"] + 1,
                 "ve": m["ve"] + 1, "vn": m["vn"] + 1, "vu": m["vu"] + 1,
                 "heading": m["heading"] + 1}
        return dict(kind="INSPVAX", role="pos", lat=lat, lon=lon,
                    alt=_num(f, m["lat"] + 2), heading=_num(f, m["heading"]),
                    pitch=float("nan"), roll=float("nan"),
                    speed_mps=_enu_speed(_num(f, m["ve"]), _num(f, m["vn"]), _num(f, m["vu"])),
                    n_sat=-1, quality=-1, hdop=float("nan"), pdop=float("nan"), utc="")

    if kind == "HEADINGA":
        m = {**HEADINGA_MAP, **fm}
        hd = _num(f, m["heading"])
        if hd == 0.0:
            # 部分固件在航向前多插一个字段：0.0 + 正常值时取前一个
            prev = _num(f, m["heading"] - 1)
            if 0.0 < prev < 360.0:
                hd = prev
        if not (0.0 <= hd < 360.0):
            hd = _num(f, m["heading"] + 1)
            if not (0.0 <= hd < 360.0):
                return None
        return dict(kind="HEADINGA", role="aux", lat=float("nan"), lon=float("nan"),
                    heading=hd, n_sat=int(_num(f, m["sats"], -1)), quality=-1,
                    hdop=float("nan"), pdop=float("nan"), speed_mps=float("nan"),
                    utc="")
    return None


def parse_boat(line: str, unit: str = "m/s") -> dict | None:
    """无人船控制程序外发：`GPS;lat;N;lng;E;heading;pitch;speed`（无校验）。

    船控里 `SendGpsToClient` / `SendSocketCmd` 都发 `gps.ilat/ilng`，而这两个字段在
    不同分支口径不同：`$GPCHC`/`#INSPVAX` 直接是十进制度，GGA 分支是 ddmm.mmmm。
    所以这里按数值大小判：|lat|>90 或 |lon|>180 就当 ddmm 换算。
    速度单位也随分支变：GPCHC 分支 m/s（代码里 ×3.6 被注释掉了），INSPVAX 分支 km/h。
    """
    if not line.startswith("GPS;"):
        return None
    p = line.strip().split(";")
    if len(p) < 8:
        return None
    try:
        lat, ns = float(p[1]), p[2].strip().upper()
        lon, ew = float(p[3]), p[4].strip().upper()
        hd, pitch = float(p[5]), float(p[6])
        sp = float(p[7]) * SPEED_UNITS.get(unit.lower(), 1.0)
    except ValueError:
        return None
    lat, lon = deg_maybe_ddmm(abs(lat), 90.0), deg_maybe_ddmm(abs(lon), 180.0)
    if ns == "S":
        lat = -lat
    if ew == "W":
        lon = -lon
    if not (1.0 <= abs(lat) <= 90.0 and 1.0 <= abs(lon) <= 180.0):
        return None
    return dict(kind="BOAT", role="pos", lat=lat, lon=lon, alt=float("nan"),
                heading=hd, pitch=pitch, roll=float("nan"),
                speed_mps=sp, n_sat=-1, quality=-1, hdop=float("nan"),
                pdop=float("nan"), utc="")


def _from_nmea(rec: dict) -> dict:
    """把 parse_nmea 的结果归一成统一记录。"""
    kind = rec["kind"]
    if kind in ("GGA", "RMC"):
        sp = rec.get("speed_knots", float("nan")) * KNOT if kind == "RMC" else float("nan")
        return dict(kind=kind, role="pos", lat=rec.get("lat", float("nan")),
                    lon=rec.get("lon", float("nan")), alt=rec.get("alt", float("nan")),
                    heading=float("nan"), pitch=float("nan"), roll=float("nan"),
                    speed_mps=sp, n_sat=int(rec.get("n_sat", -1) or -1),
                    quality=int(rec.get("quality", -1)), hdop=rec.get("hdop", float("nan")),
                    pdop=float("nan"), utc=rec.get("utc", ""),
                    course=rec.get("course", float("nan")))
    return dict(kind=kind, role="aux", lat=float("nan"), lon=float("nan"),
                alt=float("nan"), heading=float("nan"), pitch=float("nan"),
                roll=float("nan"), speed_mps=float("nan"),
                n_sat=int(rec.get("n_sat", -1) or -1) if "n_sat" in rec else -1,
                quality=-1, hdop=rec.get("hdop", float("nan")),
                pdop=rec.get("pdop", float("nan")), utc="")


def parse_any(line: str, fieldmap: dict | None = None,
              boat_unit: str = "m/s") -> dict | None:
    """统一入口：NMEA / GPCHC / INSPVAX / HEADINGA / 船控 ASCII 行都能认。

    返回键：kind, role("pos"/"aux"), lat, lon, alt, heading, pitch, roll,
           speed_mps, n_sat, quality, hdop, pdop, utc（未知量给 NaN）。
    `fieldmap` 形如 {"GPCHC": {...}, "INSPVAX": {...}, "HEADINGA": {...}}。
    """
    line = line.strip().strip("\x00")
    if not line:
        return None
    fm = fieldmap or {}
    if line.startswith("$"):
        body = line.split("*")[0]
        if body.lstrip("$")[0:5].upper() == "GPCHC":
            if not _checksum_ok(line):
                return None
            return parse_gpchc(line, fm.get("GPCHC"))
        rec = parse_nmea(line)
        return _from_nmea(rec) if rec else None
    if line.startswith("#"):
        return parse_novatel(line, fm.get("INSPVAX") if line.startswith("#INSPVAX")
                             else fm.get("HEADINGA"))
    if line.startswith("GPS;"):
        return parse_boat(line, fm.get("boat_unit", boat_unit))
    return None


def nmea_to_epoch(utc_hhmmss: str, date_ddmmyy: str = "") -> float | None:
    """UTC 时分秒(+ddmmyy) → Unix 秒。缺日期时返回当天时间。"""
    import datetime as _dt
    try:
        hh, mm = int(utc_hhmmss[0:2]), int(utc_hhmmss[2:4])
        ss = float(utc_hhmmss[4:])
    except (ValueError, IndexError):
        return None
    base = _dt.datetime.now(_dt.timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0)
    if date_ddmmyy and len(date_ddmmyy) >= 6:
        try:
            d, m, y = int(date_ddmmyy[0:2]), int(date_ddmmyy[2:4]), int(date_ddmmyy[4:6])
            base = base.replace(year=2000 + y, month=m, day=d)
        except ValueError:
            pass
    return base.timestamp() + hh * 3600 + mm * 60 + ss