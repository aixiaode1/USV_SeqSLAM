"""GNSS 解析与落盘：组合导航语句（$GPCHC / #INSPVAX / #HEADINGA）+ 船控 ASCII 行。

输入：
  - 无外部数据：全部用内联构造的语句（含校验和），现场上位机导出的真实格式
  - `protocol.py` 的 `parse_any` / `writers.GnssWriter` / `sources._LineFramer`
输出：
  - 控制台 `=== PASS ===` 或失败断言
可调参数：
  - 无（阈值都写在用例里）

用法：
    python r07_dataset/tests/test_gnss.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r07_dataset.acquisition import protocol, writers                    # noqa: E402
from r07_dataset.acquisition.sources import _LineFramer                  # noqa: E402

FAIL = []


def check(cond, msg):
    if cond:
        print("  ok   " + msg)
    else:
        print("  FAIL " + msg)
        FAIL.append(msg)


def cs(body: str) -> str:
    c = 0
    for ch in body:
        c ^= ord(ch)
    return "*%02X" % c


GPCHC = ("$GPCHC,2277,406575.4000,45.0,-1.2,0.8,0.010,0.012,0.011,0.02,0.01,9.81,"
         "30.50001234,114.30004567,5.32,1.200,0.300,0.000,0,0,18")
HDR = "#INSPVAX,COM1,0,78.5,FINESTEERING,2158,158657.000,02000000,4be7,16060"
TAIL = ("INS_ALIGNMENT_COMPLETE,INS_SOLUTION_GOOD,30.50001234,114.30004567,5.32,"
        "-1.20,1.200,0.300,0.000,0.5,-1.2,45.0")
HDR2 = "#HEADINGA,COM1,0,78.5,FINESTEERING,2158,158657.000,02000000,4be7,16060"
TAIL2 = "SOL_COMPUTED,NARROW_INT,123.4,0.0,1.2,0.0,0.0,0,0,0,0,0,17"


def test_gpchc():
    print("[1] $GPCHC")
    r = protocol.parse_any(GPCHC + cs(GPCHC[1:]))
    check(r is not None and r["kind"] == "GPCHC", "认得 $GPCHC")
    assert r
    check(abs(r["lat"] - 30.50001234) < 1e-8, f"纬度 {r['lat']:.8f}")
    check(abs(r["lon"] - 114.30004567) < 1e-8, f"经度 {r['lon']:.8f}")
    check(abs(r["heading"] - 45.0) < 1e-6, "航向=第 3 段")
    check(abs(r["pitch"] + 1.2) < 1e-6 and abs(r["roll"] - 0.8) < 1e-6, "俯仰/横滚")
    check(r["n_sat"] == 18, "卫星数=第 20 段")
    check(abs(r["speed_mps"] - 1.2369) < 1e-3,
          f"速度由 ENU 合成 {r['speed_mps']:.4f} m/s（不是直接取第 18 段）")
    check(r["utc"].startswith("16") and len(r["utc"]) == 10,
          f"GPSTime 转出 utc={r['utc']}")
    check(protocol.parse_any(GPCHC + "*00") is None, "校验和错的丢掉")


def test_fieldmap():
    print("[2] 字段下标可配")
    shifted = "$GPCHC,2277,406575.4000,45.0,-1.2,0.8,0.010,0.012,0.011,0.02,0.01,9.81," \
              "0,30.50001234,114.30004567,5.32,1.200,0.300,0.000,0,0,18"
    check(protocol.parse_any(shifted + cs(shifted[1:])) is None,
          "默认下标下 lat 落在 0 → 判无效，不写垃圾")
    fm = {"GPCHC": {"lat": 13, "lon": 14, "alt": 15, "ve": 16, "vn": 17, "vu": 18,
                    "speed": 19, "sats": 21}}
    r = protocol.parse_any(shifted + cs(shifted[1:]), fm)
    check(r is not None and abs(r["lat"] - 30.50001234) < 1e-8, "改下标后能读对")


def test_novatel():
    print("[3] #INSPVAX / #HEADINGA")
    line = HDR + ";" + TAIL
    r = protocol.parse_any(line + cs(line[1:]))
    check(r is not None and r["kind"] == "INSPVAX", "认得 #INSPVAX")
    assert r
    check(abs(r["lat"] - 30.50001234) < 1e-8 and abs(r["lon"] - 114.30004567) < 1e-8,
          "经纬度")
    check(abs(r["speed_mps"] - 1.2369) < 1e-3, f"ENU 速度 {r['speed_mps']:.4f}")
    off = HDR + ";X," + TAIL                      # 多一个字段，模拟固件差异
    r2 = protocol.parse_any(off + cs(off[1:]))
    check(r2 is not None and abs(r2["lat"] - 30.50001234) < 1e-6, "错位一格能自愈")
    l2 = HDR2 + ";" + TAIL2
    r3 = protocol.parse_any(l2 + cs(l2[1:]))
    check(r3 is not None and r3["kind"] == "HEADINGA" and r3["role"] == "aux",
          "HEADINGA 当辅助句")
    assert r3
    check(abs(r3["heading"] - 123.4) < 1e-6, f"航向 {r3['heading']:.1f}°（避开全零字段）")
    check(r3["n_sat"] == 17, "卫星数=第 12 段")


def test_boat():
    print("[4] 船控 ASCII 行")
    r = protocol.parse_any("GPS;30.50001234;N;114.30004567;E;45.0;-1.2;1.20")
    check(r is not None and r["kind"] == "BOAT", "认得 GPS;...;")
    assert r
    check(abs(r["speed_mps"] - 1.2) < 1e-6, "默认按 m/s（GPCHC 分支）")
    r2 = protocol.parse_any("GPS;30.5;S;114.3;W;45.0;-1.2;7.20")
    check(r2 and r2["lat"] < 0 and r2["lon"] < 0, "南纬/西经取负")
    # GGA 分支下船控发的是 ddmm.mmmm：3030.000123 / 11418.000123
    r3 = protocol.parse_any("GPS;3030.000123;N;11418.000123;E;45.0;-1.2;1.20")
    check(r3 is not None and abs(r3["lat"] - 30.50000205) < 1e-6,
          f"ddmm 口径自动换算 {r3['lat'] if r3 else None}")
    check(protocol.parse_any("GPS;999;N;114.3;E;45;-1.2;7.2") is None, "越界丢弃")


def test_framer():
    print("[5] 字节流切句")
    f = _LineFramer()
    out = f.feed(b"$GPCHC,1,2,3")
    out += f.feed(b",4,5\r\n$GNGGA,x\r\n")
    check(out == ["$GPCHC,1,2,3,4,5", "$GNGGA,x"], f"半包拼行 {out}")
    f2 = _LineFramer(max_buf=32)
    big = ("GPS;" + "1" * 20 + "GPS;" + "2" * 20 + "GPS;" + "3" * 4).encode()
    out2 = f2.feed(big)
    check(len(out2) >= 2 and all(o.startswith("GPS;") for o in out2),
          f"无换行的 GPS; 粘连也能切开 {len(out2)} 段")


def test_writer():
    print("[6] GnssWriter 落盘")
    d = tempfile.mkdtemp()
    w = writers.GnssWriter(os.path.join(d, "a.nmea"), os.path.join(d, "a.csv"))
    w.write_line(GPCHC + cs(GPCHC[1:]), 1000.0)
    gga = "$GNGGA,165615.40,3030.000123,N,11418.000123,E,4,18,0.7,5.0,M,0,M,,"
    rmc = "$GNRMC,165615.40,A,3030.000123,N,11418.000123,E,2.33,45.0,101226,,A"
    w.write_line(rmc + cs(rmc[1:]), 1000.1)
    w.write_line(gga + cs(gga[1:]), 1000.2)        # 同一历元的 GGA 应被抑制
    w.close()
    lines = open(os.path.join(d, "a.csv"), encoding="utf-8").read().strip().splitlines()
    check(lines[0].split(",")[0:3] == ["utc", "lat", "lon"], "前 11 列顺序不变")
    check(lines[0].endswith("src,heading_deg,pitch_deg,speed_kmh"), "追加 4 列")
    check(len(lines) == 3, f"GPCHC + RMC 共 2 行（GGA 去重），实际 {len(lines)-1}")
    row = lines[1].split(",")
    check(row[11] == "GPCHC" and row[13] == "-1.20", f"GPCHC 行 {row[11:15]}")
    check(row[5] == "18", "卫星数没被 RMC 的 -1 冲掉") or None
    row2 = lines[2].split(",")
    check(row2[11] == "RMC" and row2[5] == "18",
          f"RMC 行保留 GPCHC 的卫星数 {row2[5]}")
    print(f"    样本：{lines[1]}")


def main() -> int:
    test_gpchc()
    test_fieldmap()
    test_novatel()
    test_boat()
    test_framer()
    test_writer()
    print()
    if FAIL:
        print(f"=== {len(FAIL)} 项失败 ===")
        return 1
    print("=== PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())