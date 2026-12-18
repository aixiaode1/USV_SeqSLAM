"""数据体检：拿到新数据先跑这一条，看还缺什么、够不够做在线标定。

输入：
  - `--data-root` 数据根目录（默认取 `PipelineCfg.data_root`）
  - `--dataset` 架次名（如 6666 / 8888）
  - 约定目录：`LIDAR/<架次>_radar.csv`、`IMU/<架次>_imu.csv`、`videoi/<架次>.mp4`
    （可选）`camera/<架次>_frames.csv`、`calib/<架次>.json`
输出：
  - 控制台逐项 PASS/WARN/FAIL 清单 + 结论（能否进阶段 B）
  - `--json` 时额外写 `outputs/check_data_<架次>.json`
可调参数：
  - `--frames 40`（量激励用的帧数）、`--icp-voxel 0.8`、`--icp-cap 500`
  - `--min-speed 1.0`（标定航段速度合格线，m/s）、`--min-yaw 20`（角速度合格线，°/s）
  - `--json` 输出路径开关

用法：
    python r04_time_offset/scripts/check_data.py --dataset 6666
    python r04_time_offset/scripts/check_data.py --data-root E:\\data\\new --dataset 8888 --json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "6666"
DATA_ROOT = ""            # "" = 用 config.py 里的默认数据根目录
IN_WEIGHTS = "outputs/semantics_weights_6666.npz"
# ============================ 可调参数（只改这一段） ============================
CHECK_FRAMES = 40
ICP_VOXEL = 0.8           # ICP 下采样体素（米）
ICP_CAP = 500             # ICP 每次最多用多少点
MIN_SPEED = 1.0           # 判"速度激励不足"的阈值（m/s）
MIN_YAW = 20.0            # 判"转角激励不足"的阈值（°）
# ==============================================================================

from r04_time_offset.calib.timeoffset import CameraK, residual_map   # noqa: E402
from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from r01_purification.preprocess.filters import estimate_water_height  # noqa: E402
from common.utils.knn import GridNN                          # noqa: E402

OK, WARN, BAD, GATE = "PASS", "WARN", "FAIL", "GATE"
REPORT: list[tuple[str, str, str]] = []


def add(level: str, item: str, note: str) -> None:
    REPORT.append((level, item, note))


def section(title: str) -> None:
    print(f"\n--- {title} ---")


# ---------------------------------------------------------------- 几何工具
def voxel_down(xyz: np.ndarray, size: float, cap: int, seed: int = 0) -> np.ndarray:
    if len(xyz) == 0:
        return xyz
    key = np.floor(xyz / max(size, 1e-3)).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    pts = xyz[np.sort(idx)]
    if cap and len(pts) > cap:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), cap, replace=False)]
    return pts


def icp_delta(src: np.ndarray, dst: np.ndarray, iters: int = 8, max_r: float = 2.0):
    """点对点 ICP（粗估帧间位移，只用于体检不要当里程计）。返回 (R, t)。"""
    R = np.eye(3)
    t = np.zeros(3)
    cur = src.copy()
    nn = GridNN(dst, max_r)
    for _ in range(iters):
        idx, _d2 = nn.query_knn(cur, 1, max_r=max_r)
        m = idx[:, 0] >= 0
        if m.sum() < 20:
            break
        a = cur[m]
        b = dst[idx[m, 0]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        U, _S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R_ = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t_ = cb - R_ @ ca
        cur = cur @ R_.T + t_
        R = R_ @ R
        t = R_ @ t + t_
    return R, t


def sigma_tau_ms(v: float, w_deg: float, n: int = 3000, sigma_px: float = 1.0) -> float:
    rng = np.random.default_rng(0)
    p_W = np.column_stack([rng.uniform(-6, 6, n), rng.uniform(-2.5, 2.5, n),
                           rng.uniform(6, 25, n)])
    nu = np.array([v, 0.0, 0.0])
    om = np.array([0.0, 0.0, np.radians(w_deg)])
    _, dr, _ = residual_map(p_W, np.eye(3), np.zeros(3), nu, om, np.zeros((n, 2)),
                            np.eye(3), np.array([0.2, 0.0, 0.0]), CameraK(), 0.0)
    H = float(np.sum(dr ** 2) / sigma_px ** 2)
    return float(1e3 / np.sqrt(max(H, 1e-30)))


# ---------------------------------------------------------------- 检查项
def check_lidar(root: str, ds: str) -> dict | None:
    section("1 激光点云")
    path = os.path.join(root, "LIDAR", f"{ds}_radar.csv")
    if not os.path.exists(path):
        add(BAD, "LIDAR 文件", f"缺 {path}")
        return None
    head = pd.read_csv(path, nrows=5)
    need = {"x", "y", "z", "power", "timestamp"}
    miss = need - set(head.columns)
    if miss:
        add(BAD, "LIDAR 列名", f"缺 {sorted(miss)}（应有 x,y,z,power,timestamp）")
    else:
        add(OK, "LIDAR 列名", "x,y,z,power,timestamp")

    d = pd.read_csv(path, usecols=["timestamp"])
    ts = d["timestamp"].to_numpy(dtype=np.float64)
    dif = np.diff(ts)
    n_back = int((dif < -1e-9).sum())
    worst = float(dif.min()) if len(dif) else 0.0
    # 帧边界处偶有几毫秒的回退是 Livox 记录顺序导致，属正常
    mono = worst > -5e-3
    add(OK if mono else BAD, "时间戳单调",
        f"{len(ts)} 点，{ts[-1]-ts[0]:.1f} s；回退 {n_back} 处，最负 {worst*1e3:.1f} ms")
    size_mb = os.path.getsize(path) / 1e6
    add(OK, "文件大小", f"{size_mb:.1f} MB")
    return dict(path=path, t0=float(ts[0]), t1=float(ts[-1]), n_points=len(ts))


def check_imu(root: str, ds: str, lidar: dict | None) -> dict | None:
    section("2 IMU")
    path = os.path.join(root, "IMU", f"{ds}_imu.csv")
    if not os.path.exists(path):
        add(WARN, "IMU 文件", f"缺 {path}（去畸变与晃动判据都会退化）")
        return None
    head = pd.read_csv(path, nrows=5)
    cols = set(head.columns)
    need_g = {c for c in cols if c.startswith("angular_velocity")}
    need_a = {c for c in cols if c.startswith("linear_acceleration")}
    if len(need_g) < 3 or len(need_a) < 3:
        add(WARN, "IMU 列名", f"角速度 {sorted(need_g)}，加速度 {sorted(need_a)}")
    else:
        add(OK, "IMU 列名", "三轴角速度 + 三轴加速度")

    imu = ImuSeries(path)
    rate = 1.0 / max(np.median(np.diff(imu.t)), 1e-9)
    add(OK if rate > 50 else WARN, "IMU 采样率", f"{rate:.0f} Hz")
    g = np.linalg.norm(imu.gyro, axis=1) * 180 / np.pi
    add(OK, "角速度 RMS", f"{np.sqrt(np.mean(g**2)):.2f} °/s（全程），峰值 {g.max():.1f} °/s")
    if lidar:
        ov = min(imu.t[-1], lidar["t1"]) - max(imu.t[0], lidar["t0"])
        add(OK if ov > 0.5 * (lidar["t1"] - lidar["t0"]) else WARN, "时基重叠",
            f"{ov:.1f} s / 激光 {lidar['t1']-lidar['t0']:.1f} s")
    return dict(path=path, rate_hz=float(rate))


def check_camera(root: str, ds: str) -> dict:
    section("3 相机与时间戳")
    vids = (glob.glob(os.path.join(root, "videoi", f"{ds}*")) +
            glob.glob(os.path.join(root, "videoi", "*.mp4")))
    tsf = os.path.join(root, "camera", f"{ds}_frames.csv")
    info = dict(video=bool(vids), timestamps=False)
    if vids:
        add(OK, "视频文件", os.path.basename(vids[0]))
        try:
            import cv2
            cap = cv2.VideoCapture(vids[0])
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            add(OK if fps > 5 else WARN, "视频帧率", f"{fps:.1f} fps，{n} 帧，{n/max(fps,1e-6):.1f} s")
            info.update(fps=fps, frames=n)
        except Exception as e:
            add(WARN, "视频可读性", str(e)[:60])
    else:
        add(WARN, "视频文件", "缺（视觉得走 render 伪图像）")

    if os.path.exists(tsf):
        d = pd.read_csv(tsf)
        cols = set(d.columns)
        ok_cols = {"timestamp"} <= cols
        add(OK if ok_cols else WARN, "相机时间戳列", str(sorted(cols)))
        if ok_cols:
            t = d["timestamp"].to_numpy(dtype=np.float64)
            add(OK if np.all(np.diff(t) > 0) else BAD, "相机时间戳单调", f"{len(t)} 帧")
            info.update(timestamps=True, t0=float(t[0]), t1=float(t[-1]))
    else:
        add(BAD, "相机逐帧时间戳", f"缺 {tsf}（没有它 τ 无法估）")
    return info


def check_calib(root: str, ds: str) -> dict:
    section("4 标定文件")
    path = os.path.join(root, "calib", f"{ds}.json")
    if not os.path.exists(path):
        add(BAD, "标定 JSON", f"缺 {path}（内参 + T_cb/T_bL 粗值）")
        return {}
    cfg = json.load(open(path, encoding="utf-8"))
    cam = cfg.get("camera", {})
    need = {"fx", "fy", "cx", "cy"}
    fx = float(cam.get("fx") or 0.0)
    add(OK if (need <= set(cam) and fx > 0) else WARN, "内参",
        f"fx={cam.get('fx')} fy={cam.get('fy')} cx={cam.get('cx')} cy={cam.get('cy')}"
        + ("" if fx > 0 else "（还是模板，未标定）"))
    for key in ("T_bL", "T_cb"):
        add(OK if key in cfg else WARN, key, "有" if key in cfg else "缺（可用单位阵当先验，精度差）")
    add(OK if "tau" in cfg else WARN, "tau 初值", f"{cfg.get('tau')}")
    return cfg


def check_gnss(root: str, ds: str) -> dict:
    section("6 GNSS")
    nmea = os.path.join(root, "GNSS", f"{ds}_gnss.nmea")
    csvf = os.path.join(root, "GNSS", f"{ds}_gnss.csv")
    info = {}
    if not os.path.exists(nmea) and not os.path.exists(csvf):
        add(WARN, "GNSS 文件", f"缺 GNSS/{ds}_gnss.nmea|csv（内容 6 的降级切换要用）")
        return info
    if os.path.exists(csvf):
        d = pd.read_csv(csvf)
        if len(d) == 0:
            add(WARN, "GNSS 行数",
                "0 条定位：这趟没接 GPS，或串口被占用/没定位（不影响点云与视频）")
            return info
        add(OK, "GNSS 行数", f"{len(d)} 条定位")
        if "src" in d:
            srcs = d["src"].dropna().astype(str).value_counts()
            if len(srcs):
                add(OK, "定位语句", "、".join(f"{k}×{v}" for k, v in srcs.items()))
                info["src"] = [str(s) for s in srcs.index]
        if "n_sat" in d:
            sats = pd.to_numeric(d["n_sat"], errors="coerce").dropna()
            sats = sats[sats >= 0]
            if len(sats):
                add(OK if sats.median() >= 8 else WARN, "卫星数中位",
                    f"{sats.median():.0f}（≥8 才好，<6 属降级）")
                info["sats_median"] = float(sats.median())
        if "quality" in d:
            q = pd.to_numeric(d["quality"], errors="coerce").dropna()
            q = q[q >= 0]          # GPCHC/INSPVAX 没有 NMEA 质量字段，落盘记 -1
            if len(q):
                frac_rtk = float((q >= 4).mean())
                add(OK if frac_rtk > 0.5 else WARN, "固定解占比",
                    f"{frac_rtk*100:.0f}%（RTK 固定=4；单点=1 只能当粗参考）")
                info["rtk_ratio"] = frac_rtk
            else:
                add(WARN, "固定解占比",
                    "无 GGA 质量字段（组合导航 $GPCHC/#INSPVAX），按卫星数/速度判断")
        if "pdop" in d:
            p = pd.to_numeric(d["pdop"], errors="coerce").dropna()
            if len(p):
                add(OK if p.median() < 3 else WARN, "PDOP 中位", f"{p.median():.1f}")
        for col, name in (("speed_mps", "速度样本"), ("heading_deg", "航向样本")):
            if col in d:
                v = pd.to_numeric(d[col], errors="coerce").dropna()
                if len(v) > 3:
                    add(OK, name, f"{len(v)} 条，中位 {v.median():.2f}")
        if {"lat", "lon"} <= set(d.columns):
            la = pd.to_numeric(d["lat"], errors="coerce").dropna()
            lo_ = pd.to_numeric(d["lon"], errors="coerce").dropna()
            if len(la) and len(lo_):
                good = bool((la.abs() <= 90).all() and (lo_.abs() <= 180).all())
                add(OK if good else BAD, "经纬度合法",
                    f"均值 {la.mean():.6f}, {lo_.mean():.6f}" if good
                    else "出现越界值：字段索引不对，改 gnss_fieldmap")
    if os.path.exists(nmea):
        n = sum(1 for _ in open(nmea, encoding="utf-8", errors="ignore"))
        add(OK, "NMEA 原始行", f"{n} 行")
    return info


def check_excitation(root: str, ds: str, lidar: dict | None, frames: int,
                     voxel: float, cap: int, min_v: float, min_w: float,
                     mode: str = "tracker", weights: str = "") -> dict:
    section(f"5 运动激励（前 {frames} 帧）")
    if not lidar:
        add(BAD, "激励", "没有点云，无法评估")
        return {}
    cfg = PipelineCfg(dataset=ds, data_root=DATA_ROOT or PipelineCfg().data_root,
                   max_frames=frames)
    cfg.data_root = root
    cfg.vision.mode = "off"

    # 结构点数（水上、30 m 内）：在线标定真正能用的对应点数量级
    n_struct = []
    for fr in LidarReader(lidar["path"], dt=cfg.frame_dt, max_frames=frames).frames():
        wz = float(estimate_water_height(fr.xyz)[0])
        m = (fr.xyz[:, 2] > wz + 0.3) & (np.linalg.norm(fr.xyz[:, :2], axis=1) < 30)
        n_struct.append(int(m.sum()))

    v_icp = None
    if mode == "icp":
        # 粗估：点对点 ICP。**沿长直岸壁会滑移**，只当量级参考
        dts, vs, ws = [], [], []
        prev = None
        for n, fr in enumerate(LidarReader(lidar["path"], dt=cfg.frame_dt,
                                           max_frames=frames).frames()):
            dts.append(fr.t1 - fr.t0)
            wz = float(estimate_water_height(fr.xyz)[0])
            m = (fr.xyz[:, 2] > wz + 0.3) & (np.linalg.norm(fr.xyz[:, :2], axis=1) < 30)
            pts = voxel_down(fr.xyz[m], voxel, cap, seed=n)
            if prev is not None and len(pts) > 30 and len(prev) > 30:
                R, t = icp_delta(prev, pts)
                dt = max(fr.t1 - fr.t0, 1e-3)
                vs.append(float(np.linalg.norm(t)) / dt)
                ws.append(float(abs(np.degrees(np.arctan2(R[1, 0], R[0, 0])))) / dt)
            prev = pts
        v_med = float(np.median(vs)) if vs else 0.0
        v_max = float(np.max(vs)) if vs else 0.0
        w_med = float(np.median(ws)) if ws else 0.0
        w_max = float(np.max(ws)) if ws else 0.0
        dt_med = float(np.median(dts)) if dts else cfg.frame_dt
        src = "ICP 粗估（沿墙可能滑移）"
    else:
        # 用语义阶段的帧间刚体配准（与关键帧/动态判定同一条路径，已校验）
        from common.io.session import build_processor
        from r01_purification.semantics.fusion import SemanticNet
        w_path = weights or ""
        net = SemanticNet.load(w_path) if (w_path and os.path.exists(w_path)) else None
        proc = build_processor(cfg, net=net)
        vs, ws, dt_med = [], [], cfg.frame_dt
        for fr in LidarReader(lidar["path"], dt=cfg.frame_dt, max_frames=frames).frames():
            proc.process(fr)
            st = proc.tracker.last_stats
            vs.append(float(np.hypot(st.get("ego_x", 0.0), st.get("ego_y", 0.0))) / cfg.frame_dt)
            ws.append(abs(float(st.get("ego_yaw_deg", 0.0))) / cfg.frame_dt)
        v_med = float(np.median(vs)) if vs else 0.0
        v_max = float(np.max(vs)) if vs else 0.0
        w_med = float(np.median(ws)) if ws else 0.0
        w_max = float(np.max(ws)) if ws else 0.0
        src = "语义节点配准（生产路径）"

    add(OK, "帧率", f"{1/dt_med:.1f} Hz（dt 中位 {dt_med*1e3:.0f} ms）")
    add(OK, "结构点数/帧", f"中位 {int(np.median(n_struct))}（水上、30 m 内）")
    add(OK if v_med >= min_v else WARN, "线速度中位",
        f"{v_med:.2f} m/s（合格线 {min_v}）｜{src}")
    add(OK if w_max >= min_w else WARN, "角速度峰值",
        f"{w_max:.1f} °/s（合格线 {min_w}，需出现 ≥2 次）")
    sig = sigma_tau_ms(v_med, w_med, n=max(int(np.median(n_struct)), 50))
    add(OK if sig <= 0.3 else GATE, "预测 σ_τ",
        f"{sig:.2f} ms（1 px、{int(np.median(n_struct))} 个静态点；≤0.3 才够标定航段）")
    return dict(v_med=v_med, w_med=w_med, v_max=v_max, w_max=w_max,
                sigma_tau_ms=sig, struct_points=int(np.median(n_struct)), mode=mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=CHECK_FRAMES)
    ap.add_argument("--icp-voxel", type=float, default=ICP_VOXEL)
    ap.add_argument("--icp-cap", type=int, default=ICP_CAP)
    ap.add_argument("--min-speed", type=float, default=MIN_SPEED)
    ap.add_argument("--min-yaw", type=float, default=MIN_YAW)
    ap.add_argument("--excitation", default="tracker", choices=["tracker", "icp"],
                    help="tracker=语义节点配准（准，慢）；icp=点对点 ICP 粗估（快，沿墙会滑移）")
    ap.add_argument("--weights", default=IN_WEIGHTS)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    root = args.data_root or PipelineCfg().data_root
    print(f"数据体检：{root} / {args.dataset}")

    lid = check_lidar(root, args.dataset)
    imu = check_imu(root, args.dataset, lid)
    cam = check_camera(root, args.dataset)
    cal = check_calib(root, args.dataset)
    gnss = check_gnss(root, args.dataset)
    exc = check_excitation(root, args.dataset, lid, args.frames, args.icp_voxel,
                           args.icp_cap, args.min_speed, args.min_yaw,
                           mode=args.excitation, weights=args.weights)

    section("汇总")
    n_bad = sum(1 for lv, _, _ in REPORT if lv == BAD)
    n_warn = sum(1 for lv, _, _ in REPORT if lv == WARN)
    n_gate = sum(1 for lv, _, _ in REPORT if lv == GATE)
    for lv, item, note in REPORT:
        mark = {"PASS": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]", "GATE": "[GATE]"}[lv]
        print(f"  {mark} {item:<16} {note}")

    print()
    if n_bad == 0 and n_gate == 0:
        print("结论：数据齐、激励够 —— 可直接进阶段 B（在线标定收敛）。")
    elif n_bad == 0:
        print("结论：文件齐了，但激励/精度不达标（[GATE]）—— 补一段 ≥1 m/s、"
              "含 2–3 次 ≥20 °/s 转向的航段。")
    else:
        print(f"结论：还缺 {n_bad} 项必需数据（见 [FAIL]），补齐后才能做在线标定。")
    print(f"（{n_bad} 项 FAIL，{n_gate} 项不达标，{n_warn} 项 WARN）")

    if args.json:
        out = os.path.join(PROJECT_ROOT, "outputs", f"check_data_{args.dataset}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(dict(root=root, dataset=args.dataset,
                           report=[dict(level=a, item=b, note=c) for a, b, c in REPORT],
                           lidar=lid, imu=imu, camera=cam, calib_keys=list(cal),
                           gnss=gnss, excitation=exc), f, ensure_ascii=False, indent=2)
        print("JSON ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())