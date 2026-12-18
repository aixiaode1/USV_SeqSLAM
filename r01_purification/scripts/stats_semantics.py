"""语义净化体检：现有规则判据到底错在哪（只统计，不改判定）。

输入 / 输出 / 可调参数都写成文件顶部的常量（`IN_*` / `OUT_*` / `STATS_*`），
改常量即可，命令行参数只是覆盖默认值。

    python r01_purification/scripts/stats_semantics.py
    python r01_purification/scripts/stats_semantics.py --datasets 6666 --frames 12
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASETS = "6666,7777,8888888,yyy"                        # 要体检的架次（逗号分隔）
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
OUT_JSON = "outputs/stats_semantics.json"                 # 汇总结果（JSON）
# 实际读取的文件由 PipelineCfg 按 <DATA_ROOT>/LIDAR|IMU/<架次>_*.csv 拼出来
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
STATS_FRAMES = 6          # 每个窗口取几帧
STATS_WINDOWS = 4         # 沿航程取几个窗口（0 → 1，越大越分散）
STATS_VISION = "off"      # off | render（规则不看图像，off 更快）
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.session import build_processor
from common.io.dataset import LidarReader        # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES, PURGE_CLASSES  # noqa: E402
from r01_purification.semantics.supervoxel import NODE_STAT_NAMES      # noqa: E402

IDX = {n: i for i, n in enumerate(NODE_STAT_NAMES)}


def session_span(path: str, chunk: int = 2_000_000) -> tuple[float, float]:
    import pandas as pd
    t0, t1 = None, None
    for ch in pd.read_csv(path, usecols=["timestamp"], chunksize=chunk):
        v = ch["timestamp"].to_numpy()
        t0 = float(v[0]) if t0 is None else t0
        t1 = float(v[-1])
    return (t0 or 0.0, t1 or 0.0)


def analyse(ds: str, n_frames: int, n_windows: int, vision: str) -> dict:
    cfg = PipelineCfg(dataset=ds, data_root=DATA_ROOT)
    cfg.vision.mode = vision
    cfg.max_frames = n_frames
    path = cfg.lidar_path()
    t0, t1 = session_span(path)

    proc = build_processor(cfg, net=None)

    per_frame = []
    reason_pts: dict[str, int] = {}
    reason_nodes: dict[str, int] = {}
    cls_pts = np.zeros(len(CLASS_NAMES) + 1, np.int64)   # 末位放 total
    conf_sum = np.zeros(len(CLASS_NAMES))
    conf_cnt = np.zeros(len(CLASS_NAMES), np.int64)
    conf_low = np.zeros(len(CLASS_NAMES), np.int64)
    zrel_vals: dict[int, list] = {c: [] for c in CLASS_NAMES}
    sus = dict(miss_water=0, water_high=0, water_vertical=0, miss_veg=0,
               purge_water=0, purge_veg=0, purge_dyn=0, total=0, moving_nodes=0,
               nodes=0)
    purge_bad = 0

    for w in range(max(n_windows, 1)):
        frac = 0.02 + 0.9 * (w / max(n_windows - 1, 1)) if n_windows > 1 else 0.02
        t_abs = t0 + (t1 - t0) * frac
        reader = LidarReader(path, dt=cfg.frame_dt, max_frames=n_frames, t_start=t_abs)
        for frame in reader.frames():
            res = proc.process(frame)
            xyz = res.xyz
            lab = res.point_labels
            p2n = res.sv.point2node
            st = res.sv.node_stats
            nz_pt = st[p2n, IDX["nz"]]
            sca_pt = st[p2n, IDX["scattering"]]
            pla_pt = st[p2n, IDX["planarity"]]
            wz = float(res.geom.water_z)

            cls_pts[-1] += len(lab)
            for c in range(len(CLASS_NAMES)):
                m = lab == c
                k = int(m.sum())
                cls_pts[c] += k
                if k:
                    conf = res.node_conf[res.sv.point2node][m]
                    conf_sum[c] += float(conf.sum())
                    conf_cnt[c] += k
                    conf_low[c] += int((conf < 0.5).sum())
                    if c != 6:
                        zrel_vals[c].append(xyz[m, 2] - wz)

            # ---- 可疑点：按现有阈值反推“本该是别的类”的点 ----
            sus["miss_water"] += int(((lab == 0) & (np.abs(xyz[:, 2] - wz) <= 0.2)
                                      & (np.abs(nz_pt) >= 0.5)).sum())
            sus["water_high"] += int(((lab == 1) & (xyz[:, 2] > wz + 0.4)).sum())
            sus["water_vertical"] += int(((lab == 1) & (np.abs(nz_pt) < 0.35)).sum())
            sus["miss_veg"] += int((np.isin(lab, (2, 4)) & (sca_pt >= 0.22)
                                    & (pla_pt < 0.55)).sum())
            pur = res.purge
            sus["purge_water"] += int((lab[pur] == 1).sum())
            sus["purge_veg"] += int((lab[pur] == 5).sum())
            sus["purge_dyn"] += int((lab[pur] == 6).sum())
            sus["total"] += len(lab)
            sus["moving_nodes"] += int((res.node_labels == 6).sum())
            sus["nodes"] += len(res.node_labels)

            # 归类原因（按节点，并按点数加权）
            for r, m in _reason_groups(res.rules["reason"]):
                reason_nodes[r] = reason_nodes.get(r, 0) + int(m.sum())
                reason_pts[r] = reason_pts.get(r, 0) + int(res.sv.node_count[m].sum())

            els = res.stats.get("t_total_ms")
            per_frame.append(dict(frame=int(res.geom.idx), t=round(frame.t1 - t0, 1),
                                  n=len(lab), purge=float(res.purge.mean()),
                                  nodes=len(res.node_labels),
                                  moving=int((res.node_labels == 6).sum()),
                                  t_ms=round(float(els or 0), 1)))

    out = dict(dataset=ds, sessions_span_s=round(t1 - t0, 1), frames=len(per_frame),
               vision=vision, per_frame=per_frame, suspects=sus,
               reason_points=dict(sorted(reason_pts.items(), key=lambda kv: -kv[1])),
               reason_nodes=dict(sorted(reason_nodes.items(), key=lambda kv: -kv[1])),
               class_points={CLASS_NAMES[c]: int(cls_pts[c]) for c in CLASS_NAMES},
               class_share={CLASS_NAMES[c]: round(float(cls_pts[c]) / max(cls_pts[-1], 1), 4)
                            for c in CLASS_NAMES},
               conf_mean={CLASS_NAMES[c]: round(float(conf_sum[c]) / max(conf_cnt[c], 1), 3)
                          for c in CLASS_NAMES if conf_cnt[c]},
               conf_low_share={CLASS_NAMES[c]: round(float(conf_low[c]) / max(conf_cnt[c], 1), 3)
                               for c in CLASS_NAMES if conf_cnt[c]},
               z_above_water={CLASS_NAMES[c]: (round(float(np.median(np.concatenate(v))), 2),
                                            round(float(np.percentile(np.concatenate(v), 10)), 2),
                                            round(float(np.percentile(np.concatenate(v), 90)), 2))
                           for c, v in zrel_vals.items() if v},
               ms_per_frame=round(float(np.mean([r["t_ms"] for r in per_frame])), 1)
               if per_frame else 0.0)
    out["purge_ratio"] = round(float(cls_pts[list(PURGE_CLASSES)].sum()) / max(cls_pts[-1], 1), 4)
    return out


def _reason_groups(reason: np.ndarray):
    """把逐节点的 reason 字符串归成固定几类，便于统计。"""
    keys = [("贴水面", "水面"), ("高散射", "植被"), ("桥墩", "桥墩"),
            ("岸壁", "岸壁"), ("泊位", "泊位"), ("桥面", "桥面")]
    seen = {}
    for r in np.unique(reason):
        if not r:
            continue
        name = next((v for k, v in keys if k in r), "其他")
        seen[name] = reason == r
    if not seen:
        return []
    return list(seen.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=DATASETS)
    ap.add_argument("--frames", type=int, default=STATS_FRAMES)
    ap.add_argument("--windows", type=int, default=STATS_WINDOWS)
    ap.add_argument("--vision", default=STATS_VISION, choices=["off", "render"])
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()

    all_out = {}
    for ds in [s.strip() for s in args.datasets.split(",") if s.strip()]:
        print(f"\n=== {ds} ===")
        try:
            r = analyse(ds, args.frames, args.windows, args.vision)
        except Exception as e:                      # 缺文件/格式不对不要中断其它架次
            print(f"  跳过：{e}")
            continue
        all_out[ds] = r
        print(f"  帧 {r['frames']}，{r['ms_per_frame']} ms/帧，净化 {r['purge_ratio']*100:.1f}%")
        for c in CLASS_NAMES:
            if r["class_points"][CLASS_NAMES[c]]:
                print(f"    {c} {CLASS_NAMES[c]:<8} 占 {r['class_share'][CLASS_NAMES[c]]*100:5.1f}%"
                      f"  conf {r['conf_mean'].get(CLASS_NAMES[c], 0):.2f}"
                      f"  低置信 {r['conf_low_share'].get(CLASS_NAMES[c], 0)*100:4.0f}%"
                      f"  z-水面 {r['z_above_water'].get(CLASS_NAMES[c])}")
        s = r["suspects"]
        tot = max(s["total"], 1)
        print(f"    可疑：漏水面 {s['miss_water']/tot*100:.1f}% | 水面偏高 "
              f"{s['water_high']/tot*100:.1f}% | 水面吞竖直 {s['water_vertical']/tot*100:.1f}%"
              f" | 漏植被 {s['miss_veg']/tot*100:.1f}%")
        print(f"    净化构成：水 {s['purge_water']/tot*100:.1f}% / 植被 "
              f"{s['purge_veg']/tot*100:.1f}% / 动态 {s['purge_dyn']/tot*100:.1f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_out, f, ensure_ascii=False, indent=2)
    print(f"\n写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())