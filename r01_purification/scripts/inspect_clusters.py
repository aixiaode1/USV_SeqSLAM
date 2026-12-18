"""簇级几何统计导出，用来定规则阈值（不是流水线的一部分）。

输入：
  - 点云（可 `--no-deskew`）
输出：
  - `outputs/cluster_features.csv`（每簇 n/span/width/thick/dz/lin/pla/sca/nz…）
可调参数：
  - `--dataset 7777`、`--frames 80`、`--no-deskew`、`--out`

    python r01_purification/scripts/inspect_clusters.py --dataset 7777 --frames 80
"""

from __future__ import annotations

import argparse
import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "7777"
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
OUT_CSV = "outputs/cluster_features.csv"
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
INSPECT_FRAMES = 80
INSPECT_DESKEW = True     # 关掉可用 --no-deskew
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.session import build_geom, frame_reader

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=INSPECT_FRAMES)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--out", default=OUT_CSV)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset,
               data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.deskew.enabled = not args.no_deskew
    gp = build_geom(cfg)
    reader = frame_reader(cfg, max_frames=args.frames)

    rows = []
    for frame in reader.frames():
        fg = gp.process(frame)
        for f in fg.clusters.features:
            rows.append(dict(
                frame=fg.idx, water_z=fg.water_z,
                n=f["n"], r_med=f["r_med"], span=f["span"], width=f["width"],
                thick=f["thick"], dz=f["dz"], diag=f["diag"],
                z_min=f["z_min"], z_max=f["z_max"], z_med=f["z_median"],
                lin=f["linearity"], pla=f["planarity"], sca=f["scattering"],
                nz=abs(f["normal"][2]),
                cx=f["centroid"][0], cy=f["centroid"][1],
            ))
        if fg.idx % 20 == 0:
            print(f"frame {fg.idx:4d}  pts={fg.stats['n_kept']:5d}  "
                  f"clusters={fg.stats['n_clusters']:2d}  water_z={fg.water_z:+.2f}")
    import pandas as pd

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    if df.empty:
        print(f"\n0 clusters -> {args.out}（这段数据没有满足 min_points 的簇，可调小 --min-points）")
        return
    print(f"\n{len(df)} clusters over {df.frame.nunique()} frames -> {args.out}")
    print(df[["n", "r_med", "span", "width", "thick", "dz", "z_min", "z_max",
              "lin", "pla", "sca", "nz"]].describe(percentiles=[.1, .5, .9]).round(3).to_string())

if __name__ == "__main__":
    main()