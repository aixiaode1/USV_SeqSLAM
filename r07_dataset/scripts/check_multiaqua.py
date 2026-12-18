"""MULTIAQUA 样本统计：LiDAR→像素标签转移、4 类分布、与 ZED 深度的一致性。

输入：
  - `--sample` MULTIAQUA 解压目录（annotation/lidar/calibration，深度可选）
输出：
  - `--out` JSON 汇总；`--csv` 逐帧明细（默认 outputs/multiaqua_projection_stats.*）
可调参数：
  - `MAX_FRAMES` 0（全部）；`DEPTH_TOL` 0.10（深度比值 ±10% 记为一致）
  - 只读取本地已有文件；没有 RGB 也能统计投影标签

    python r07_dataset/scripts/check_multiaqua.py --sample <样本目录>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
SAMPLE_DIR = r"E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_full_sample"
OUT_JSON = "outputs/multiaqua_projection_stats.json"
OUT_CSV = "outputs/multiaqua_projection_stats.csv"
# ============================ 可调参数（只改这一段） ============================
MAX_FRAMES = 0
DEPTH_TOL = 0.10
# ==============================================================================

from r07_dataset.io import multiaqua as mq                  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=SAMPLE_DIR)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--csv", default=OUT_CSV)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    ap.add_argument("--depth-tol", type=float, default=DEPTH_TOL)
    args = ap.parse_args()

    sample = args.sample
    cam = mq.load_camera_model(os.path.join(sample, "calibration"))
    frames = mq.list_frames(sample)
    if args.max_frames:
        frames = frames[:args.max_frames]

    rows = []
    total_valid = total_in = 0
    class_total = np.zeros(4, dtype=np.int64)
    depth_total = depth_in = 0
    depth_ratios = []
    for i, frame in enumerate(frames):
        xyz, power = mq.load_lidar(
            os.path.join(sample, "data", "lidar", frame + ".npy"))
        label_img = mq.read_label_image(
            os.path.join(sample, "annotations", frame + ".png"))
        labels_src, uv, depth, valid = mq.project_labels(xyz, label_img, cam)
        labels4 = mq.map_labels_4(labels_src)
        in_image = labels4 >= 0
        cnt = [int((labels4 == c).sum()) for c in range(4)]
        total_valid += len(xyz)
        total_in += int(in_image.sum())
        class_total += np.asarray(cnt)

        depth_inlier = ""
        depth_med = ""
        depth_path = os.path.join(sample, "data", "depth", frame + ".npy")
        if os.path.exists(depth_path) and in_image.any():
            d = np.load(depth_path).astype(np.float64)
            if d.shape == (cam.height, cam.width):
                u = np.floor(uv[in_image, 0]).astype(np.int64)
                v = np.floor(uv[in_image, 1]).astype(np.int64)
                dz = d[v, u]
                lidar_z = depth[in_image]
                ok = np.isfinite(dz) & (dz > 0) & np.isfinite(lidar_z) & (lidar_z > 0)
                if ok.any():
                    ratio = dz[ok] / lidar_z[ok]
                    n_ok = int((np.abs(ratio - 1.0) <= args.depth_tol).sum())
                    depth_total += int(ok.sum())
                    depth_in += n_ok
                    depth_ratios.append(float(np.median(ratio)))
                    depth_inlier = n_ok / int(ok.sum())
                    depth_med = float(np.median(ratio))

        rows.append(dict(frame=frame, n_valid=int(len(xyz)), n_in_image=int(in_image.sum()),
                         n_sky=cnt[0], n_water=cnt[1], n_static=cnt[2], n_dynamic=cnt[3],
                         depth_inlier_ratio=depth_inlier, depth_median_ratio=depth_med))
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(frames)}] {frame}: in_image={int(in_image.sum())}")

    summary = dict(
        sample=sample, camera=dict(width=cam.width, height=cam.height,
                                   fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy),
        n_frames=len(frames), n_valid_points=total_valid, n_in_image=total_in,
        coverage=round(total_in / max(total_valid, 1), 4),
        class_names_4=list(mq.MTA_4CLASS_NAMES),
        class_counts={mq.MTA_4CLASS_NAMES[i]: int(class_total[i]) for i in range(4)},
        class_fraction_in_image={mq.MTA_4CLASS_NAMES[i]:
                                 round(float(class_total[i]) / max(total_in, 1), 4)
                                 for i in range(4)},
        depth_check=dict(n_points=depth_total, n_within_tol=depth_in,
                         inlier_ratio=(depth_in / depth_total) if depth_total else None,
                         median_frame_ratio_median=(float(np.median(depth_ratios))
                                                    if depth_ratios else None),
                         tolerance=args.depth_tol,
                         note="ZED depth (m) / projected LiDAR depth; projected LiDAR points"),
        rows=rows,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== MULTIAQUA 投影标签统计 ===")
    print("帧数", len(frames), "有效 LiDAR 点", total_valid, "落入画面", total_in)
    print("4 类点标签:", summary["class_counts"],
          "占比:", summary["class_fraction_in_image"])
    if depth_total:
        print("深度一致性: within ±%g%% %d/%d = %.1f%%, 帧内中位比值中位数 %.3f"
              % (args.depth_tol * 100, depth_in, depth_total,
                 100.0 * depth_in / depth_total, float(np.median(depth_ratios))))
    print("输出:", args.out, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
