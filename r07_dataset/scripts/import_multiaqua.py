"""把 MULTIAQUA 样本帧转成工程数据布局（LIDAR CSV + mp4 + 相机 JSON + 标签拷贝）。

输入：
  - `--sample` MULTIAQUA 解压目录（calibration/annotations/data）
  - `--frames` 可选逗号分隔帧名；缺省用“标注+LiDAR+ZED 都齐全”的全部帧
输出：
  - `<out>/LIDAR/<dataset>_radar.csv`（工程 15 列，只含有效 LiDAR 点）
  - `<out>/videoi/<dataset>.mp4`（与 LIDAR 帧一一对应，fps=1/frame-dt）
  - `<out>/calibration/<dataset>_camera.json`（可直接给 run_purify --extrinsics）
  - `<out>/images/`、`annotations/`、`point_labels/`（原图/像素标签/逐点 4 类标签）
  - `<out>/frames.csv`、`summary.json`
可调参数：
  - `FRAME_DT` 0.1 s（样本不是连续帧：段内 GPSIMU 相邻约 3.31–5.83 s，中位 3.38 s，
    3 个跨段跳变 73.4–114.38 s；这里只对语义实验做等间隔重排，
    不可用于真实时间同步/IMU 验证）
  - `MAX_FRAMES` 0（不限）；`STRIDE` 1；`SKIP_VIDEO` False

    python r07_dataset/scripts/import_multiaqua.py --sample <样本目录> --out <输出根目录> \
        --dataset adr1_11 --frames adr1_11_001800,adr1_11_003900,adr1_11_008500

标签口径：
  - `point_labels/<frame>.npy` 与 CSV 中该帧点云行一一对应，值域
    `-1, 0, 1, 2, 3`；`-1`=忽略/记录船/画面外，0=sky，1=water，2=static，3=dynamic。
  - CSV 的 `label/instance` 列留空，避免与工程自己的 7 类规则标签混淆。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
SAMPLE_DIR = r"E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_full_sample"
OUT_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready"
DATASET = "adr1_11"
# ============================ 可调参数（只改这一段） ============================
FRAME_DT = 0.1
MAX_FRAMES = 0
STRIDE = 1
SKIP_VIDEO = False
# ==============================================================================

from r07_dataset.io import multiaqua as mq                  # noqa: E402
from common.io.dataset import LIDAR_COLUMNS            # noqa: E402


def _open_writer(path: str, fps: float, size: tuple[int, int]):
    """OpenCV 在 Windows 上对中文路径的 VideoWriter 不稳，先写 ASCII 临时文件。"""
    import cv2

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="mta_vid_", suffix=".mp4")
    os.close(fd)
    os.remove(tmp)
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError("无法创建 mp4 写入器（codec=mp4v）")
    return writer, tmp


def _finish_writer(writer, tmp: str, dst: str) -> None:
    writer.release()
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.move(tmp, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=SAMPLE_DIR)
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", default="", help="逗号分隔帧名；空=所有三传感器齐全的帧")
    ap.add_argument("--frame-dt", type=float, default=FRAME_DT)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    sample = args.sample
    out = args.out
    if not os.path.isdir(sample):
        raise FileNotFoundError(sample)
    all_frames = mq.list_frames(sample)
    complete = [f for f in all_frames
                if os.path.exists(os.path.join(sample, "data", "zed", f + ".png"))
                and os.path.exists(os.path.join(sample, "data", "lidar", f + ".npy"))]
    if args.frames:
        frames = [x.strip() for x in args.frames.split(",") if x.strip()]
        missing = [f for f in frames if f not in set(complete)]
        if missing:
            raise ValueError("以下帧缺少 ZED/LiDAR/标注: %s" % missing)
    else:
        frames = complete
    if args.stride > 1:
        frames = frames[::args.stride]
    if args.max_frames:
        frames = frames[:args.max_frames]
    if not frames:
        raise RuntimeError("没有可转换的帧（需要 labels+LiDAR+ZED 齐全）")

    cam = mq.load_camera_model(os.path.join(sample, "calibration"))
    cam_path = os.path.join(out, "calibration", args.dataset + "_camera.json")
    cam.save(cam_path)
    for sub in ("LIDAR", "videoi", "images", "annotations", "point_labels"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    fps = 1.0 / float(args.frame_dt)
    writer = tmp_video = None
    if not args.skip_video:
        writer, tmp_video = _open_writer(
            os.path.join(out, "videoi", args.dataset + ".mp4"), fps,
            (cam.width, cam.height))

    rows = []
    csv_parts = []
    for idx, frame in enumerate(frames):
        xyz, power = mq.load_lidar(
            os.path.join(sample, "data", "lidar", frame + ".npy"))
        label_img = mq.read_label_image(
            os.path.join(sample, "annotations", frame + ".png"))
        labels_src, uv, _depth, valid = mq.project_labels(xyz, label_img, cam)
        labels4 = mq.map_labels_4(labels_src)

        image_bgr = mq.read_bgr(os.path.join(sample, "data", "zed", frame + ".png"))
        if image_bgr.shape[:2] != (cam.height, cam.width):
            raise ValueError("%s 图像尺寸 %s 与标定 %dx%d 不一致" %
                             (frame, image_bgr.shape[:2], cam.width, cam.height))
        if writer is not None:
            writer.write(image_bgr)

        # 原图/标签图/逐点标签与视频一一对应
        shutil.copyfile(os.path.join(sample, "data", "zed", frame + ".png"),
                        os.path.join(out, "images", frame + ".png"))
        shutil.copyfile(os.path.join(sample, "annotations", frame + ".png"),
                        os.path.join(out, "annotations", frame + ".png"))
        np.save(os.path.join(out, "point_labels", frame + ".npy"), labels4)

        n = len(xyz)
        t = np.full(n, mq.synthetic_timestamp(idx, args.frame_dt), dtype=np.float64)
        rng = np.linalg.norm(xyz, axis=1)
        az = np.arctan2(xyz[:, 1], xyz[:, 0])
        el = np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1]))
        uu = np.where(valid, uv[:, 0], -1.0)
        vv = np.where(valid, uv[:, 1], -1.0)
        part = pd.DataFrame({
            "timestamp": t, "range": rng, "doppler": np.zeros(n),
            "azimuth": az, "elevation": el, "power": power,
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "comp_height": np.zeros(n), "comp_velocity": np.zeros(n),
            "u": uu, "v": vv, "label": np.nan, "instance": np.nan,
        })
        csv_parts.append(part[LIDAR_COLUMNS])

        cnt = {c: int((labels4 == c).sum()) for c in range(4)}
        rows.append(dict(
            idx=idx, frame=frame, timestamp=round(idx * args.frame_dt, 6),
            image=os.path.join("images", frame + ".png"),
            annotation=os.path.join("annotations", frame + ".png"),
            point_labels=os.path.join("point_labels", frame + ".npy"),
            n_points=int(n), n_in_image=int((labels4 >= 0).sum()),
            n_sky=cnt[0], n_water=cnt[1], n_static=cnt[2], n_dynamic=cnt[3],
        ))
        if (idx + 1) % 10 == 0 or idx + 1 == len(frames):
            print(f"  [{idx+1}/{len(frames)}] {frame}: {n} points, "
                  f"{int((labels4 >= 0).sum())} labelled")

    if writer is not None:
        video_path = os.path.join(out, "videoi", args.dataset + ".mp4")
        _finish_writer(writer, tmp_video, video_path)
    else:
        video_path = ""

    lidar_csv = os.path.join(out, "LIDAR", args.dataset + "_radar.csv")
    pd.concat(csv_parts, ignore_index=True).to_csv(lidar_csv, index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "frames.csv"), index=False)

    summary = dict(
        source=sample, dataset=args.dataset, n_frames=len(frames),
        frame_dt=args.frame_dt, fps=fps, frames=frames,
        lidar_csv=lidar_csv, video=video_path, camera_json=cam_path,
        timestamp_policy=("synthetic sequential: first frame 0, later points at "
                          "(i + 0.01)*frame_dt so LiDAR binning stays one frame per "
                          "sample; source frames are not consecutive (intra-segment "
                          "GPSIMU gap 3.31-5.83 s, median 3.38 s; 3 cross-segment "
                          "gaps 73.4-114.38 s; 82-frame span 546.34 s)"),
        label_mapping={"source": {0: "ignore", 1: "static_obstacle",
                                  2: "dynamic_obstacle", 3: "water", 4: "sky"},
                       "point_labels": {"-1": "ignore/outside",
                                        "0": "sky", "1": "water",
                                        "2": "static", "3": "dynamic"}},
        camera_model=dict(width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy,
                          cx=cam.cx, cy=cam.cy, hfov_deg=cam.hfov_deg),
    )
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("输出:")
    print("  LiDAR:", lidar_csv)
    print("  视频 :", video_path or "(跳过)")
    print("  相机 :", cam_path)
    print("  帧表 :", os.path.join(out, "frames.csv"))
    print("  汇总 :", os.path.join(out, "summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
