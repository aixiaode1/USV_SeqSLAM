# -*- coding: utf-8 -*-
"""快速预览 MULTIAQUA 样本：RGB + LiDAR 投影 + 标注。

输入：
    `--sample` 解压后的 MULTIAQUA 样本目录（含 data/zed、data/lidar、annotations、calibration）
    `--frame` 帧名（不带扩展名），如 adr1_11_000800
    `--out` 输出预览图目录（默认 outputs/multiaqua_preview）
输出：
    `<out>/<frame>_labels.png` 标注叠加图
    `<out>/<frame>_lidar.png` LiDAR 投影叠加图（按深度着色）
    `<out>/<frame>_projection.json` 投影/标签统计
可调参数：
    `ALPHA` 标注叠加透明度；`RADIUS` 投影点半径；`MAX_DEPTH` 深度着色上限
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 可调参数（只改这一段） ============================
ALPHA = 0.45
RADIUS = 3
MAX_DEPTH = 80.0
COLORS = {1: (0.0, 0.7, 0.0), 2: (1.0, 0.5, 0.0),
          3: (0.0, 0.0, 1.0), 4: (1.0, 1.0, 0.0)}  # RGB: static 绿, dynamic 橙, water 蓝, sky 黄
# ==============================================================================


def read_yaml(name: str, calib_dir: str):
    """OpenCV FileStorage 不支持含中文的路径；复制到 ASCII 临时目录再读。"""
    fd, tmp = tempfile.mkstemp(prefix="mta_cal_", suffix=".yaml")
    os.close(fd)
    try:
        shutil.copyfile(os.path.join(calib_dir, name + ".yaml"), tmp)
        return cv2.FileStorage(tmp, cv2.FILE_STORAGE_READ)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def load_calib(sample: str):
    cal = os.path.join(sample, "calibration")
    fs = read_yaml("zed", cal)
    sz = fs.getNode("imageSize")
    if sz.isSeq():
        w, h = int(sz.at(0).real()), int(sz.at(1).real())
    else:
        m = sz.mat()
        h, w = int(m[0, 0]), int(m[1, 0])
    M = fs.getNode("cameraMatrix").mat()
    D = fs.getNode("distCoeffs").mat()
    fs.release()
    fs = read_yaml("lidar_zed", cal)
    R = fs.getNode("R").mat()
    T = fs.getNode("T").mat()
    C = fs.getNode("C").mat()
    fs.release()
    return w, h, M, D, R, T, C


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", default="outputs/multiaqua_preview")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sample = args.sample
    frame = args.frame

    w, h, M, D, R, T, C = load_calib(sample)
    bgr = cv2.cvtColor(np.array(Image.open(
        os.path.join(sample, "data", "zed", frame + ".png")).convert("RGB")), cv2.COLOR_RGB2BGR)
    label = np.array(Image.open(os.path.join(sample, "annotations", frame + ".png")))
    lidar = np.load(os.path.join(sample, "data", "lidar", frame + ".npy"))
    xyz = lidar[:, :3].astype(np.float64)
    keep = np.abs(xyz).sum(1) > 0
    xyz = xyz[keep]
    power = lidar[keep, 3]

    # 官方投影口径：先 C 换系，再 R,T 投影到 ZED 光学系
    pc = xyz @ C.T
    pts, _ = cv2.projectPoints(pc, R, T, M, D)
    uv = pts[:, 0, :]
    depth = (pc @ R.T + T.reshape(3, 1).T)[:, 2]
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
              & (depth > 0.2))

    # 标注叠加
    lab_rgb = np.zeros((label.shape[0], label.shape[1], 3), np.float32)
    for k, rgb in COLORS.items():
        lab_rgb[label == k] = rgb
    img_f = bgr.astype(np.float32) / 255.0
    m = np.isin(label, list(COLORS))
    overlay = img_f.copy()
    overlay[m] = (1 - ALPHA) * img_f[m] + ALPHA * lab_rgb[m]
    Image.fromarray(cv2.cvtColor((np.clip(overlay, 0, 1) * 255).astype(np.uint8),
                                 cv2.COLOR_BGR2RGB)).save(
        os.path.join(args.out, frame + "_labels.png"))

    # LiDAR 投影叠加
    vis = bgr.copy()
    order = np.argsort(-np.where(inside, depth, -1))
    for i in order:
        if not inside[i]:
            continue
        u, v = int(round(uv[i, 0])), int(round(uv[i, 1]))
        val = np.clip(depth[i] / MAX_DEPTH, 0, 1)
        col = cv2.applyColorMap(np.array([[int(val * 255)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
        cv2.circle(vis, (u, v), RADIUS, tuple(int(c) for c in col), -1)
    Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)).save(
        os.path.join(args.out, frame + "_lidar.png"))

    # 点级标签：落在同一像素的标注（0 视为忽略）
    ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
    vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
    labs = np.where(inside, label[vi, ui], 0)
    vals, cnt = np.unique(labs, return_counts=True)
    stats = dict(frame=frame, image_size=[w, h], lidar_valid=int(keep.sum()),
                 projected_inside=int(inside.sum()),
                 label_pixels={int(v): int(c) for v, c in zip(vals, cnt)},
                 lidar_power=dict(min=float(power.min()), max=float(power.max()),
                                  mean=float(power.mean())),
                 camera_M=M.tolist(), extrinsics_RC=(R @ C).tolist(),
                 extrinsics_T=T.reshape(-1).tolist())
    with open(os.path.join(args.out, frame + "_projection.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in stats.items()
                      if k not in ("camera_M", "extrinsics_RC")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
