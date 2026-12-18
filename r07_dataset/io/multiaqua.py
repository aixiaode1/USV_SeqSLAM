"""MULTIAQUA 公开样本读取与原始标签转移。

输入：
  - MULTIAQUA 解压目录（`calibration/*.yaml`、`annotations/*.png`、
    `data/lidar/*.npy`、`data/zed/*.png`、`data/GPSIMU/*.json`）
  - 相机/雷达标定名（默认 `zed` / `lidar_zed`）
输出：
  - `load_camera_model()` → 工程 `CameraModel`（含 `R_cam_lidar`、`t_cam_lidar`）
  - `project_labels()` → 每个 LiDAR 点的像素标签、uv、深度、有效掩码
  - `map_labels_4()` → 4 类挑战标签：0 sky / 1 water / 2 static / 3 dynamic
  - `list_frames()` → 可用帧名（按名字排序）
可调参数：
  - `FLOOR_PIXEL` 标签查表时 uv 取整方式：True=floor（与官方 viewer 的 int() 一致）
  - 仅支持 distCoeffs 全 0 的 ZED 标定（本样本即如此）；源标签 0 始终忽略

MULTIAQUA 源标签（样本 `annotations/*.png`，uint8 灰度）：
  0=忽略/记录船，1=静态障碍物，2=动态障碍物，3=水面，4=天空
  官方 viewer 的新版映射还列了 5=Water hole / 6=Ignore / 7=Recording boat；
  这些在本样本中未出现，统一按忽略处理。

注意（样本实测）：
  - 82 帧到齐时样本的帧名末 6 位是“帧号”不是毫秒：相邻帧名 +50，
    但 ZED/GPSIMU 时间戳实际相差约 3.3–3.8 s；本模块不把帧名当时钟。
  - 样本只有 4 类像素标签，没有逐点真值；点级标签由像素标签投影得到。
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from r01_purification.vision.imagefeat import CameraModel

# ============================ 可调参数（只改这一段） ============================
FLOOR_PIXEL = True
SYNTHETIC_BIN_FRAC = 0.01   # 首个语义帧之后，点时间放进帧窗内 1% 处，避免浮点边界并帧
# ==============================================================================

MTA_SOURCE_NAMES = {
    0: "ignore/recording_boat", 1: "static_obstacle", 2: "dynamic_obstacle",
    3: "water", 4: "sky", 5: "water_hole", 6: "ignore", 7: "recording_boat",
}
MTA_4CLASS_NAMES = ("sky", "water", "static", "dynamic")

# 源标签 -> 挑战 4 类（0=sky,1=water,2=static,3=dynamic）；-1=忽略
_MTA_TO_4 = np.full(8, -1, dtype=np.int16)
_MTA_TO_4[1] = 2
_MTA_TO_4[2] = 3
_MTA_TO_4[3] = 1
_MTA_TO_4[4] = 0

_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# --------------------------------------------------------------------------- #
# OpenCV YAML 读取（不依赖 cv2.FileStorage / PyYAML，且支持中文路径）
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM_RE.findall(text)]


def read_opencv_matrix(path: str, key: str) -> np.ndarray:
    """读取 ``key: !!opencv-matrix`` 节点；不改变原文件。"""
    text = _read_text(path)
    m = re.search(
        r"(?ms)^%s\s*:\s*!!opencv-matrix\b(.*?)(?=^\S|\Z)" % re.escape(key), text)
    if not m:
        raise KeyError(f"{path} 中没有 opencv-matrix 节点 {key!r}")
    block = m.group(1)
    rows_m = re.search(r"\brows\s*:\s*(\d+)", block)
    cols_m = re.search(r"\bcols\s*:\s*(\d+)", block)
    data_m = re.search(r"\bdata\s*:\s*\[(.*?)\]", block, re.S)
    if not (rows_m and cols_m and data_m):
        raise ValueError(f"{path} 的矩阵 {key!r} 缺少 rows/cols/data")
    rows, cols = int(rows_m.group(1)), int(cols_m.group(1))
    vals = _numbers(data_m.group(1))
    if len(vals) != rows * cols:
        raise ValueError(f"{path} 的矩阵 {key!r} 应为 {rows}x{cols}，实际 {len(vals)} 个数")
    return np.asarray(vals, dtype=np.float64).reshape(rows, cols)


def read_opencv_list(path: str, key: str) -> np.ndarray:
    """读取 ``key: [ ... ]`` 或 ``key: !!opencv-matrix`` 形式的列表。"""
    text = _read_text(path)
    m = re.search(
        r"(?ms)^%s\s*:\s*\[(.*?)\]" % re.escape(key), text)
    if m:
        return np.asarray(_numbers(m.group(1)), dtype=np.float64)
    return read_opencv_matrix(path, key).reshape(-1)


def load_camera_model(calibration_dir: str, camera: str = "zed",
                      lidar_calib: str = "lidar_zed") -> CameraModel:
    """由 MULTIAQUA 标定 YAML 组合出工程相机模型。

    官方 viewer 的投影口径是 ``p_cam = R @ (C @ p_lidar) + T``，因此这里把
    ``R`` 与 ``C`` 合成 ``R_cam_lidar = R @ C``，``t_cam_lidar = T``。
    样本 distCoeffs 全为 0，工程相机模型没有畸变项；非零畸变会直接报错，
    避免静默用错投影。
    """
    cam_path = os.path.join(calibration_dir, camera + ".yaml")
    lidar_path = os.path.join(calibration_dir, lidar_calib + ".yaml")
    size = read_opencv_list(cam_path, "imageSize")
    if len(size) < 2:
        raise ValueError(f"{cam_path} 的 imageSize 不完整: {size}")
    width, height = int(size[0]), int(size[1])
    K = read_opencv_matrix(cam_path, "cameraMatrix")
    try:
        D = read_opencv_matrix(cam_path, "distCoeffs")
    except KeyError:
        D = np.zeros(5)
    if np.abs(D).max() > 1e-12:
        raise NotImplementedError(
            "MULTIAQUA 读取器目前只支持无畸变 ZED 标定；distCoeffs=%s" % D.tolist())
    R = read_opencv_matrix(lidar_path, "R")
    T = read_opencv_matrix(lidar_path, "T").reshape(3)
    try:
        C = read_opencv_matrix(lidar_path, "C")
    except KeyError:
        C = np.eye(3)
    if R.shape != (3, 3) or C.shape != (3, 3):
        raise ValueError("外参 R/C 必须是 3x3")
    R_cam_lidar = R @ C
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    hfov = float(np.degrees(2.0 * np.arctan(width / (2.0 * fx))))
    return CameraModel(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy,
                       R_cam_lidar=R_cam_lidar, t_cam_lidar=T, hfov_deg=hfov)


# --------------------------------------------------------------------------- #
# 文件读取
# --------------------------------------------------------------------------- #
def read_bgr(path: str) -> np.ndarray:
    """读取 BGR 图像；支持中文路径。"""
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"无法解码图像: {path}")
    return img


def read_label_image(path: str) -> np.ndarray:
    """读取单通道标签 PNG；若意外为 3 通道则取第一通道。"""
    import cv2

    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"无法解码标签图: {path}")
    if img.ndim == 3:
        img = img[:, :, 0]
    return img


def load_lidar(path: str) -> tuple[np.ndarray, np.ndarray]:
    """读取 ``(N,4)`` 的 ``(x,y,z,power)``，只保留 xyz 非零的返回。

    与工程 ``LidarReader`` 的过滤口径一致：xyz 任一分量非零即视为有效点。
    返回 ``(xyz[N,3], power[N])``。
    """
    a = np.load(path)
    if a.ndim != 2 or a.shape[1] < 4:
        raise ValueError(f"{path} 应为 (N,4)，实际 {a.shape}")
    xyz = np.asarray(a[:, :3], dtype=np.float64)
    keep = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0)
    return xyz[keep], np.asarray(a[keep, 3], dtype=np.float32)


def list_frames(sample_dir: str, require_rgb: bool = False) -> list[str]:
    """按 ``annotations/*.png`` 列出样本帧名（升序）。"""
    ann_dir = os.path.join(sample_dir, "annotations")
    if not os.path.isdir(ann_dir):
        raise FileNotFoundError(ann_dir)
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(ann_dir)
                   if f.lower().endswith(".png"))
    if require_rgb:
        names = [n for n in names
                 if os.path.exists(os.path.join(sample_dir, "data", "zed", n + ".png"))]
    return names


def synthetic_timestamp(idx: int, frame_dt: float) -> float:
    """给语义重排样本的帧内点时间戳。

    第一帧必须从 0 开始，给 ``LidarReader`` 一个干净的时间原点；
    后续帧放在 ``(idx + SYNTHETIC_BIN_FRAC) * frame_dt``，确保
    ``floor((t - t_origin) / dt) == idx``，不会因 ``idx*0.1`` 的浮点
    表示落到前一个时间窗而把相邻两帧合并。
    """
    if idx == 0:
        return 0.0
    return (float(idx) + SYNTHETIC_BIN_FRAC) * float(frame_dt)


def load_gpsimu(path: str) -> dict:
    """读取一帧 GPSIMU JSON；时间戳优先合成 ``timestamp1 + timestamp2*1e-6``。"""
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    t1 = d.get("timestamp1")
    t2 = d.get("timestamp2", 0.0)
    if t1 is not None:
        d["timestamp"] = float(t1) + float(t2) * 1e-6
    return d


# --------------------------------------------------------------------------- #
# 标签转移
# --------------------------------------------------------------------------- #
def map_labels_4(source_labels: np.ndarray) -> np.ndarray:
    """源标签 0..7 → 4 类（0 sky / 1 water / 2 static / 3 dynamic）；忽略=-1。"""
    src = np.asarray(source_labels, dtype=np.int64)
    out = np.full(src.shape, -1, dtype=np.int16)
    m = (src >= 0) & (src < len(_MTA_TO_4))
    out[m] = _MTA_TO_4[src[m]]
    return out


def project_labels(points_lidar: np.ndarray, label_img: np.ndarray,
                   cam: CameraModel) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把像素标签投影到 LiDAR 点。

    返回 ``(labels, uv, depth, valid)``：``labels`` 为原始源标签（0..7），
    不在画面内或相机背后的点为 -1；``valid`` 是相机视锥/画幅内的掩码。
    """
    label_img = np.asarray(label_img)
    if label_img.ndim != 2:
        if label_img.ndim == 3:
            label_img = label_img[:, :, 0]
        else:
            raise ValueError("label_img 必须是二维灰度图")
    if label_img.shape[:2] != (cam.height, cam.width):
        raise ValueError(
            "标签图尺寸 %s 与相机标定 %dx%d 不一致" %
            (label_img.shape[:2], cam.width, cam.height))
    uv, depth, valid = cam.project(points_lidar)
    labels = np.full(len(uv), -1, dtype=np.int16)
    if np.any(valid):
        if FLOOR_PIXEL:
            u = np.floor(uv[:, 0]).astype(np.int64)
            v = np.floor(uv[:, 1]).astype(np.int64)
        else:
            u = np.rint(uv[:, 0]).astype(np.int64)
            v = np.rint(uv[:, 1]).astype(np.int64)
        lab = label_img[np.clip(v, 0, cam.height - 1),
                        np.clip(u, 0, cam.width - 1)]
        labels[valid] = np.asarray(lab[valid], dtype=np.int16)
    return labels, uv, depth, valid


def label_pointcloud(sample_dir: str, frame: str, cam: CameraModel | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取帧的 LiDAR 与标注，返回 ``(xyz, power, source_labels)``。"""
    if cam is None:
        cam = load_camera_model(os.path.join(sample_dir, "calibration"))
    xyz, power = load_lidar(os.path.join(sample_dir, "data", "lidar", frame + ".npy"))
    label_img = read_label_image(os.path.join(sample_dir, "annotations", frame + ".png"))
    labels, _uv, _depth, _valid = project_labels(xyz, label_img, cam)
    return xyz, power, labels


__all__ = [
    "MTA_SOURCE_NAMES", "MTA_4CLASS_NAMES", "read_opencv_matrix",
    "read_opencv_list", "load_camera_model", "read_bgr", "read_label_image",
    "load_lidar", "list_frames", "load_gpsimu", "synthetic_timestamp",
    "map_labels_4", "project_labels", "label_pointcloud",
]
