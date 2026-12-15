"""相机模型与 16 维图像特征；无标定时用点云渲染伪图像（`render` 模式）。

输入：
  - BGR 图像（真图或伪图）；或 `(N,3)` 点云 + 相机模型
输出：
  - `image_feature_map()` 返回 `grid` 格的 16 维特征 + `IMG_FEAT_NAMES`
  - `render_pseudo_image()` 返回伪图像；`CameraModel.project()` 返回像素坐标/深度
可调参数：
  - `CameraModel`：`width` 1920、`height` 1080、`fx=fy=1200`、`cx=960`、`cy=540`、`hfov_deg` 70
  - `grid` (12, 8)（图像特征网格）
  - 外参 `R_cam_lidar`/`t_cam_lidar` 默认 None（无标定）

真实视频与雷达既不同源也不同钟：视频是 1920x1080 / 15 fps、文件名带 2023-12-06 的
UTC 时间；雷达时间戳是设备 ns 钟（1794xxxxxx），二者需要**外参 + 时差**两项标定。
所以这里给了三条路：

1. ``mode='video'``：读 mp4 + 外参 json + 时差偏移，做真正的跨模态融合；
2. ``mode='render'``：用点云本身渲染一张"虚拟图像"（深度+反射率灰度图），
   走**同一条**图像特征/投影/池化代码路径 —— 用于没有标定时验证融合链路；
3. ``mode='off'``：图像分支置零，纯几何消融。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

IMG_FEAT_NAMES = [
    "b_mean", "g_mean", "r_mean", "b_std", "g_std", "r_std",
    "sat_mean", "sat_std", "gray_mean", "gray_std", "grad_mean", "grad_p90",
    "green_excess", "u_norm", "v_norm", "water_like",
]

@dataclass
class CameraModel:
    """针孔相机。``T_cam_lidar``：x 前/y 左/z 上的雷达系 -> x 右/y 下/z 前的相机系。"""

    width: int = 1920
    height: int = 1080
    fx: float = 1200.0
    fy: float = 1200.0
    cx: float = 960.0
    cy: float = 540.0
    R_cam_lidar: np.ndarray = None
    t_cam_lidar: np.ndarray = None
    hfov_deg: float = 70.0

    def __post_init__(self):
        if self.R_cam_lidar is None:
            # 标准"x 前"雷达系到相机系
            self.R_cam_lidar = np.array([[0.0, -1.0, 0.0],
                                         [0.0, 0.0, -1.0],
                                         [1.0, 0.0, 0.0]])
        if self.t_cam_lidar is None:
            self.t_cam_lidar = np.zeros(3)
        self.R_cam_lidar = np.asarray(self.R_cam_lidar, dtype=np.float64)
        self.t_cam_lidar = np.asarray(self.t_cam_lidar, dtype=np.float64)

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 70.0) -> "CameraModel":
        fx = width / (2.0 * np.tan(np.radians(hfov_deg) / 2.0))
        return cls(width=width, height=height, fx=fx, fy=fx,
                   cx=width / 2.0, cy=height / 2.0, hfov_deg=hfov_deg)

    @classmethod
    def from_json(cls, path: str) -> "CameraModel":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(**{k: (np.asarray(v, dtype=np.float64) if k in ("R_cam_lidar", "t_cam_lidar") else v)
                      for k, v in d.items()})

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        d = dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy,
                 cx=self.cx, cy=self.cy, hfov_deg=self.hfov_deg,
                 R_cam_lidar=self.R_cam_lidar.tolist(),
                 t_cam_lidar=self.t_cam_lidar.tolist())
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)

    def project(self, points_lidar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 ``(uv[N,2], depth[N], valid[N])``；valid 含视锥与画面范围判定。"""
        p = np.asarray(points_lidar, dtype=np.float64).reshape(-1, 3)
        pc = p @ self.R_cam_lidar.T + self.t_cam_lidar
        z = pc[:, 2]
        valid = z > 0.2
        uv = np.zeros((len(p), 2))
        zz = np.where(valid, z, 1.0)
        uv[:, 0] = self.fx * pc[:, 0] / zz + self.cx
        uv[:, 1] = self.fy * pc[:, 1] / zz + self.cy
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
        return uv, z, valid

# --------------------------------------------------------------------------- #
def _sobel(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    gy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    return gx, gy

def image_feature_map(bgr: np.ndarray, grid: tuple[int, int] = (12, 8)) -> dict:
    """把图像压成 ``grid`` 个单元格的特征图（不依赖任何深度模型，纯可解释图像统计）。

    这些量对水面/植被是有判别力的：
    - 水面：低梯度（镜面平滑）、高饱和偏青、位于画面下半部；
    - 植被：高梯度、绿色分量占优、纹理方差大；
    - 构筑物：垂直线结构、低饱和、中等亮度。
    """
    if bgr is None:
        return dict(feat=np.zeros((grid[0] * grid[1], len(IMG_FEAT_NAMES))), cell_uv=np.zeros((grid[0] * grid[1], 2)))
    img = np.asarray(bgr[:, :, ::-1], dtype=np.float64) / 255.0   # BGR -> RGB
    h, w = img.shape[:2]
    gh, gw = grid[1], grid[0]
    ys = np.linspace(0, h, gh + 1).astype(np.int64)
    xs = np.linspace(0, w, gw + 1).astype(np.int64)
    gray = img @ np.array([0.299, 0.587, 0.114])
    gx, gy = _sobel(gray)
    grad = np.hypot(gx, gy)
    mx = img.max(2)
    mn = img.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    green_excess = img[:, :, 1] - 0.5 * (img[:, :, 0] + img[:, :, 2])

    feats = np.zeros((gh * gw, len(IMG_FEAT_NAMES)))
    centers = np.zeros((gh * gw, 2))
    k = 0
    for i in range(gh):
        for j in range(gw):
            sl = (slice(ys[i], max(ys[i + 1], ys[i] + 1)), slice(xs[j], max(xs[j + 1], xs[j] + 1)))
            blk = img[sl]
            g = gray[sl]
            gr = grad[sl]
            s = sat[sl]
            ge = green_excess[sl]
            water_like = float(((s > 0.25) & (gr < 0.08) & (g < 0.55)).mean())
            feats[k] = [
                blk[:, :, 2].mean(), blk[:, :, 1].mean(), blk[:, :, 0].mean(),
                blk[:, :, 2].std(), blk[:, :, 1].std(), blk[:, :, 0].std(),
                s.mean(), s.std(), g.mean(), g.std(),
                gr.mean(), np.percentile(gr, 90),
                ge.mean(), (j + 0.5) / gw, (i + 0.5) / gh, water_like,
            ]
            centers[k] = ((j + 0.5) / gw, (i + 0.5) / gh)
            k += 1
    return dict(feat=feats, cell_uv=centers)

def pool_image_features(uv: np.ndarray, valid: np.ndarray, cam: CameraModel,
                        img: dict, grid: tuple[int, int] = (12, 8)) -> np.ndarray:
    """把落在画面里的点按单元格取均值，得到该节点的图像特征（未覆盖 -> 全 0）。"""
    n_cells = grid[0] * grid[1]
    d = img["feat"].shape[1]
    out = np.zeros(d)
    cover = np.zeros(n_cells, dtype=bool)
    if uv is None or len(uv) == 0:
        return out
    sel = valid
    if not np.any(sel):
        return out
    u = uv[sel, 0] / cam.width
    v = uv[sel, 1] / cam.height
    cj = np.clip((u * grid[0]).astype(np.int64), 0, grid[0] - 1)
    ci = np.clip((v * grid[1]).astype(np.int64), 0, grid[1] - 1)
    cell = ci * grid[0] + cj
    cover[cell] = True
    out = img["feat"][cell].mean(0)
    return out

# --------------------------------------------------------------------------- #
def render_pseudo_image(xyz: np.ndarray, reflect: np.ndarray, cam: CameraModel,
                        size: tuple[int, int] = (240, 135)) -> np.ndarray:
    """用点云渲染"虚拟相机"图像（BGR uint8）：色调=深度，亮度=反射率，画出稀疏结构。

    不是真图像，但它保留了图像分支真正用得上的两样东西——深度不连续形成的边缘、
    以及反射率纹理，因此在没有标定的情况下能验证"投影→池化→跨模态注意力"整条链路。
    """
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.float64)
    mask = np.zeros((h, w), dtype=bool)
    cam2 = CameraModel(width=w, height=h, fx=w / (2 * np.tan(np.radians(cam.hfov_deg) / 2)),
                       fy=w / (2 * np.tan(np.radians(cam.hfov_deg) / 2)),
                       cx=w / 2, cy=h / 2, R_cam_lidar=cam.R_cam_lidar,
                       t_cam_lidar=cam.t_cam_lidar, hfov_deg=cam.hfov_deg)
    uv, depth, valid = cam2.project(xyz)
    if not np.any(valid):
        return (img * 255).astype(np.uint8)
    ui = np.clip(uv[:, 0].astype(np.int64), 0, w - 1)
    vi = np.clip(uv[:, 1].astype(np.int64), 0, h - 1)
    dmask = np.where(valid, depth, 0.0)
    # 远处先写、近处后写，形成正确遮挡
    order = np.argsort(-np.where(valid, depth, -1))
    dn = np.clip(np.where(valid, depth, 0) / 60.0, 0, 1)
    rf = np.clip(reflect, 0, 1)
    img[vi[order], ui[order], 0] = dn[order] * 0.6                 # B: 深度
    img[vi[order], ui[order], 1] = rf[order]                       # G: 反射率
    img[vi[order], ui[order], 2] = (1.0 - dn[order]) * 0.8         # R: 近亮远暗
    mask[vi[order], ui[order]] = True
    img[~mask] = 0.0
    return np.clip(img * 255, 0, 255).astype(np.uint8)