"""采集界面用的可视化件：最新帧缓冲、点云俯视图、视频帧转图片。

输入：
  - 点云数组 (N,3)、视频帧 BGR ndarray
输出：
  - PIL.Image（供 Tkinter 显示）与统计用的 Latest 缓冲
可调参数：
  - `BEV_RANGE_M = 40`（俯视图半幅宽）、`BEV_PX = 380`（画布边长）
  - `VIDEO_SIZE = (480, 270)`、`Latest` 只保留最后一帧（不排队，防内存涨）

设计取舍：不引入 matplotlib（启动慢、占内存），点云用 numpy 直接栅格化成图，
1 个 40 m × 40 m / 380 px 的俯视图单帧约 3 ms，够 5 Hz 刷新。
"""

from __future__ import annotations

import os
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BEV_RANGE_M = 40.0
BEV_PX = 380
VIDEO_SIZE = (480, 270)

# 高度着色（低→高）：深蓝 → 青 → 绿 → 黄 → 红
_STOPS = np.array([
    [0.00, 20, 40, 120],
    [0.25, 20, 160, 190],
    [0.50, 60, 200, 120],
    [0.75, 240, 200, 60],
    [1.00, 230, 70, 60],
], dtype=np.float32)

_FONT_CACHE = {}
_FONT_NAMES = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc",
               "msjh.ttc", "arial.ttf")


def _ui_font(size: int = 12):
    """返回能显示中文的字体。

    Pillow 8.x 的默认位图字体只支持 Latin-1，直接画「俯视图」会抛
    UnicodeEncodeError（Win7 绿色包用的就是 Pillow 8.4）。这里优先用
    Windows 自带的中文字体，找不到再退回默认字体。
    """
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    for name in _FONT_NAMES:
        path = os.path.join(windir, "Fonts", name)
        if not os.path.isfile(path):
            continue
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = font
            return font
        except (OSError, ValueError):
            continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


class Latest:
    """线程安全的一格缓冲：写端覆盖，读端取最新，永不阻塞采集线程。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._item = None
        self.n = 0

    def set(self, item):
        with self._lock:
            self._item = item
            self.n += 1

    def get(self):
        with self._lock:
            return self._item


def _colorize(z: np.ndarray, zmin: float, zmax: float) -> np.ndarray:
    t = np.clip((z - zmin) / max(zmax - zmin, 1e-6), 0, 1)
    rgb = np.empty((len(z), 3), np.float32)
    for c in range(3):
        rgb[:, c] = np.interp(t, _STOPS[:, 0], _STOPS[:, c])
    return rgb.astype(np.uint8)


def auto_range(xyz: np.ndarray, lo: float = 8.0, hi: float = BEV_RANGE_M) -> float:
    """按点数分布自动定视野：98% 的点落在画内，再夹到 [lo, hi] 米。"""
    if xyz is None or len(xyz) == 0:
        return hi
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    return float(np.clip(np.percentile(r, 98) * 1.1, lo, hi))


def render_bev(xyz: np.ndarray, size: int = BEV_PX, rng: float | None = None,
               title: str = "") -> Image.Image:
    """俯视图：x 向右、y 向上，颜色=高度。`rng=None` 时按点数分布自动定视野。"""
    rng = auto_range(xyz) if rng is None else float(rng)
    img = Image.new("RGB", (size, size), (18, 22, 30))
    dr = ImageDraw.Draw(img)
    scale = size / (2 * rng)

    def to_px(x, y):
        return (int((x + rng) * scale), int((rng - y) * scale))

    # 网格随视野自适应：10 m 以内用 5 m 格
    step = 5.0 if rng <= 15 else 10.0
    for g in np.arange(-np.floor(rng / step) * step, rng, step):
        dr.line([to_px(g, -rng), to_px(g, rng)], fill=(38, 46, 58))
        dr.line([to_px(-rng, g), to_px(rng, g)], fill=(38, 46, 58))
    for r in (step, 2 * step, 3 * step):
        if r < rng:
            cx, cy = to_px(0, 0)
            dr.ellipse([cx - r * scale, cy - r * scale, cx + r * scale, cy + r * scale],
                       outline=(55, 66, 82))

    if xyz is None or len(xyz) == 0:
        dr.text((size // 2 - 40, size // 2), "等待点云…",
                fill=(140, 150, 165), font=_ui_font(14))
    else:
        m = (np.abs(xyz[:, 0]) < rng) & (np.abs(xyz[:, 1]) < rng)
        p = xyz[m]
        if len(p) > 60000:                              # 上限保护，保持刷新率
            p = p[np.random.default_rng(0).choice(len(p), 60000, replace=False)]
        if len(p):
            r = p[:, 2] - np.percentile(p[:, 2], 2)
            rgb = _colorize(r, 0.2, 6.0)
            px = ((p[:, 0] + rng) * scale).astype(np.int32)
            py = ((rng - p[:, 1]) * scale).astype(np.int32)
            arr = np.asarray(img).copy()
            for dy in (-1, 0, 1):                       # 2×2 邻域补点，细结构才看得见
                for dx in (-1, 0, 1):
                    qx = np.clip(px + dx, 0, size - 1)
                    qy = np.clip(py + dy, 0, size - 1)
                    arr[qy, qx] = rgb
            img = Image.fromarray(arr)
            dr = ImageDraw.Draw(img)

    # 自船位置（中心三角）
    cx, cy = to_px(0, 0)
    dr.polygon([(cx, cy - 9), (cx - 6, cy + 7), (cx + 6, cy + 7)], fill=(255, 255, 255))
    dr.text((8, 8), title or f"俯视图 {rng*2:.0f} m（颜色=高度）",
            fill=(170, 180, 195), font=_ui_font(12))
    return img


def render_video(frame_bgr: np.ndarray, size=VIDEO_SIZE) -> Image.Image:
    """BGR → RGB → 缩放。没有帧时给一张占位图。"""
    if frame_bgr is None:
        img = Image.new("RGB", size, (18, 22, 30))
        ImageDraw.Draw(img).text((size[0] // 2 - 40, size[1] // 2), "等待视频…",
                                 fill=(140, 150, 165), font=_ui_font(14))
        return img
    import cv2
    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


def blank_panel(size=VIDEO_SIZE, text: str = "") -> Image.Image:
    img = Image.new("RGB", size, (18, 22, 30))
    if text:
        ImageDraw.Draw(img).text((10, 10), text, fill=(150, 160, 175),
                                 font=_ui_font(12))
    return img