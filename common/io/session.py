"""会话装配：配置 → IMU → 几何/语义处理器 → 帧读取器。

输入：
  - `PipelineCfg`（架次、数据根、去畸变/门限/聚类参数都在里面）
  - 可选 `SemanticNet` 权重、可选"去畸变自检"
输出：
  - `build_geom(cfg)` → `GeomProcessor`
  - `build_processor(cfg, net=None)` → `SemanticProcessor`
  - `open_session(cfg, kind=..., deskew_check=...)` → 处理器（自动决定 deskew 模式）
  - `frame_reader(cfg, max_frames=None, start_s=None)` → `LidarReader`
可调参数：
  - `DESKEW_PROBE_FRAMES` 10（自检用几帧）

四个导出脚本和 `run_purify.py` 以前各自复制这三行
（`ImuSeries(cfg.imu_path()) if os.path.exists(...)` / `GeomProcessor(cfg, imu)` /
`LidarReader(...)`），而"要不要用 IMU 去畸变"这件事只有 `run_purify` 会问自检，
其余入口一律硬开 —— 于是同一帧的水位能差 1.45 m。把装配收在这里，谁要开会话都得走同一条路。
"""

from __future__ import annotations

import os

from common.config import PipelineCfg
from common.io.dataset import ImuSeries, LidarReader
from r01_purification.semantics.geom import GeomProcessor
from r01_purification.semantics.pipeline import SemanticProcessor

# ==== 可调参数 ====
DESKEW_PROBE_FRAMES = 10      # 自检取前几帧比较 raw / 补偿后的水面倾角


def load_imu(cfg: PipelineCfg):
    """有 IMU 文件就返回 `ImuSeries`，没有返回 None（不是所有架次都录了 IMU）。"""
    path = cfg.imu_path()
    return ImuSeries(path) if os.path.exists(path) else None


def resolve_deskew(cfg: PipelineCfg, imu, verbose: bool = True) -> str:
    """跑一次逐会话自检，把结论写回 ``cfg.deskew.mode``，返回该 mode。"""
    if imu is None or not cfg.deskew.enabled:
        return cfg.deskew.mode
    from r01_purification.preprocess.calib import probe_deskew

    info = probe_deskew(cfg, imu, n_frames=DESKEW_PROBE_FRAMES)
    cfg.deskew.mode = info["mode"]
    if verbose:
        print("[deskew] 自检: raw 水面倾角 %.3f° / 补偿后 %.3f° → mode=%s (%s)"
              % (info["tilt_raw"], info["tilt_deskew"], info["mode"], info["note"]))
    return cfg.deskew.mode


def build_geom(cfg: PipelineCfg, imu=None) -> GeomProcessor:
    return GeomProcessor(cfg, imu if imu is not None else load_imu(cfg))


def build_processor(cfg: PipelineCfg, net=None, imu=None) -> SemanticProcessor:
    return SemanticProcessor(cfg, imu if imu is not None else load_imu(cfg), net=net)


def open_session(cfg: PipelineCfg, kind: str = "semantic", net=None,
                 deskew_check: bool = False, verbose: bool = True):
    """按统一口径装配处理器。

    ``kind="geometry"`` 只跑几何（门限/去畸变/先验/聚类），``"semantic"`` 跑完整语义。
    ``deskew_check=True`` 时先做逐会话自检（`run_purify` 一直这么做；导出脚本现在也一样）。
    """
    imu = load_imu(cfg)
    if deskew_check:
        resolve_deskew(cfg, imu, verbose=verbose)
    if kind == "geometry":
        return build_geom(cfg, imu)
    if kind == "semantic":
        return build_processor(cfg, net=net, imu=imu)
    raise ValueError("kind 只能是 'geometry' 或 'semantic'，收到 %r" % (kind,))


def frame_reader(cfg: PipelineCfg, max_frames: int | None = None,
                 start_s: float | None = None) -> LidarReader:
    """按配置打开激光流；``start_s`` 是相对起始秒数（None = 从头）。"""
    t_start = None
    if start_s is not None:
        import pandas as pd

        head = pd.read_csv(cfg.lidar_path(), nrows=1)
        t_start = float(head["timestamp"].iloc[0]) + float(start_s)
    return LidarReader(cfg.lidar_path(), dt=cfg.frame_dt,
                       max_frames=max_frames, t_start=t_start)