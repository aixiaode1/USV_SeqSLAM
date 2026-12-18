"""统一配置（dataclass + 可选 JSON 覆盖）。优先级：命令行 > JSON > 这里的默认值。

输入：
  - `config/default.json`（可选，`PipelineCfg.from_json` 读）
输出：
  - `config_used.json`（`cfg.save`，每次运行的完整配置快照）
可调参数：
  - `data_root` 默认 `E:/pycharm project/pacp——csv/数据处理/raw_data`
  - `dataset` 默认 7777；`frame_dt` 0.1 s；`max_frames`/`t_start`/`t_end` 默认 None（不截断）
  - `outputs` 默认 `outputs`；`seed` 7
  - 子配置 `gate`/`deskew`/`cluster`/`prior`/`semantics`/`vision` 见 README §0.3
  - 派生路径：`lidar_path()` = `<data_root>/LIDAR/<dataset>_radar.csv`，
    `imu_path()` = `<data_root>/IMU/<dataset>_imu.csv`
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict, fields

@dataclass
class GateCfg:
    r_min: float = 1.2
    r_max: float = 70.0
    elev_min_deg: float = -7.0
    elev_max_deg: float = 52.0
    water_band: float = 1.0
    below_band: float = 1.0
    water_z: float | None = None      # None = 自适应估计

@dataclass
class DeskewCfg:
    enabled: bool = True
    mode: str = "world"              # world=重力对齐（建图/语义）；body=压到帧末船体系
    time_offset: float = 0.0         # IMU 与激光的时延（用 r01_purification/scripts/sync_imu.py 标定）
    dt: float = 0.0005
    velocity_body: tuple[float, float, float] = (1.2, 0.0, 0.0)

@dataclass
class ClusterCfg:
    cell: float = 0.8
    eps: float = 1.2
    min_samples: int = 8
    min_points: int = 12

@dataclass
class PriorCfg:
    k_normal: int = 10
    normal_res: float = 1.2

@dataclass
class SemanticsCfg:
    cell: float = 1.0                # 超体素边长（米），也是语义图节点粒度
    k_point: int = 8                 # 点级图近邻数                 # 点级图近邻数
    max_points_per_cluster: int = 96
    d_clip: int = 16                 # CPGNN 每簇几何嵌入维度
    d_img: int = 16                  # 图像特征维度
    d_node: int = 32                 # 融合节点维度
    gat_heads: int = 4
    k_node: int = 6                  # 簇级图近邻数
    n_classes: int = 7               # 0=其他/保留, 1..6 = 六类
    label_smoothing: float = 0.05
    weights_path: str = "outputs/semantics_weights.npz"

@dataclass
class VisionCfg:
    mode: str = "render"             # render | video | off
    video: str = ""                  # mp4 路径
    video_offset_s: float | None = None
    grid: tuple[int, int] = (12, 8)
    extrinsics: str = ""             # 相机-雷达外参 json
    sync_window_s: float = 60.0

@dataclass
class PipelineCfg:
    data_root: str = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
    dataset: str = "7777"
    frame_dt: float = 0.1
    max_frames: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    outputs: str = "outputs"
    gate: GateCfg = field(default_factory=GateCfg)
    deskew: DeskewCfg = field(default_factory=DeskewCfg)
    cluster: ClusterCfg = field(default_factory=ClusterCfg)
    prior: PriorCfg = field(default_factory=PriorCfg)
    semantics: SemanticsCfg = field(default_factory=SemanticsCfg)
    vision: VisionCfg = field(default_factory=VisionCfg)
    seed: int = 7

    # ------------------------------------------------------------------ #
    def lidar_path(self) -> str:
        return os.path.join(self.data_root, "LIDAR", f"{self.dataset}_radar.csv")

    def imu_path(self) -> str:
        return os.path.join(self.data_root, "IMU", f"{self.dataset}_imu.csv")

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "PipelineCfg":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "PipelineCfg":
        def fill(dc, d):
            names = {f.name for f in fields(dc)}
            kwargs = {}
            for k, v in d.items():
                if k not in names:
                    continue
                cur = getattr(dc, k, None)
                if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                    kwargs[k] = fill(type(cur), v)
                elif isinstance(v, list) and isinstance(cur, tuple):
                    kwargs[k] = tuple(v)
                else:
                    kwargs[k] = v
            return dc(**kwargs)

        return fill(cls, data)