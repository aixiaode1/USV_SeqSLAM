"""采集数据路选择：点云(lidar)、相机(camera)、GNSS、IMU。

四路可以全选（一起采集），也可以只选一路或任意组合（分开采集）。
配置文件里用 `"streams": {"lidar": true, "camera": false, ...}`；
命令行用 `--streams lidar,camera` 或 `--no-camera` 等。
旧配置没有 streams 时，沿用旧字段 `imu` 的值，其余默认全开。
"""

from __future__ import annotations

import re

STREAM_KEYS = ("lidar", "camera", "gnss", "imu")
STREAM_LABELS = {"lidar": "点云", "camera": "相机", "gnss": "GNSS", "imu": "IMU"}

_ALIASES = {
    "lidar": "lidar", "pointcloud": "lidar", "points": "lidar", "点云": "lidar",
    "雷达": "lidar", "激光雷达": "lidar",
    "camera": "camera", "video": "camera", "相机": "camera", "视频": "camera",
    "摄像头": "camera",
    "gnss": "gnss", "gps": "gnss", "卫星": "gnss", "定位": "gnss",
    "imu": "imu", "惯导": "imu", "惯性": "imu",
}


def all_true() -> dict:
    """四路全开。"""
    return {key: True for key in STREAM_KEYS}


def _canon(token: str) -> str:
    key = str(token).strip().lower()
    if key in ("all", "全部", "*"):
        return "all"
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"未知的数据类型：{token!r}（可选：lidar/camera/gnss/imu，或 all）")


def parse(value) -> dict:
    """把配置值归一成完整的四路布尔字典。

    支持 "all"、逗号/加号/空格分隔的字符串、列表/集合、字典。
    字符串为空或写 all 表示全开。
    """
    if value is None:
        return all_true()
    if isinstance(value, dict):
        out = all_true()
        for key, enabled in value.items():
            if str(key).startswith("_"):
                continue
            out[_canon(key)] = bool(enabled)
        return out
    if isinstance(value, str):
        tokens = [t for t in re.split(r"[\s,+;]+", value.strip()) if t]
        if not tokens:
            return all_true()
        keys = {_canon(token) for token in tokens}
        if "all" in keys:
            return all_true()
        return {key: key in keys for key in STREAM_KEYS}
    if isinstance(value, (list, tuple, set)):
        keys = {_canon(token) for token in value}
        if "all" in keys:
            return all_true()
        return {key: key in keys for key in STREAM_KEYS}
    raise ValueError(f"无法识别的 streams 配置：{value!r}")


def ensure(cfg: dict) -> dict:
    """确保 cfg['streams'] 完整；老配置按 imu 字段兼容，并回填 cfg['imu']。"""
    raw = cfg.get("streams")
    if raw is None:
        selected = all_true()
        if "imu" in cfg:
            selected["imu"] = bool(cfg["imu"])
        cfg["streams"] = selected
    else:
        cfg["streams"] = parse(raw)
    cfg["imu"] = cfg["streams"]["imu"]
    return cfg["streams"]


def names(selected: dict) -> list[str]:
    """按固定顺序返回启用的数据键。"""
    return [key for key in STREAM_KEYS if selected.get(key)]


def describe(selected: dict) -> str:
    """给界面/日志用的中文描述，如 '点云 + GNSS'。"""
    keys = names(selected)
    if not keys:
        return "未选择"
    return " + ".join(STREAM_LABELS[key] for key in keys)
