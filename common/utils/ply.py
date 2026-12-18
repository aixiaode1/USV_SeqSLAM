"""写 PLY（ASCII/二进制），用于 CloudCompare 直接打开。

输入：
  - `(N,3)` 点 + 标量字典（cls/purged/type/score 等）
输出：
  - `.ply` 文件（写到调用方给的路径）
可调参数：
  - `write_ply` ASCII；`write_ply_binary` 二进制 + 颜色
"""

from __future__ import annotations

import os

import numpy as np

def write_ply(path: str, points: np.ndarray, scalars: dict[str, np.ndarray] | None = None) -> None:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    vals = {"x": p[:, 0], "y": p[:, 1], "z": p[:, 2]}
    if scalars:
        for k, v in scalars.items():
            arr = np.asarray(v).ravel()
            if len(arr) != len(p):
                continue
            vals[str(k)] = arr.astype(np.float64)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(p)}\n")
        for k in vals:
            f.write(f"property float {k}\n")
        f.write("end_header\n")
        cols = list(vals.values())
        for i in range(len(p)):
            f.write(" ".join("%.4f" % c[i] for c in cols) + "\n")

def write_ply_binary(path: str, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """二进制 PLY（float32 xyz + uchar rgb），几十万点时体积小、读得快。"""
    p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(p)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(b"end_header\n")
        f.write(p.astype("<f4").tobytes())
        if colors is not None:
            c = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
            f.write(c.tobytes())