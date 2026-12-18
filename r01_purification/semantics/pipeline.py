"""一帧的完整语义流水线：几何 → 超体素 → 规则/网络 → 平滑 → 跟踪 → 点级标签与净化掩码。

输入（对象，不是文件）：
  - `Frame`（一帧点云 + 时间戳）、`ImuSeries`、`SemanticNet`、（可选）`VideoReader`/`CameraModel`
输出（对象）：
  - `FrameSemantics`：`point_labels`、`node_labels/node_conf/node_logits`、`purge`、`sv`、`geom`
  - `process()` 内部的 `stats`：逐类点数、净化率、跟踪统计（`track_*`）、`t_total_ms`
  - `_get_image()` 给图像特征（`render` 伪图像 / `video` 真帧 / `off` 空）

可调参数见文件顶部的 `PIPE_*` 常量；其余分别在 `RuleCfg`（rules.py）、
`TrackCfg`（tracking.py）、`cfg.semantics`/`cfg.vision`（config.py）里。

对外只有一个 ``SemanticProcessor.process(frame)``，返回
``FrameSemantics``（含点级标签、净化掩膜、逐类统计、可视化所需的点云）。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from common.config import PipelineCfg
from ..vision.imagefeat import (CameraModel, IMG_FEAT_NAMES, image_feature_map,
                                render_pseudo_image)
from .fusion import FrameTensors, SemanticNet, build_point_edge
from .geom import FrameGeom, GeomProcessor
from .postprocess import smooth_labels
from .bridge import detect_bridges
from .rules import CLASS_NAMES, PURGE_CLASSES, fix_water_points, pseudo_label_nodes
from .water import estimate_water_level, water_region
from .tracking import NodeTracker
from .supervoxel import NODE_STAT_NAMES, SuperVoxels, build_supervoxels

# ============================ 可调参数（只改这一段） ============================
PIPE_VISION_MODE = "render"        # 图像分支：render（伪图像）/ video（真帧）/ off
PIPE_IMG_GRID = (12, 8)            # 图像特征网格（列, 行）
PIPE_VIDEO_OFFSET_S = None         # 视频第一帧对应的秒数（None = 用 cfg.vision 里的值）
PIPE_DYN_PLANARITY_MAX = 0.65      # 动态先验：平面度低于它才可能被判"漂浮物"
PIPE_WEIGHTS_TMPL = "outputs/semantics_weights_{dataset}.npz"   # 网络权重路径模板
# ==============================================================================

def node_image_features(uv: np.ndarray, valid: np.ndarray, cam: CameraModel,
                        img: dict, point2node: np.ndarray, n_nodes: int,
                        grid: tuple[int, int] = PIPE_IMG_GRID) -> np.ndarray:
    """把每个点的图像特征按节点取均值（向量化，避免逐节点循环）。"""
    d = img["feat"].shape[1]
    out = np.zeros((n_nodes, d))
    if uv is None or img is None:
        return out
    sel = valid
    if not np.any(sel):
        return out
    u = np.clip(uv[sel, 0] / cam.width, 0, 0.999999)
    v = np.clip(uv[sel, 1] / cam.height, 0, 0.999999)
    cj = (u * grid[0]).astype(np.int64)
    ci = (v * grid[1]).astype(np.int64)
    cell = ci * grid[0] + cj
    node = point2node[sel]
    cnt = np.bincount(node, minlength=n_nodes).astype(np.float64)
    cnt_safe = np.maximum(cnt, 1.0)
    for k in range(d):
        out[:, k] = np.bincount(node, weights=img["feat"][cell, k], minlength=n_nodes) / cnt_safe
    return out

@dataclass
class FrameSemantics:
    geom: FrameGeom
    sv: SuperVoxels
    node_labels: np.ndarray
    node_conf: np.ndarray
    node_logits: np.ndarray | None
    point_labels: np.ndarray
    purge: np.ndarray                 # True = 剔除
    rules: dict
    stats: dict = field(default_factory=dict)
    region: dict | None = None        # 水面区域（两根岸壁线之间的掩膜），画图/交付用
    bridges: list | None = None       # detect_bridges 的结果

    @property
    def xyz(self) -> np.ndarray:
        return self.geom.xyz

    @property
    def kept_points(self) -> np.ndarray:
        return self.geom.xyz[~self.purge]

    def class_counts(self) -> dict:
        n = len(self.point_labels)
        out = {}
        for c in range(len(CLASS_NAMES)):
            k = int((self.point_labels == c).sum())
            if k:
                out[c] = k
        out["total"] = int(n)
        return out

def rule_labels(fg, sv, hint_deg=None, green=None, cfg=None) -> tuple[dict, dict, list, float]:
    """规则伪标签的唯一入口：**任何**要拿教师标签的地方都必须走这里。

    返回 ``(rules, region, bridges, water_z)``。以前 `train_semantics.py` 直接调
    ``pseudo_label_nodes(sv)``，不带 region/bridges，于是教师标签里根本没有水面、岸壁、
    桥——网络训练出来只会把一切判成"其他"，而这个退化权重又会被 `run_purify --weights`
    或 `eval_semantics` 拿去用。谁再想省事，请调这个函数。
    """
    wz = estimate_water_level(fg.xyz, fg.prior)
    if wz is None:
        wz = float(fg.water_z)
    region = water_region(fg.xyz, wz, fg.prior, hint_deg=hint_deg)
    bridges = detect_bridges(fg.xyz, wz, region)
    rules = pseudo_label_nodes(sv, cfg, water_z=wz, green=green,
                               region=region, bridges=bridges)
    return rules, region, bridges, float(wz)


class SemanticProcessor:
    def __init__(self, cfg: PipelineCfg, imu=None, net: SemanticNet | None = None,
                 cam: CameraModel | None = None, video=None):
        self.cfg = cfg
        self.geom_proc = GeomProcessor(cfg, imu)
        self._prev_deg = None          # 上一帧的航道方向，给水面带做时间一致性
        self.net = net
        # 有真视频时优先用配置里的相机标定；只给视频不给标定会静默用默认 1920x1080，
        # 投影和图像池化就会错位。标定路径给出了却打不开时直接报错，不悄悄回退。
        if cam is None and getattr(cfg.vision, "extrinsics", ""):
            if not os.path.exists(cfg.vision.extrinsics):
                raise FileNotFoundError("相机标定文件不存在: %s" % cfg.vision.extrinsics)
            cam = CameraModel.from_json(cfg.vision.extrinsics)
        self.cam = cam or CameraModel.from_fov(1920, 1080, 70.0)
        self.video = video
        self._video_offset = (cfg.vision.video_offset_s
                              if PIPE_VIDEO_OFFSET_S is None else PIPE_VIDEO_OFFSET_S)
        self._t_first = None
        self.grid = tuple(cfg.vision.grid or PIPE_IMG_GRID)
        self.tracker = NodeTracker()

    # ------------------------------------------------------------------ #
    def process(self, frame) -> FrameSemantics:
        t_start = time.perf_counter()
        fg = self.geom_proc.process(frame)
        sem_cfg = self.cfg.semantics
        sv = build_supervoxels(fg.xyz, fg.prior, fg.water_z,
                               cell=sem_cfg.cell, min_points=self.cfg.cluster.min_points,
                               k_node=sem_cfg.k_node)
        pt_edge = build_point_edge(fg.xyz, fg.prior, fg.nbr)

        # ---- 图像分支 ----
        img_feat = np.zeros((len(sv), sem_cfg.d_img))
        img_tokens = np.zeros((1, sem_cfg.d_img))
        img_meta = dict(mode=self.cfg.vision.mode)
        if self.cfg.vision.mode != "off" and len(sv) > 0:
            bgr = self._get_image(fg)
            if bgr is not None:
                img = image_feature_map(bgr, grid=self.grid)
                uv, depth, valid = self.cam.project(fg.xyz)
                img_feat = node_image_features(uv, valid, self.cam, img, sv.point2node,
                                               len(sv), self.grid)
                # 跨模态注意力用完整图像 token（grid 个格，每格 16 维）
                tok = np.asarray(img["feat"], float)
                if tok.shape[1] != sem_cfg.d_img:
                    tok = np.pad(tok[:, :sem_cfg.d_img],
                                 ((0, 0), (0, max(0, sem_cfg.d_img - tok.shape[1]))))
                img_tokens = tok
                img_meta.update(visible_ratio=float(valid.mean()))
            else:
                img_meta["note"] = "no_image"
        if img_feat.shape[1] != sem_cfg.d_img:
            img_feat = np.pad(img_feat[:, :sem_cfg.d_img],
                              ((0, 0), (0, max(0, sem_cfg.d_img - img_feat.shape[1]))))

        # ---- 规则伪标签（教师 + 可审计参照）----
        # 视频分支给一条颜色证据：绿色富余度按节点池化（render 模式是灰度伪图，恒 0）
        green = None
        gi = IMG_FEAT_NAMES.index("green_excess")
        if img_feat.shape[1] > gi and self.cfg.vision.mode == "video":
            green = img_feat[:, gi].copy()
        # 水面 = 两侧岸壁线之间的空洞（water.water_region）；桥 = 横跨水道的单层回波带
        # （bridge.detect_bridges）。两者都直接喂给规则，旧的水面拟合已删除。
        rules, region, bridges, wz = rule_labels(fg, sv, hint_deg=self._prev_deg, green=green)
        if region.get("axis"):
            self._prev_deg = region["axis"]["theta_deg"]
        # 规则实际用的水位（与 geom 门限的 fg.water_z 是两个估计量，都记下来）
        self._wz_rules = float(wz)

        # ---- 网络 ----
        ft = FrameTensors(
            point_prior=fg.prior.astype(np.float64),
            point_nbr=fg.nbr,
            point_edge=pt_edge,
            point2node=sv.point2node,
            node_prior=sv.node_prior,
            node_stats=sv.node_stats,
            node_nbr=sv.nbr,
            node_edge=sv.edge,
            img_feat=img_feat,
            img_tokens=img_tokens,
        )
        logits = None
        if self.net is not None and len(sv) > 0:
            logits = self.net.forward(ft)
            e = np.exp(logits - logits.max(1, keepdims=True))
            prob = e / e.sum(1, keepdims=True)
            node_labels = prob.argmax(1)
            node_conf = prob.max(1)
        else:
            node_labels = rules["labels"]
            node_conf = rules["conf"]

        # ---- 图上的标签平滑：压掉水上冒出来的椒盐错标 ----
        if len(sv) > 0 and (self.net is not None):
            node_labels, sm_stats = smooth_labels(
                node_labels, node_conf, sv.nbr, sv.edge, k=self.cfg.semantics.k_node,
                n_classes=self.cfg.semantics.n_classes)

        # ---- 动态漂浮物：帧间刚体配准残差（时序属性，网络单帧判不了）----
        moving = np.zeros(len(sv), dtype=bool)
        if len(sv) > 0:
            zrel = sv.node_stats[:, NODE_STAT_NAMES.index("zrel_mean")]
            # 语义先验：只有"其他"可能是漂浮物。水面点自己会被净化掉，
            # 但水面上的波动不该记成漂浮物（实测这会虚报 2–5% 的动态点）；
            # 再排除"平的东西"——波动的水面/浪花往往是平面片，而漂木、垃圾是散乱的。
            allowed = ((node_labels == 0)
                       & (sv.node_stats[:, NODE_STAT_NAMES.index("planarity")]
                          < PIPE_DYN_PLANARITY_MAX))
            moving = self.tracker.update(sv.node_xyz, sv.node_count, zrel, allowed=allowed)
        node_labels = node_labels.copy()
        if moving.any():
            node_labels[moving] = 6
            node_conf = np.where(moving, np.maximum(node_conf, 0.5), node_conf)

        point_labels = node_labels[sv.point2node]
        # 水面点必须在水面上：节点级判完再按点卡一次高度
        point_labels = fix_water_points(point_labels, fg.xyz, wz, region)
        purge = np.isin(point_labels, PURGE_CLASSES)

        stats = dict(fg.stats)
        stats["t_total_ms"] = (time.perf_counter() - t_start) * 1e3
        stats["n_nodes"] = int(len(sv))
        stats["water_z_rules"] = float(getattr(self, "_wz_rules", fg.water_z))
        stats["n_purged"] = int(purge.sum())
        stats["purge_ratio"] = float(purge.mean()) if len(purge) else 0.0
        for c, name in CLASS_NAMES.items():
            stats[f"n_cls{c}"] = int((point_labels == c).sum())
        stats.update(img_meta)
        stats["n_moving"] = int(moving.sum())
        stats["n_smoothed"] = int(sm_stats["n_changed"]) if len(sv) > 0 and self.net is not None else 0
        stats.update({f"track_{k}": v for k, v in self.tracker.last_stats.items()})

        return FrameSemantics(geom=fg, sv=sv, node_labels=node_labels,
                              node_conf=node_conf, node_logits=logits,
                              point_labels=point_labels, purge=purge,
                              rules=rules, stats=stats,
                              region=region, bridges=bridges)

    # ------------------------------------------------------------------ #
    def _get_image(self, fg: FrameGeom):
        if self.cfg.vision.mode == "render":
            return render_pseudo_image(fg.xyz, fg.prior[:, 1], self.cam)
        if self.cfg.vision.mode == "video" and self.video is not None:
            # 视频与激光不同源：offset 是"第一帧对应的视频秒数"，之后按激光时间推进
            if self._t_first is None:
                self._t_first = fg.t1
            t = (self._video_offset or 0.0) + (fg.t1 - self._t_first)
            return self.video.frame_at(t)
        return None