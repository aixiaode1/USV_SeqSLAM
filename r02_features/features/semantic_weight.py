"""语义权重：静态构筑物置信度加权，水面/植被/动态超阈值即零权重。

输入：
  - `FrameSemantics`（`node_labels/node_conf/node_logits/sv.point2node`）
输出：
  - `PointWeights(w, p_static, p_forbid, veto, prob)`；`stats()` 给汇总
可调参数：
  - `static_classes` (2,3,4)；`forbidden_classes` (1,5,6)
  - `hard_conf` τ 0.65（超过则 w=0）；`other_weight` 0.30（未知概率折算）
  - `attenuate` False（未超阈值是否再按 `1−p/τ` 衰减）；`min_weight` 0.05

它把六类语义**用进**特征：输出是**角/边缘特征**与**平面特征**两类点，且每个点带一个
"该不该参与配准"的语义权重：

```
w_i = P(静态构筑物) + λ_other·P(其他)
      P(水面)+P(植被)+P(动态漂浮物) ≥ τ_hard  →  w_i = 0（硬禁止）
```

这样做的理由：曲率只说明"形状"，不说明"是谁"。一块水面碎波也能凑出曲率很高的
小面片，一丛水草同样是"非平面"的 —— 它们会被当成角点特征拉进 ICP，把位姿带偏。
用语义置信度做权重，等于让配准只用**构筑物**的形状信息。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from r01_purification.semantics.rules import CLASS_NAMES

#: 静态构筑物（岸壁 / 桥墩 / 泊位构筑物）—— 配准可信的结构
STATIC_CLASSES = (2, 3, 4)
#: 硬禁止参与配准的三类
FORBIDDEN_CLASSES = (1, 5, 6)

@dataclass
class SemanticWeightCfg:
    static_classes: tuple = STATIC_CLASSES
    forbidden_classes: tuple = FORBIDDEN_CLASSES
    other_weight: float = 0.30        # "其他/保留"的可信度（未知，给个折中值）
    hard_conf: float = 0.65           # 硬禁止阈值 τ_hard
    attenuate: bool = False           # 未超阈值时是否按比例衰减
    min_weight: float = 0.05          # 低于该权重一律视为不可用

@dataclass
class PointWeights:
    w: np.ndarray                     # (N,) 语义权重 ∈ [0,1]
    p_static: np.ndarray              # (N,) P(静态构筑物)
    p_forbid: np.ndarray              # (N,) P(水面∪植被∪动态)
    veto: np.ndarray                  # (N,) bool 硬禁止
    prob: np.ndarray                  # (N,K) 每点类别概率

    def stats(self, labels: np.ndarray | None = None) -> dict:
        out = dict(
            n_points=int(len(self.w)),
            n_veto=int(self.veto.sum()),
            veto_ratio=float(self.veto.mean()) if len(self.w) else 0.0,
            w_mean=float(self.w.mean()) if len(self.w) else 0.0,
            w_median=float(np.median(self.w)) if len(self.w) else 0.0,
            p_static_mean=float(self.p_static.mean()) if len(self.w) else 0.0,
        )
        if labels is not None:
            for c in range(len(CLASS_NAMES)):
                m = labels == c
                if m.any():
                    out[f"w_{CLASS_NAMES[c]}"] = float(self.w[m].mean())
        return out

def node_probabilities(logits: np.ndarray | None, labels: np.ndarray,
                       conf: np.ndarray, n_classes: int = 7) -> np.ndarray:
    """节点类别概率：有 logits 就用 softmax，否则退化成 one-hot×置信度。"""
    if logits is not None and len(logits):
        z = logits - logits.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    p = np.zeros((len(labels), n_classes))
    p[np.arange(len(labels)), labels] = np.clip(conf, 0.0, 1.0)
    # 没有网络时只有 one-hot×置信度，剩余概率**不摊给别的类** —— 否则
    # "桥墩 0.55" 会额外拿到 0.45 的"其他"权重，权重被系统性抬高。
    return p

def point_weights(sem, cfg: SemanticWeightCfg | None = None) -> PointWeights:
    """由 ``FrameSemantics`` 生成逐点的语义权重。"""
    cfg = cfg or SemanticWeightCfg()
    K = sem.node_labels.max() + 1 if len(sem.node_labels) else 7
    K = max(int(K), 7)
    prob_n = node_probabilities(sem.node_logits, sem.node_labels, sem.node_conf, K)
    p2n = getattr(getattr(sem, "sv", None), "point2node", None)
    if p2n is None:
        p2n = np.arange(len(sem.node_labels))
    prob = prob_n[p2n]

    st = [c for c in cfg.static_classes if c < K]
    fb = [c for c in cfg.forbidden_classes if c < K]
    p_static = prob[:, st].sum(1)
    p_forbid = prob[:, fb].sum(1)
    # 剩下的质量都算"未知"（softmax 时就是类 0；one-hot 回退时是未分配的质量），
    # 按 other_weight 折算 —— 这样"桥墩 0.55"不会被当成满权，也不会被当成零权。
    p_other = np.clip(1.0 - p_static - p_forbid, 0.0, 1.0)

    w = p_static + cfg.other_weight * p_other
    if cfg.attenuate:
        w = w * np.clip(1.0 - p_forbid / max(cfg.hard_conf, 1e-6), 0.0, 1.0)
    veto = p_forbid >= cfg.hard_conf
    w = np.clip(w, 0.0, 1.0)
    w[veto] = 0.0
    w[w < cfg.min_weight] = 0.0
    return PointWeights(w=w, p_static=p_static, p_forbid=p_forbid, veto=veto, prob=prob)