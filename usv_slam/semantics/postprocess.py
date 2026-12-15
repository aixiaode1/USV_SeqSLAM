"""节点标签后处理：邻域投票 + 非对称平滑（填洞比删点保守，桥墩受保护）。

输入：
  - 节点 `labels`、`probs`、节点邻接/近邻
输出：
  - 平滑后的 `labels`（`neighbor_vote` / `smooth_labels`）
可调参数：
  - `fill_frac` 0.55（邻居占比超过才填）、`drop_frac` 0.75（超过才删）
  - `max_conf` 0.6（高置信不被动）、`protect` (3,)（桥墩不删）

超体素是 1 m 的格子，同一块水面/岸壁会切成几十个节点。网络逐节点判，难免出现
"水面上冒出几个其他/植被"的椒盐噪声。做法：

1. 在节点 kNN 图上统计邻居标签分布（按边距离加权，越近权重越大）；
2. 只有当**邻居共识很强**（占比 ≥ ``min_frac``）且**自身置信度不高**（< ``max_conf``）时
   才改标签 —— 置信度高的判断保留，避免把桥墩边缘、岸壁拐角抹掉；
3. 一轮迭代就够（迭代太多会把小目标吃掉）。

这是"语义图"上的一步，比在点上做形态学更稳，因为节点粒度与物理尺度对齐。
"""

from __future__ import annotations

import numpy as np

def neighbor_vote(labels: np.ndarray, nbr: np.ndarray, edge: np.ndarray,
                  k: int = 8, n_classes: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(vote_label, vote_frac)``：邻居里最多的类及其占比（按 1/距离 加权）。"""
    M = len(labels)
    nb = nbr[:, :k].copy()
    valid = nb >= 0
    nb_safe = np.where(valid, nb, 0)
    dist = np.linalg.norm(edge[:, :k, :3], axis=2)
    w = np.where(valid, 1.0 / np.maximum(dist, 0.15), 0.0)
    lab_nb = labels[nb_safe]
    vote = np.zeros((M, n_classes))
    for c in range(n_classes):
        vote[:, c] = (w * (lab_nb == c) * valid).sum(1)
    tot = vote.sum(1)
    best = vote.argmax(1)
    frac = np.where(tot > 0, vote.max(1) / np.maximum(tot, 1e-9), 0.0)
    return best, frac

def smooth_labels(labels: np.ndarray, conf: np.ndarray, nbr: np.ndarray,
                  edge: np.ndarray, k: int = 8, n_classes: int = 7,
                  fill_frac: float = 0.55, drop_frac: float = 0.75,
                  max_conf: float = 0.6, protect=(3,)) -> tuple[np.ndarray, dict]:
    """非对称的一轮平滑。

    - **补标**（0 → 具体类）：邻居共识 ≥ ``fill_frac`` 就补上，解决"水面上零星节点被判成其他"；
    - **去斑**（具体类 → 0）：只有邻居里 0 占绝对多数（≥ ``drop_frac``）**且**自身置信度低时才退回 0，
      否则会把整块泊位/岸壁误伤成"其他"（试过对称规则，泊位点数直接掉 40%）。

    ``protect`` 里的类（桥墩）既不改写也不作为投票目标 —— 桥墩体量小，容易被邻居吞掉。
    """
    best, frac = neighbor_vote(labels, nbr, edge, k=k, n_classes=n_classes)
    out = labels.copy()
    fill = (labels == 0) & (best != 0) & (frac >= fill_frac)
    drop = (labels != 0) & (best == 0) & (frac >= drop_frac) & (conf < max_conf)
    for c in protect:
        drop &= labels != c
    out[fill] = best[fill]
    out[drop] = 0
    changed = fill | drop
    return out, dict(n_changed=int(changed.sum()), n_fill=int(fill.sum()),
                     n_drop=int(drop.sum()), n_total=int(len(labels)))