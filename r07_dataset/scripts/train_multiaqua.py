"""在 MULTIAQUA 转换集上做 4 类超体素语义监督（LiDAR 几何 + 真 RGB 跨模态）。

输入：
  - `--ready` 由 `r07_dataset/scripts/import_multiaqua.py` 生成的目录
    （LIDAR CSV、frames.csv、images/、annotations/、calibration/*_camera.json）
输出：
  - `--out` 权重 npz；`--history` 训练曲线/混淆矩阵 JSON
可调参数：
  - `--epochs 8`、`--lr 3e-3`、`--batch-frames 4`、`--r-max 120`
  - `--modality real|zero`：real=真 ZED RGB，zero=图像特征置零的消融
  - 节点标签：超体素内已标注点投票；-1=忽略；4 类 = sky/water/static/dynamic
  - 样本按帧切 80/20，随机种子 7；样本很少时指标只作链路验证

    python r07_dataset/scripts/train_multiaqua.py --ready <转换集> --epochs 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
READY = r"E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready"
DATASET = "adr1_11"
OUT_WEIGHTS = "outputs/semantics_weights_multiaqua.npz"
OUT_HISTORY = "outputs/multiaqua_train_history.json"
# ============================ 可调参数（只改这一段） ============================
EPOCHS = 8
LR = 3e-3
BATCH_FRAMES = 4
R_MAX = 120.0
MODALITY = "real"
# ==============================================================================

from common.config import PipelineCfg                              # noqa: E402
from r07_dataset.io import multiaqua as mq                              # noqa: E402
from common.io.dataset import LidarReader                          # noqa: E402
from common.io.session import build_processor                      # noqa: E402
from r01_purification.semantics import nn                                    # noqa: E402
from r01_purification.semantics.fusion import (FrameTensors, SemanticNet,    # noqa: E402
                                       build_point_edge)
from r01_purification.semantics.pipeline import node_image_features          # noqa: E402
from r01_purification.semantics.supervoxel import build_supervoxels          # noqa: E402
from r01_purification.vision.imagefeat import image_feature_map              # noqa: E402

CLASS_NAMES = list(mq.MTA_4CLASS_NAMES)


def _node_labels(point2node: np.ndarray, labels4: np.ndarray, n_nodes: int):
    """超体素内多数投票；没有已标注点的节点返回 -1。"""
    lab = np.full(n_nodes, -1, dtype=np.int64)
    m = labels4 >= 0
    if not np.any(m):
        return lab
    cnt = np.zeros((n_nodes, 4), dtype=np.int64)
    np.add.at(cnt, (point2node[m], labels4[m]), 1)
    tot = cnt.sum(1)
    lab[tot > 0] = cnt[tot > 0].argmax(1)
    return lab


def build_samples(cfg: PipelineCfg, ready: str, frames_df, modality: str):
    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt)
    proc = build_processor(cfg, imu=None, net=None)
    cam = proc.cam
    meta = {int(r["idx"]): r for _, r in frames_df.iterrows()}
    samples = []
    for frame in reader.frames():
        rec = meta.get(int(frame.idx))
        if rec is None:
            print("  [skip] LIDAR idx %d 不在 frames.csv" % frame.idx)
            continue
        fg = proc.geom_proc.process(frame)
        sv = build_supervoxels(
            fg.xyz, fg.prior, fg.water_z, cell=cfg.semantics.cell,
            min_points=cfg.cluster.min_points, k_node=cfg.semantics.k_node)
        if len(sv) < 5:
            print("  [skip] %s 节点数=%d" % (rec["frame"], len(sv)))
            continue

        label_img = mq.read_label_image(os.path.join(ready, rec["annotation"]))
        labels_src, uv, _depth, valid = mq.project_labels(fg.xyz, label_img, cam)
        labels4 = mq.map_labels_4(labels_src)
        node_lab = _node_labels(sv.point2node, labels4, len(sv))

        d_img = cfg.semantics.d_img
        img_feat = np.zeros((len(sv), d_img))
        img_tokens = np.zeros((1, d_img))
        if modality != "zero":
            bgr = mq.read_bgr(os.path.join(ready, rec["image"]))
            img = image_feature_map(bgr, grid=tuple(cfg.vision.grid))
            img_feat = node_image_features(uv, valid, cam, img, sv.point2node,
                                           len(sv), tuple(cfg.vision.grid))
            tok = np.asarray(img["feat"], dtype=np.float64)
            if tok.shape[1] != d_img:
                tok = np.pad(tok[:, :d_img],
                             ((0, 0), (0, max(0, d_img - tok.shape[1]))))
            img_tokens = tok

        ft = FrameTensors(
            point_prior=fg.prior.astype(np.float64),
            point_nbr=fg.nbr,
            point_edge=build_point_edge(fg.xyz, fg.prior, fg.nbr),
            point2node=sv.point2node,
            node_prior=sv.node_prior,
            node_stats=sv.node_stats,
            node_nbr=sv.nbr,
            node_edge=sv.edge,
            img_feat=img_feat,
            img_tokens=img_tokens,
        )
        samples.append((rec["frame"], ft, node_lab))
        print("  [ok] %s: points=%d nodes=%d labelled=%d in_image=%d"
              % (rec["frame"], len(fg.xyz), len(sv), int((node_lab >= 0).sum()),
                 int((labels4 >= 0).sum())))
    return samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ready", default=READY)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch-frames", type=int, default=BATCH_FRAMES)
    ap.add_argument("--r-max", type=float, default=R_MAX)
    ap.add_argument("--modality", default=MODALITY, choices=["real", "zero"])
    ap.add_argument("--out", default=OUT_WEIGHTS)
    ap.add_argument("--history", default=OUT_HISTORY)
    args = ap.parse_args()

    import pandas as pd

    ready = args.ready
    with open(os.path.join(ready, "summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    frames_df = pd.read_csv(os.path.join(ready, "frames.csv"))
    cam_path = os.path.join(ready, "calibration", args.dataset + "_camera.json")

    cfg = PipelineCfg(dataset=args.dataset, data_root=ready,
                      frame_dt=float(summary.get("frame_dt", 0.1)))
    cfg.vision.extrinsics = cam_path
    # 图像特征由本脚本按帧直读；这里不走 pipeline 的 render/video 分支。
    cfg.vision.mode = "off"
    cfg.gate.r_max = args.r_max
    cfg.seed = 7

    print("[1/3] 构建样本（%s）…" % args.modality)
    samples = build_samples(cfg, ready, frames_df, args.modality)
    if len(samples) < 2:
        print("样本不足（%d 帧），至少需要 2 帧才能训练/验证" % len(samples))
        return 2

    names = [s[0] for s in samples]
    rng = np.random.default_rng(cfg.seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(samples) * 0.2)))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    print("  样本 %d，训练帧 %s，验证帧 %s"
          % (len(samples), [names[i] for i in train_idx], [names[i] for i in val_idx]))

    net = SemanticNet(
        d_point_in=samples[0][1].point_prior.shape[1],
        d_img=samples[0][1].img_feat.shape[1],
        n_stats=samples[0][1].node_stats.shape[1],
        d_clip=cfg.semantics.d_clip, d_node=cfg.semantics.d_node,
        heads=cfg.semantics.gat_heads, n_classes=len(CLASS_NAMES), seed=cfg.seed)
    all_stats = np.concatenate([s[1].node_stats for s in samples], axis=0)
    net.stats_mu = all_stats.mean(0)
    net.stats_sd = all_stats.std(0) + 1e-6

    labels = np.concatenate([s[2] for s in samples])
    labels = labels[labels >= 0]
    freq = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    w = np.zeros(len(CLASS_NAMES))
    present = freq > 0
    w[present] = (freq[present].sum() / freq[present]) ** 0.5
    w[present] /= max(w[present].mean(), 1e-12)
    print("  节点类别频率:", {CLASS_NAMES[c]: int(freq[c]) for c in range(len(freq))})
    print("  类别权重:", np.round(w, 2).tolist())

    opt = nn.Adam(net.params(), lr=args.lr)
    history = dict(epoch=[], train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best = dict(loss=1e9, acc=0.0, epoch=-1, cm=None)
    best_cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    print("[2/3] 训练…")
    for ep in range(args.epochs):
        order = rng.permutation(train_idx)
        net.zero_grad()
        tot_loss = 0.0
        tot_ok = tot_n = nb = 0
        pending = 0
        for k, si in enumerate(order):
            _, ft, lab = samples[si]
            valid = lab >= 0
            if valid.any():
                logits = net.forward(ft)
                loss, dlog = nn.softmax_ce(logits[valid], lab[valid], w)
                dlogits = np.zeros_like(logits)
                dlogits[valid] = dlog
                net.backward(dlogits)
                tot_loss += loss
                tot_ok += int((logits[valid].argmax(1) == lab[valid]).sum())
                tot_n += int(valid.sum())
                nb += 1
                pending += 1
            if pending and (pending >= args.batch_frames or k == len(order) - 1):
                opt.step(net.grads())
                net.zero_grad()
                pending = 0

        v_loss = 0.0
        v_ok = v_n = v_nb = 0
        cm = np.zeros_like(best_cm)
        for si in val_idx:
            _, ft, lab = samples[si]
            valid = lab >= 0
            if not valid.any():
                continue
            logits = net.forward(ft)
            l, _ = nn.softmax_ce(logits[valid], lab[valid], w)
            v_loss += l
            pred = logits[valid].argmax(1)
            true = lab[valid]
            v_ok += int((pred == true).sum())
            v_n += int(valid.sum())
            v_nb += 1
            for t, p in zip(true, pred):
                cm[t, p] += 1
        tr_loss = tot_loss / max(nb, 1)
        tr_acc = tot_ok / max(tot_n, 1)
        va_loss = v_loss / max(v_nb, 1)
        va_acc = v_ok / max(v_n, 1)
        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print("  epoch %d/%d train loss=%.3f acc=%.1f%% val loss=%.3f acc=%.1f%%"
              % (ep + 1, args.epochs, tr_loss, tr_acc * 100, va_loss, va_acc * 100))
        if va_loss < best["loss"] and v_nb > 0:
            best = dict(loss=va_loss, acc=va_acc, epoch=ep, cm=cm.tolist())
            best_cm = cm
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            net.save(args.out)

    if best["epoch"] < 0:
        print("没有可用的验证节点，未保存权重")
        return 2

    print("[3/3] 最优 epoch %d：val loss=%.3f acc=%.1f%%"
          % (best["epoch"] + 1, best["loss"], 100.0 * best["acc"]))
    print("混淆矩阵（行=标注，列=预测）")
    print("       " + "".join("%9s" % CLASS_NAMES[c] for c in range(len(CLASS_NAMES))))
    for c in range(len(CLASS_NAMES)):
        print("%7s " % CLASS_NAMES[c] + "".join("%9d" % best_cm[c, p]
                                               for p in range(len(CLASS_NAMES))))

    os.makedirs(os.path.dirname(os.path.abspath(args.history)), exist_ok=True)
    with open(args.history, "w", encoding="utf-8") as f:
        json.dump(dict(
            history=history, best=best, class_names=CLASS_NAMES,
            class_freq=freq.astype(int).tolist(), class_weights=w.tolist(),
            train_frames=[names[i] for i in train_idx],
            val_frames=[names[i] for i in val_idx],
            args=vars(args), modality=args.modality,
        ), f, ensure_ascii=False, indent=2)
    print("权重:", args.out)
    print("历史:", args.history)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
