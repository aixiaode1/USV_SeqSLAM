"""训练语义网络：规则伪标签当教师，逐帧 Adam。

输入：
  - 点云/IMU（同 run_purify）；规则伪标签在内存里生成
输出：
  - `--out` `outputs/semantics_weights.npz`；`--history` `outputs/train_history.json`
  - `outputs/train_curve.png`（损失/准确率曲线）
可调参数：
  - `--frames 300`、`--stride 2`、`--epochs 8`、`--lr 3e-3`、`--batch-frames 4`
  - `--vision render|off`
  - 类权重：动态类（6）权重 0（单帧不学它）；其余按频次平衡

    python r07_dataset/scripts/train_semantics.py --dataset 6666 --frames 300 --stride 2 --epochs 8

做法：
1. 先跑一遍几何流水线，把每帧的``FrameTensors``（点先验/点图/节点图/图像特征）缓存进内存；
2. 用规则伪标签当监督；**动态漂浮物（类 6）不参与训练**——它由帧间跟踪决定，
   单帧网络无法观测运动；
3. 小批量（按帧）手写反向 + Adam，输出损失/准确率曲线与混淆矩阵；
4. 保存权重 ``outputs/semantics_weights.npz``（含特征标准化参数）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# ============================ 输入 / 输出（只改这一段） ============================
DATASET = "6666"                                              # 架次名
DATA_ROOT = r"E:\pycharm project\pacp——csv\数据处理\raw_data"
OUT_WEIGHTS = "outputs/semantics_weights.npz"                 # 训练出的权重
OUT_HISTORY = "outputs/train_history.json"                     # 训练曲线
IN_LIDAR_TMPL = os.path.join(DATA_ROOT, "LIDAR", "{dataset}_radar.csv")
IN_IMU_TMPL = os.path.join(DATA_ROOT, "IMU", "{dataset}_imu.csv")
# ============================ 可调参数（只改这一段） ============================
TRAIN_FRAMES = 300        # 取多少帧做教师
TRAIN_STRIDE = 2          # 帧间隔
TRAIN_EPOCHS = 8
TRAIN_LR = 3e-3
TRAIN_BATCH_FRAMES = 4
TRAIN_VISION = "render"   # render | off
# ==============================================================================

from common.config import PipelineCfg                       # noqa: E402
from common.io.dataset import ImuSeries, LidarReader        # noqa: E402
from r01_purification.semantics.fusion import (SemanticNet, FrameTensors,  # noqa: E402
                                       build_point_edge)
from r01_purification.semantics import nn                             # noqa: E402
from common.io.session import build_processor                                    # noqa: E402
from r01_purification.semantics.pipeline import node_image_features, rule_labels            # noqa: E402
from r01_purification.semantics.rules import CLASS_NAMES              # noqa: E402
from r01_purification.semantics.supervoxel import build_supervoxels   # noqa: E402
from r01_purification.vision.imagefeat import image_feature_map, render_pseudo_image  # noqa: E402
from common.utils.plotstyle import apply_cjk_font           # noqa: E402

def build_dataset(cfg: PipelineCfg, imu, n_frames: int, stride: int):
    reader = LidarReader(cfg.lidar_path(), dt=cfg.frame_dt, max_frames=n_frames)
    proc = build_processor(cfg, imu=imu, net=None)
    samples = []
    for n, frame in enumerate(reader.frames()):
        if n % stride:
            continue
        fg = proc.geom_proc.process(frame)
        sv = build_supervoxels(fg.xyz, fg.prior, fg.water_z, cell=cfg.semantics.cell,
                               min_points=cfg.cluster.min_points, k_node=cfg.semantics.k_node)
        if len(sv) < 5:
            continue
        img_feat = np.zeros((len(sv), cfg.semantics.d_img))
        img_tokens = np.zeros((1, cfg.semantics.d_img))
        if cfg.vision.mode != "off":
            bgr = render_pseudo_image(fg.xyz, fg.prior[:, 1], proc.cam) if cfg.vision.mode == "render" else None
            if bgr is not None:
                img = image_feature_map(bgr, grid=tuple(cfg.vision.grid))
                uv, _, valid = proc.cam.project(fg.xyz)
                img_feat = node_image_features(uv, valid, proc.cam, img, sv.point2node,
                                               len(sv), tuple(cfg.vision.grid))
                maybe = img["feat"]
                if maybe.shape[1] != cfg.semantics.d_img:
                    maybe = np.pad(maybe[:, :cfg.semantics.d_img],
                                   ((0, 0), (0, max(0, cfg.semantics.d_img - maybe.shape[1]))))
                img_tokens = np.asarray(maybe, float)
        # 教师标签必须和水面/岸壁/桥的现行模型同一套（region + bridges 都要给）
        rules, _region, _bridges, _wz = rule_labels(fg, sv)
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
        samples.append((ft, rules["labels"], rules["conf"]))
        if (n + 1) % 40 == 0:
            print(f"  build {n+1}/{n_frames}  samples={len(samples)}")
    return samples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--frames", type=int, default=TRAIN_FRAMES)
    ap.add_argument("--stride", type=int, default=TRAIN_STRIDE)
    ap.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    ap.add_argument("--lr", type=float, default=TRAIN_LR)
    ap.add_argument("--batch-frames", type=int, default=TRAIN_BATCH_FRAMES)
    ap.add_argument("--vision", default=TRAIN_VISION, choices=["render", "off"])
    ap.add_argument("--out", default=OUT_WEIGHTS)
    ap.add_argument("--history", default=OUT_HISTORY)
    args = ap.parse_args()

    cfg = PipelineCfg(dataset=args.dataset, data_root=DATA_ROOT or PipelineCfg().data_root,
               max_frames=args.frames)
    cfg.vision.mode = args.vision
    imu = ImuSeries(cfg.imu_path()) if os.path.exists(cfg.imu_path()) else None

    print("[1/3] 构建训练样本（几何流水线 + 规则伪标签）…")
    t0 = time.time()
    samples = build_dataset(cfg, imu, args.frames, args.stride)
    print(f"  {len(samples)} 帧，用时 {time.time()-t0:.1f} s")

    n_val = max(1, int(len(samples) * 0.2))
    idx = np.arange(len(samples))
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(idx)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    net = SemanticNet(d_point_in=samples[0][0].point_prior.shape[1],
                      d_img=samples[0][0].img_feat.shape[1],
                      n_stats=samples[0][0].node_stats.shape[1],
                      d_clip=cfg.semantics.d_clip, d_node=cfg.semantics.d_node,
                      heads=cfg.semantics.gat_heads, n_classes=cfg.semantics.n_classes,
                      seed=cfg.seed)
    all_stats = np.concatenate([s[0].node_stats for s in samples], axis=0)
    net.stats_mu = all_stats.mean(0)
    net.stats_sd = all_stats.std(0) + 1e-6

    # 类别权重（逆频率）
    labels_all = np.concatenate([s[1] for s in samples])
    freq = np.bincount(labels_all, minlength=cfg.semantics.n_classes).astype(np.float64)
    w = np.zeros(cfg.semantics.n_classes)
    present = freq > 0
    w[present] = (freq[present].sum() / freq[present]) ** 0.5
    w[present] /= w[present].mean()
    w[6] = 0.0    # 动态漂浮物不训练
    print("  类别点云占比:", {CLASS_NAMES[i]: int(freq[i]) for i in range(len(freq))})
    print("  类别权重:", np.round(w, 2).tolist())

    opt = nn.Adam(net.params(), lr=args.lr)
    history = dict(epoch=[], train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best_val = 1e9
    t0 = time.time()
    print("[2/3] 训练（按帧小批量，手写反向）…")
    for ep in range(args.epochs):
        order = rng.permutation(train_idx)
        net.zero_grad()
        tot_loss, tot_correct, tot_nodes, nb = 0.0, 0, 0, 0
        for k, si in enumerate(order):
            ft, lab, conf = samples[si]
            valid = lab != 6
            logits = net.forward(ft)
            if valid.sum() == 0:
                continue
            loss, dlog = nn.softmax_ce(logits[valid], lab[valid], w)
            dlogits = np.zeros_like(logits)
            dlogits[valid] = dlog
            net.backward(dlogits)
            tot_loss += loss
            tot_correct += int((logits[valid].argmax(1) == lab[valid]).sum())
            tot_nodes += int(valid.sum())
            nb += 1
            if (k + 1) % args.batch_frames == 0 or k == len(order) - 1:
                opt.step(net.grads())
                net.zero_grad()
        # 验证
        v_loss, v_correct, v_nodes = 0.0, 0, 0
        for si in val_idx:
            ft, lab, conf = samples[si]
            valid = lab != 6
            if valid.sum() == 0:
                continue
            logits = net.forward(ft)
            l, _ = nn.softmax_ce(logits[valid], lab[valid], w)
            v_loss += l
            v_correct += int((logits[valid].argmax(1) == lab[valid]).sum())
            v_nodes += int(valid.sum())
        tr_loss = tot_loss / max(nb, 1)
        tr_acc = tot_correct / max(tot_nodes, 1)
        va_loss = v_loss / max(len(val_idx), 1)
        va_acc = v_correct / max(v_nodes, 1)
        history["epoch"].append(ep)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"  epoch {ep+1}/{args.epochs}  train loss={tr_loss:.3f} acc={tr_acc*100:.1f}%  "
              f"val loss={va_loss:.3f} acc={va_acc*100:.1f}%  ({time.time()-t0:.0f}s)")
        if va_loss < best_val:
            best_val = va_loss
            net.save(args.out)

    print(f"[3/3] 权重已保存: {args.out}（val loss {best_val:.3f}）")

    # 混淆矩阵（验证集）
    K = cfg.semantics.n_classes
    cm = np.zeros((K, K), dtype=np.int64)
    for si in val_idx:
        ft, lab, conf = samples[si]
        valid = lab != 6
        if valid.sum() == 0:
            continue
        pred = net.forward(ft).argmax(1)
        for t, p in zip(lab[valid], pred[valid]):
            cm[t, p] += 1
    print("\n混淆矩阵（行=伪标签, 列=预测）")
    header = "       " + "".join(f"{CLASS_NAMES[c][:4]:>7s}" for c in range(K))
    print(header)
    for c in range(K):
        print(f"{CLASS_NAMES[c][:5]:>6s} " + "".join(f"{cm[c, p]:7d}" for p in range(K)))

    os.makedirs(os.path.dirname(os.path.abspath(args.history)), exist_ok=True)
    with open(args.history, "w", encoding="utf-8") as f:
        json.dump(dict(history=history,
                       confusion=cm.tolist(),
                       class_names=[CLASS_NAMES[c] for c in range(K)],
                       n_train=len(train_idx), n_val=len(val_idx),
                       class_weights=w.tolist(),
                       args=vars(args)), f, ensure_ascii=False, indent=2)

    # 训练曲线
    try:
        apply_cjk_font()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        ax[0].plot(history["epoch"], history["train_loss"], label="train")
        ax[0].plot(history["epoch"], history["val_loss"], label="val")
        ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
        ax[1].plot(history["epoch"], np.array(history["train_acc"]) * 100, label="train")
        ax[1].plot(history["epoch"], np.array(history["val_acc"]) * 100, label="val")
        ax[1].set_title("accuracy vs pseudo-label [%]"); ax[1].set_xlabel("epoch"); ax[1].legend()
        fig.tight_layout()
        os.makedirs("outputs", exist_ok=True)
        fig.savefig("outputs/train_curve.png")
        plt.close(fig)
        print("训练曲线: outputs/train_curve.png")
    except Exception as e:  # 画图失败不影响训练结果
        print("训练曲线绘制失败:", e)

if __name__ == "__main__":
    main()