# USV_SeqSLAM · 无人船艇水域 SLAM

> 版本管理、GitHub 上传与下次移交步骤见 [`docs/Git使用与移交说明.md`](docs/Git使用与移交说明.md)。
>
> 按论文 B 八个研究内容对全目录做的分类索引见 [`docs/八个研究内容分类.md`](docs/八个研究内容分类.md)。
>
> 2026-12-16 已完成物理重排：源码按八项研究内容放在 `r01_purification/`–`r08_integration/`，公共支撑放在 `common/`；旧顶层 `usv_slam/`、`scripts/`、`tests/`、`tools/` 已移除。

基于论文《无人船艇 SLAM 技术及在城区河道的应用》（武汉理工交通版）实现的实船 SLAM 工程，
数据来自 `E:\pycharm project\pacp——csv\数据处理\raw_data`（Livox Mid-360L 固态激光雷达 +
IMU + 摄像机，三个架次：`6666` / `7777` / `99999`）。

**当前进度：第一阶段「六类水域语义引导的点云净化」已完成并通过实测验证。**
SLAM 前端（角点/面点特征 + 帧间配准）、后端（位姿图/回环）、导航与路径优化为后续阶段，
目录与接口已经预留（`r01_purification/detect/` 的聚类、`r08_integration/` 的审计与评测入口可直接复用）。

---

## 0. 路径与参数总表

> 先看这一节：所有输入从哪读、结果写到哪、每个旋钮是什么。

### 0.1 输入（只读，不会被改写）

| 名称 | 路径 | 说明 |
|---|---|---|
| 数据根目录 | `E:\pycharm project\pacp——csv\数据处理\raw_data` | 配置项 `data_root` |
| 激光点云 | `<根>\LIDAR\<架次>_radar.csv` | 架次 `6666` `7777` `99999` `8888888` `yyy`；列 `x,y,z,power,timestamp` |
| IMU | `<根>\IMU\<架次>_imu.csv` | 陀螺 + 加速度，约 200 Hz |
| 视频（可选） | `<根>\videoi\K21407651_1_*.mp4` | 4 段，15 fps；无外参/时延标定 → 默认不读 |
| 语义权重 | `outputs\semantics_weights_6666.npz` | 训练产物，`--weights` 指定（7 类） |
| MULTIAQUA 4 类权重 | `outputs\semantics_weights_multiaqua.npz` | 公开数据 82 帧 4 类实验，**不**用于 7 类 `run_purify` |
| 配置文件（可选） | `config\default.json` | 优先级：命令行 > JSON > 代码默认 |

### 0.2 输出（按脚本）

| 脚本 | 输出位置 | 内容 |
|---|---|---|
| `run_purify.py` | `outputs/purify_<架次>/` | `stats.csv`（逐帧点数/六类/剔除率/水面高度/耗时/跟踪）、`summary.json`、`config_used.json`、`frames/*.ply`（`cls`+`purged` 标量）、`figures/*.png` |
| `train_semantics.py` | `outputs/` | `semantics_weights_<架次>.npz`、`train_history_<架次>.json`、`train_curve.png` |
| `extract_features.py` | `outputs/features_<架次>/` | `features.csv`（逐点：类型/得分/语义权重/曲率/面性/线性/散射/p_static/p_forbid）、`per_frame.csv`、`summary.json`、`frames/*.ply`（`type` 0/1/2）、`figures/*.png` |
| `eval_semantics.py` | `outputs/` | `eval_semantics_<架次>.json`、`eval_semantics_<架次>_signature.csv` |
| `eval_deskew.py` | `outputs/` | `deskew_eval.json`（按距离分箱的水面平整度） |
| `sync_imu.py` | `outputs/` | `imu_offset_<架次>.json` |
| `inspect_clusters.py` | `outputs/` | `cluster_features.csv`（簇级几何统计，用于定规则阈值） |
| `ablation_vision.py` | `outputs/` | `ablation_vision.json`（`render` vs `off`） |
| `make_summary_fig.py` | `outputs/` | `summary_classes.png`（读三个 `purify_*/summary.json` 汇总） |
| `select_keyframes.py` | `outputs/keyframes_<架次>/` | `frames.csv`（逐帧位姿/四项判据/票数/是否关键帧/原因）、`keyframes.txt`、`summary.json`、`figures/timeline.png` |
| `eval_timeoffset.py` | `outputs/` | `timeoffset_ablation.json`（不补偿 vs 数值差分 vs 解析雅可比） |
| `calib_feasibility.py` | `outputs/` | `calib_feasibility.json` / `.png`（运动激励→σ_τ 等值线、外参条件数） |
| `check_data.py` | 控制台 + `outputs/`（`--json`） | 数据体检清单：列名/时基/相机时间戳/标定文件/激励/预测 σ_τ，最后给"能否进阶段 B" |

### 0.3 参数：配置文件字段（`common/config.py` + `config/default.json`）

**规格门限 `gate`**

| 字段 | 默认 | 作用 |
|---|---|---|
| `r_min` | 1.2 m | 近距离自反射剔除（实测自反射在 0.9~0.98 m） |
| `r_max` | 70 m | 超量程剔除 |
| `elev_min_deg` / `elev_max_deg` | −7° / +52° | 仰角越界剔除（与 Mid-360L 视场一致） |
| `water_band` | 1.0 m | 水面带半宽（\|z−water_z\| 内且法向近竖直 → 判水面） |
| `below_band` | 1.0 m | 低于水面多少米判为水下杂波 |
| `water_z` | `null` | `null` = 逐帧自适应估计；给数值则强制 |

**去畸变 `deskew`**

| 字段 | 默认 | 作用 |
|---|---|---|
| `enabled` | `true` | 总开关（脚本 `--no-deskew` 覆盖） |
| `mode` | `world` | `world` = 重力对齐（建图/语义）；`body` = 压到帧末船体系 |
| `time_offset` | 0.0 s | IMU 与激光时延，`sync_imu.py` 标定后填入 |
| `dt` | 0.0005 s | 陀螺积分步长 |
| `velocity_body` | `(1.2, 0, 0)` m/s | 平移补偿速度（无 GNSS 时的估计值） |

**聚类 `cluster`**：`cell` 0.8 m（体素预分割）、`eps` 1.2 m、`min_samples` 8（DBSCAN）、`min_points` 12（成簇下限）。

**先验 `prior`**：`k_normal` 10（法向邻域）、`normal_res` 1.2 m（网格哈希分辨率）。

**语义网络 `semantics`**

| 字段 | 默认 | 作用 |
|---|---|---|
| `cell` | 1.0 m | 超体素边长 = 语义图节点粒度 |
| `k_point` | 8 | 点级图近邻 |
| `d_clip` / `d_img` / `d_node` | 16 / 16 / 32 | 簇几何嵌入 / 图像特征 / 融合节点维度 |
| `gat_heads` / `k_node` | 4 / 6 | 多头注意力头数 / 节点级图近邻 |
| `n_classes` | 7 | 0 + 六类 |
| `label_smoothing` | 0.05 | 训练用标签平滑（只作用于损失，不作用于输出） |
| `max_points_per_cluster` | 96 | 每簇参与几何嵌入的采样点数 |

**视觉 `vision`**：`mode` `render`/`video`/`off`；`video`（mp4 路径）；`video_offset_s`；`grid` (12,8) 图像特征网格；`extrinsics`（相机-雷达外参 json）；`sync_window_s` 60。

**其他**：`dataset` 7777、`frame_dt` 0.1 s（10 Hz）、`max_frames`/`t_start`/`t_end`、`outputs` `outputs`、`seed` 7。

**规则教师 `RuleCfg`**（`r01_purification/semantics/rules.py`）：`water_zrel` (−1,1)、`water_nz` 0.55、`wall_nz` 0.55、`wall_min_zrel` 1.0、`bridge_min_zrel` 1.8、`slab_nz` 0.60、`hollow` 0.45、`veg_scatter` 0.22、`veg_min_zrel` 0.6、`bank_min_span` 12 m、`bridge_min_span` 8 m、`min_points` 5。

**动态跟踪 `TrackCfg`**（`r01_purification/semantics/tracking.py`）：`match_radius` 3.0 m、`moving_thresh` 0.35 m/帧、`min_matches` 30、`confirm_frames` 2、`floater_max_height` 0.8 m、`floater_max_points` 300。

### 0.4 参数：语义加权特征（第二阶段）

| 字段 | 默认 | 命令行 | 作用 |
|---|---|---|---|
| `static_classes` | `(2,3,4)` | — | 算作"静态构筑物"的类（岸壁/桥墩/泊位） |
| `forbidden_classes` | `(1,5,6)` | — | 硬禁止参与配准的三类 |
| `hard_conf` | 0.65 | `--hard-conf` | **硬禁止阈值**：`P(水面∪植被∪动态) ≥ τ` → 权重 0 |
| `other_weight` | 0.30 | `--other-weight` | "其他/未知"概率的折算系数 |
| `attenuate` | `false` | `--attenuate` | 未超阈值时是否再按 `1−p/τ` 衰减 |
| `min_weight` | 0.05 | — | 低于该权重视为不可用 |
| `k_feature` | 20 | `--k-feature` | 特征估计邻域点数 |
| `radius` | 0（自适应） | `--radius` | 邻域半径上限；0 = 按每帧密度取 `2.5×第k近邻距离`，夹到 0.6~3.0 m |
| `corner_quantile` | 0.90 | `--corner-quantile` | 角点得分分位（预算式选取） |
| `planar_quantile` | 0.70 | `--planar-quantile` | 面点得分分位 |
| `corner_min_score` / `planar_min_score` | 0.02 / 0.55 | `--corner-min-score` / `--planar-min-score` | 绝对下限（稀疏云可调低） |
| `corner_voxel` / `planar_voxel` | 0.5 / 0.7 m | `--corner-voxel` / `--planar-voxel` | NMS 体素（控制空间均匀度） |
| `max_corners` / `max_planars` | 600 / 1000 | `--max-corners` / `--max-planars` | 每帧数量封顶 |

### 0.5 参数：脚本命令行

| 脚本 | 参数（默认） |
|---|---|
| `run_purify.py` | `--dataset 6666` `--frames 120` `--start` `--data-root` `--vision render` `--video` `--video-offset` `--extrinsics` `--weights` `--out` `--no-deskew` `--water-z` `--r-max` `--cell` `--save-plays 3` |
| `train_semantics.py` | `--dataset 6666` `--frames 300` `--stride 2` `--epochs 8` `--lr 3e-3` `--batch-frames 4` `--vision render` `--out outputs/semantics_weights.npz` `--history outputs/train_history.json` |
| `extract_features.py` | `--dataset 6666` `--frames 200` `--start` `--vision render` `--weights outputs/semantics_weights_6666.npz` `--out` `--no-deskew` + §0.4 全部参数 `--save-plays 3` |
| `eval_semantics.py` | `--dataset 6666` `--frames 120` `--weights` `--vision render` `--out` |
| `eval_deskew.py` | `--dataset 6666` `--frames 200` `--k 10` `--out outputs/deskew_eval.json` |
| `sync_imu.py` | `--dataset 7777` `--frames 200` `--step 0.01` `--max-offset 0.15` `--out` |
| `inspect_clusters.py` | `--dataset 7777` `--frames 80` `--no-deskew` `--out outputs/cluster_features.csv` |
| `ablation_vision.py` | `--dataset 6666` `--frames 120` `--weights` `--out outputs/ablation_vision.json` |
| `select_keyframes.py` | `--dataset 6666` `--frames 300` `--start` `--vision off` `--weights` `--out` `--no-deskew` + 判据参数 `--min-disp 0.6` `--min-rot 6` `--static-ratio 0.55` `--min-cover 0.30` `--sway-max 6.0` `--votes 2` `--min-interval 3` `--max-interval 40` `--adapt-window 5` `--adapt-max 20` |
| `eval_timeoffset.py` | `--n 200`（每场景点数） `--seeds 3` `--out outputs/timeoffset_ablation.json` |
| `calib_feasibility.py` | `--dataset 6666` `--frames 40` `--weights` `--out outputs/calib_feasibility.json` |
| `check_data.py` | `--data-root`（默认取配置） `--dataset 8888` `--frames 20` `--excitation tracker\|icp` `--min-speed 1.0` `--min-yaw 20` `--json` |

---

## 1. 这一阶段做了什么

论文提出的处理链是：**激光点云 + 图像 + IMU → 去畸变 → 先验生成 → 目标分类 → 特征提取 → SLAM**。
本阶段把其中"前端之前"的部分完整落地，重点是**六类水域语义**与**点云净化**：

```
Livox 点云(10 Hz) ──┐
IMU(200 Hz) ────────┼─► ① IMU 预积分去畸变 ─► ② 规格门限/自反射剔除 ─► ③ 先验生成
视频/伪相机 ────────┘        (逐点补偿)          (距离仰角水面分层)      (深度·反射率·法向)
                                                                          │
                    ⑥ 点云净化 ◄─ ⑤ 六类语义 ◄─ ④ 跨模态图注意力融合 ◄────┘
                 (剔除水面/植被/漂浮物)   (0~6 类)     (超体素图 + 图像特征)
```

| 阶段 | 实现 | 文件 |
|---|---|---|
| ① IMU 预积分去畸变 | 0.5 ms 步长陀螺积分 + 加速度反解横滚/俯仰，逐点 `p'=R(t)p+v·Δt` | `r01_purification/preprocess/motion.py` |
| ② 规格门限 | 自反射（r<1.2 m）、超量程、仰角越界、水面带/水下分层 | `r01_purification/preprocess/filters.py` |
| ③ 先验生成 | 13 维点先验：距离/反射率/相对水面高度/法向/曲率/线性度/面性/散射/深度对比/方位 | `r01_purification/priors/build.py` |
| ④ 跨模态图注意力 | 点级 GraphSAGE×2 → 超体素均值池化 → 图像特征拼接 → 多头 GAT×2 → 7 类 | `r01_purification/semantics/fusion.py` |
| ⑤ 六类语义 | 超体素(1 m)为语义单元；规则伪标签作教师；动态类由帧间跟踪判定 | `r01_purification/semantics/{supervoxel,rules,tracking}.py` |
| ⑥ 点云净化 | 把节点标签回填到点，剔除水面/植被/动态漂浮物，输出净化点云 | `r01_purification/semantics/pipeline.py` |

### 六类定义

| 类号 | 名称 | 判据要点 | 是否剔除 |
|---|---|---|---|
| 0 | 其他/保留 | 兜底 | 否 |
| 1 | 水面 | 相对水面高度 \|Δz\|<1 m 且法向近竖直、平整 | **是** |
| 2 | 岸壁 | 近竖直面、连通域跨度小 | 否 |
| 3 | 桥墩（含桥体） | 近竖直面 + 上方有悬空结构（hollow-below 反向测试）/ 大跨度高空平板 | 否 |
| 4 | 泊位构筑物 | 近竖直面且连通域跨度大（码头岸线、趸船） | 否 |
| 5 | 植被 | 高散射、低面性、法向杂乱 | **是** |
| 6 | 动态漂浮物 | **帧间**刚体配准残差超限 + 贴水面 + 体量小 | **是** |

> 动态漂浮物（类 6）刻意**不参与单帧网络训练**：几何上它和桥墩脚、水草没有区别，
> "动"是时序属性，只能由帧间一致性判（`r01_purification/semantics/tracking.py`）。

---

## 2. 环境与运行

解释器用项目根目录的 `.venv`（Python 3.14.5，已装好 numpy 2.5 / pandas 3.1 / opencv 5.1 /
imageio / matplotlib 3.11 / plotly 7.2，以及可选的 open3d 0.20 —— 代码里没有 import 它，
只给点云可视化备用）。
PyCharm 的解释器已指向项目根目录的 `.venv`，命令行请显式用 `.venv\Scripts\python.exe`：

```powershell
# 首次在新机器上重建环境（本机已完成，无需重复执行）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 本机系统代理 127.0.0.1:7897 不通时 pip 会卡住，加上 NO_PROXY 走直连：
# $env:NO_PROXY='*'; .\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 单元测试（SE3/反传/图注意力/kNN 数值梯度 + 去畸变合成校验）
.\.venv\Scripts\python.exe r01_purification\tests\test_core.py
.\.venv\Scripts\python.exe r01_purification\tests\test_deskew.py

# 以下命令默认已执行 .\.venv\Scripts\Activate.ps1；没激活就把 python 换成 .\.venv\Scripts\python.exe

# 训练语义网络（教师 = 几何规则伪标签）
python r07_dataset\scripts\train_semantics.py --dataset 6666 --frames 300 --stride 2 --epochs 6 ^
    --out outputs\semantics_weights_6666.npz --history outputs\train_history_6666.json

# 跑净化（三个架次）
python r01_purification\scripts\run_purify.py --dataset 6666 --frames 600 --weights outputs\semantics_weights_6666.npz
python r01_purification\scripts\run_purify.py --dataset 7777 --frames 400 --weights outputs\semantics_weights_6666.npz
python r01_purification\scripts\run_purify.py --dataset 99999 --frames 300 --weights outputs\semantics_weights_6666.npz

# 语义置信度加权特征提取（角点/面点）
python r02_features\scripts\extract_features.py --dataset 6666 --frames 200 ^
    --weights outputs\semantics_weights_6666.npz --out outputs\features_6666
python r02_features\scripts\extract_features.py --dataset 7777 --frames 150 --attenuate --planar-min-score 0.30

# 晃动否决关键帧筛选（四项判据 + 自适应晃动阈值）
python r03_keyframes\scripts\select_keyframes.py --dataset 6666 --frames 200 --out outputs\keyframes_6666
python r03_keyframes\scripts\select_keyframes.py --dataset 7777 --frames 150 --min-disp 0.25 --min-rot 2 --min-cover 0.22

# 采样时间偏差：解析雅可比 vs 数值差分（消融）
python r04_time_offset\scripts\eval_timeoffset.py --n 3000 --seeds 3

# 去畸变对照 / IMU 时延标定
python r01_purification\scripts\eval_deskew.py --dataset 7777 --frames 200
python r01_purification\scripts\sync_imu.py --dataset 7777
```

视觉分支三种模式（`--vision`）：

| 模式 | 说明 | 用途 |
|---|---|---|
| `render`（默认） | 用点云自身渲染伪相机图像，走完整图像特征通路 | 无标定数据时的等价验证 |
| `video` | 读 `raw_data/videoi/*.mp4`，需给 `vision.video_offset_s` 与外参 | 有标定后的真图像融合 |
| `off` | 关闭图像分支 | 消融实验 |

> 数据集**没有相机-激光外参，视频与点云时钟也不同源**（视频 15 fps、架次 2023-12-06；
> 激光时间戳为 1794xxxxxx 的相对时基）。因此默认用 `render` 模式：把点云按相机模型投影
> 渲染成伪图像，再走**同一套**图像特征与融合通路。这是工程折中，论文里对应"图像-点云
> 跨模态融合"的位置不变，接上真标定后只需换 `--vision video` 并填外参。

---

## 3. 输出

每次运行产出 `outputs/purify_<dataset>/`：

```
stats.csv          逐帧统计（点数、六类计数、剔除率、水面高度、耗时、跟踪残差）
summary.json       汇总指标
config_used.json   本次运行的完整配置
frames/*.ply       "净化前/净化后"点云（带 cls / purged 标量，可直接用 CloudCompare 打开）
figures/*.png      俯视六类着色 + 净化对比 + 侧视
```

训练产出 `outputs/semantics_weights_*.npz`、`outputs/train_history_*.json`、`outputs/train_curve.png`。

## 3.5 实测结果速览

| 架次 | 帧数 | 点数 | 剔除率 | 水面 | 植被 | 动态漂浮物 | 单帧耗时 |
|---|---|---|---|---|---|---|---|
| `6666` | 600 | 3.79 M | 17.4% | 14.4% | 1.6% | 1.5% | ~0.62 s |
| `99999` | 60 | 311 k | 24.8% | 22.9% | 0.2% | 1.7% | ~0.75 s |
| `7777` | 400 | 538 k | 8.5% | 5.9% | 0.1% | 2.5% | ~0.25 s |

![](outputs/summary_classes.png)

可核查指标（无人工标注，用物理约束检验）：结构误删率 `6666` 3.4% / `7777` 0.2%，
水面带召回 69.4% / 32.9%，相邻帧标签一致率 77.5% / 85.9%。
完整表格、类条件几何签名与局限说明见 [`docs/净化效果.md`](docs/净化效果.md)。

## 3.6 语义置信度加权特征提取（第二阶段，已完成）

曲率只说明"形状"，不说明"是谁"：水面碎波、水草同样能凑出高曲率/低面性的局部。所以
特征的权重来自语义 —— **静态构筑物置信度加权局部曲率**，三类污染物**超阈值即零权重**：

```
w = P(岸壁∪桥墩∪泊位) + 0.3·P(未知)      P(水面∪植被∪动态) ≥ 0.65  →  w = 0
得分 = 形状得分 × w        （加权 PCA：被禁止的邻居不参与法向/曲率估计）
```

| 架次 | 角/边缘 每帧 | 平面 每帧 | 角点权重 | 面点权重 | 硬禁止比例 | 特征耗时 |
|---|---|---|---|---|---|---|
| `6666` | 430.6 | 197.3 | 0.69 | 0.84 | 11.2% | 695 ms |
| `99999` | 253.6 | 88.0 | 0.69 | 0.80 | 17.3% | 423 ms |
| `7777` | 76.4 | 9.9 | 0.61 | 0.80 | 2.2% | 46 ms |

**污染物混入**：`6666` 的 8.6 万个角点里只有 **10 个**水面点（0.01%），3.9 万个面点里
**0 个**水面点；`7777` 两类都是 0。合成校验：加权 PCA 把墙面法向误差从 13.13° 压到 3.78°，
得分前 30 的角点 63% 落在真实棱线上，零权重点一个都没入选。

完整定义、参数与局限见 [`docs/特征提取说明.md`](docs/特征提取说明.md)。

---

## 3.7 晃动否决关键帧筛选（第三阶段，已完成）

四项判据打分，**晃动一票否决**，连续高扰动时自适应抬高阈值：

```
① 位移 ≥ 0.6 m 或 转角 ≥ 6°      ② 有效静态特征占比 ≥ 0.55
③ 构筑物 BEV 覆盖率 ≥ 0.30       ④ 晃动角速度 RMS ≤ 6 °/s  ← 一票否决
关键帧 = ①②③ 中至少 2 条（且必须含①）+ ④ 通过 + 间隔 ≥ 3 帧；连续 40 帧没选出 → 强制
连续 5 帧被否决 → 阈值抬到覆盖当前晃动（封顶 20 °/s）；通过后按 0.98 缓慢回落
```

| 架次 / 配置 | 帧数 | 关键帧 | 比例 | 间隔 均/最小/最大 | 晃动 RMS 均/最大 | 否决帧 |
|---|---|---|---|---|---|---|
| `6666` 默认（0.6 m/6°） | 200 | 6 | 3.0% | 38.8 / 34 / 40 | 2.54 / 4.93 °/s | 0 |
| `6666` 低速（0.25 m/2°） | 200 | 11 | 5.5% | 19.6 / 11 / 37 | 2.54 / 4.93 °/s | 0 |
| `7777` 低速 | 150 | 13 | 8.7% | 12.4 / 7 / 19 | 1.23 / 1.87 °/s | 0 |
| `99999` 低速 | 60 | 2 | 3.3% | 38.0 / 38 / 38 | 1.03 / 1.39 °/s | 0 |
| `6666` 降阈值（`--sway-max 2.2`） | 200 | 5 | 2.5% | 39.5 / 33 / **45** | 2.54 / 4.93 °/s | **57**（自适应 11 次，阈值 2.20 → 5.02 °/s） |

诚实的结论：**这三个架次水很静**（最大晃动 4.93 °/s < 6），晃动否决没有触发，关键帧
基本由位移判据或 `max_interval` 决定。把阈值压到 2.2 °/s 后：57 帧被否决、自适应上调
11 次（阈值 2.20 → 5.02 °/s），关键帧仍有 5 个（未断粮）。机制本身另由合成校验
（30 帧 15 °/s 风暴：否决后自适应恢复出帧）验证，见
[`docs/关键帧筛选说明.md`](docs/关键帧筛选说明.md)。

![关键帧时间线](outputs/keyframes_6666/figures/timeline.png)

## 3.8 激光-相机采样时间偏差（第四阶段，已完成解析部分）

外参没错、**时刻**错了：1.2 m/s + 15°/s 时，20 ms 的采样时差就让投影偏 **2.08 px**，
50 ms 偏 **5.19 px**。论文把 `τ` 与位姿、外参一起当状态，本仓库落地了它的数学核心：

```
r(τ) = π( T_cb · Exp(ξτ) · T_wb(t_L)⁻¹ · p_W ) − uv
∂r/∂τ = J_π · R_cb · R(ξτ) · ( ω × p_b + ν )        ← 闭式，无差分、无 B 样条
```

| 校验项 | 结果 |
|---|---|
| `∂r/∂τ` 解析 vs 中心差分 | 相对误差 **9.3e-08** |
| 位姿 / 外参雅可比 vs 差分 | 8.4e-08 / 1.9e-09 |
| 从 τ=0 解到真值 35 ms | 误差 **0.001 ms**，残差 RMSE 0.0001 px |
| 不补偿的代价（τ=20 ms） | 2.08 px |

消融（同一优化器，3000 点，3 个种子）：精度两者都归零，**残差计算次数 16 vs 8
（解析省一半），墙钟约 1.6 倍差距**——论文主张的是"同样精度、一半计算、没有差分步长"。

## 3.9 公开数据集 MULTIAQUA 样本（2026-12-15）

为“语义分割 / 跨模态融合”接入公开数据 MULTIAQUA：真实 LiDAR + ZED RGB + 像素级 4 类标签
（sky/water/static/dynamic）+ LiDAR–相机标定。82 帧 ZED RGB 已补齐（82/82），标注/点云全量检查，
投影深度一致性 83.6%；转换集在 `raw_data\public\MULTIAQUA_ready`，并按工程格式写入
`raw_data\LIDAR\adr1_11_radar.csv`、`videoi\adr1_11.mp4`、`camera\adr1_11_camera.json`。
82 帧 7 类规则净化剔除 36.1%；4 类跨模态训练用 80 帧有效样本、8 轮验证精度 61.2%。
样本帧不是连续时间帧、且没有原始 IMU，**只用于语义/跨模态验证，不用于 SLAM 时序或 IMU 验证**。
详见 [`docs/MULTIAQUA公开样本处理.md`](docs/MULTIAQUA公开样本处理.md)。

---

## 4. 目录

```
common/                     公共支撑：配置/IO/通用工具
  config.py                 PipelineCfg
  io/                       LidarReader（流式分帧）、ImuSeries、VideoReader、会话装配
  utils/                    se3（李群）、knn（网格哈希）、pcd（PCA/包围盒）、ply、plotstyle、cli
r01_purification/           内容 1：六类水域语义引导的点云净化
  semantics/                supervoxel / rules / fusion（网络）/ tracking / pipeline
  preprocess/               filters（门限/水面）、motion（去畸变）、calib（逐会话自检）
  priors/                   13 维点先验
  detect/                   连通域/DBSCAN 聚类与簇特征
  vision/                   相机模型、16 维图像特征、伪图像渲染
  legacy/                   已归档的泊位规则
  scripts/                  run_purify / eval_semantics / eval_deskew / export_* / stats_semantics / sync_imu
  tests/                    core / crossmodal / deskew / semantic_spatial / tracking
r02_features/               内容 2：语义置信度加权特征提取
  features/                 semantic_weight / descriptor / select / pipeline
  scripts/extract_features.py
  tests/test_features.py
r03_keyframes/              内容 3：晃动否决关键帧筛选
  frontend/keyframe.py      四项判据 + 晃动否决 + 自适应阈值
  scripts/select_keyframes.py
  tests/test_keyframe.py
r04_time_offset/            内容 4：激光-相机采样时间偏差时空联合优化
  calib/                    preint / timeoffset（预积分、残差、解析雅可比）
  scripts/                  eval_timeoffset / calib_feasibility / check_data
  tests/                    test_timeoffset / test_timeoffset_preint
r05_loop_closure/           内容 5：双门限回环与因子图
  descriptor.py             二进制-三角形拓扑描述子 + 六类语义相似度
  detector.py               几何/语义双门限回环检测（支持原路返回与消融）
  factor_graph.py           SE(2) 滑窗因子图 + Huber + LM + 边缘化/FEJ
  scripts/                  run_loop_closure（合成闭环定量实验）
  tests/                    test_loop（15 项）
r06_gnss_berth/             内容 6：GNSS 降级定位切换与近泊位输出
  monitor.py                GNSS 质量判据 + 降级状态机（带迟滞）
  fusion.py                 经纬度↔局部坐标、GNSS/SLAM 融合、近泊位事件与静态点云输出
  scripts/                  run_gnss_berth（合成遮挡-降级-回切实验）
  tests/                    test_gnss_berth（24 项）
r07_dataset/                内容 7：六类水域细粒度语义数据集构建
  acquisition/              船上采集程序（点云+视频+GNSS+IMU，Win7 SP1/Win10 工控机）
  io/multiaqua.py           MULTIAQUA 读取/标定/投影
  scripts/                  import / check / preview / train_multiaqua / train_semantics
  tests/                    acq / multiaqua / gnss / view
r08_integration/            内容 8：系统集成与实验验证
  tools/audit_repo.py       全工程编译/导入/审计
  scripts/                  ablation_vision / make_summary_fig
docs/                       技术说明与论文对照
outputs/                    运行产物（默认不纳入 Git）
```

每个 .py 的**第一段 docstring** 都按同一格式写了「职责 / 输入 / 输出 / 可调参数」，
共 67 个文件全部覆盖（`python -c ...` 可校验，见 §2 命令）。改参数或找数据路径时直接看文件头，
不需要翻文档：

```python
"""一句话职责。

输入：
  - 读哪个文件 / 哪个对象
输出：
  - 写哪个文件 / 返回什么
可调参数：
  - `名字` 默认值（作用）
"""
```

`r01_purification/`–`r08_integration/` 与 `common/` 下的包 `__init__.py` 都带同样的三行表头。

---

## 5. 与论文的对应关系

见 [`docs/论文对照.md`](docs/论文对照.md)。技术细节（先验定义、网络结构、反向传播、
水面高度估计、动态判据）见 [`docs/语义净化说明.md`](docs/语义净化说明.md)，
特征见 [`docs/特征提取说明.md`](docs/特征提取说明.md)，关键帧见
[`docs/关键帧筛选说明.md`](docs/关键帧筛选说明.md)，时间偏差见
[`docs/时间偏差补偿说明.md`](docs/时间偏差补偿说明.md)。

| 论文内容 | 状态 | 入口 |
|---|---|---|
| 内容 1 六类语义引导点云净化 | 已完成 | `r01_purification/scripts/run_purify.py` |
| 内容 2 语义置信度加权特征 | 已完成 | `r02_features/scripts/extract_features.py` |
| 内容 3 晃动否决关键帧 | 已完成 | `r03_keyframes/scripts/select_keyframes.py` |
| 内容 4 采样时间偏差时空联合优化 | **解析部分已完成**（三状态雅可比 + τ 求解；联合优化待后端） | `r04_time_offset/calib/timeoffset.py` |
| 内容 5 双门限回环 + 因子图 | 🟡 二进制-三角形拓扑描述子 + 六类语义双门限、SE(2) 滑窗因子图（LM/边缘化/FEJ）已实现；合成闭环 精确率/召回率 100%、闭合 0.639→0.003 m、消融 83.3%/90.9%→100%、边缘化 0.209 m vs 全量 0.213 m；真实回环真值未采集 | `r05_loop_closure/scripts/run_loop_closure.py` |
| 内容 6 GNSS 降级切换 / 近泊位输出 | 🟡 卫星数/DOP 质量判据 + 迟滞状态机 + 定位源切换 + 近泊位位姿与静态构筑物点云输出已实现；合成遮挡序列验证；数据无 GNSS，需真实 NMEA/CSV | `r06_gnss_berth/scripts/run_gnss_berth.py` |
| 内容 7 六类语义数据集构建 | 🟡 采集工具/MULTIAQUA 4 类公开样本与伪标签链路已具备；人工六类标注未做 | `r07_dataset/acquisition/` |
| 内容 8 系统集成与实验验证 | 🟡 单测/审计/单项实验已跑通；整船集成与实船对比未做 | `r08_integration/tools/audit_repo.py` |

**无标定 / 运行中在线标定的可行性**：见
[`docs/在线标定可行性报告.docx`](docs/在线标定可行性报告.docx)（Word，8 张表 + 2 张图）。
一句话结论：τ 可在线标（本数据 CRLB ≈ 2 ms，需一段机动航段压到 1 ms 内）；
外参部分可标（单一远岸壁存在退化方向）；内参必须离线给一次。量化依据由
`r04_time_offset/scripts/calib_feasibility.py` 生成（`outputs/calib_feasibility.json` / `.png`）。

**要补什么数据**：见 [`docs/数据需求清单.md`](docs/数据需求清单.md)（P0/P1/P2 分级 + 交付格式 + 验收线）。
数据放好后用 `python r04_time_offset\scripts\check_data.py --dataset <架次>` 体检，全绿即可进阶段 B。

---

## 6. 已知限制（如实记录）

1. **无相机-激光外参**：图像分支默认走 `render` 伪图像，接真标定前不能声称"用了真实图像"。
2. **无 GNSS**：数据里没有定位真值，SLAM 后端只能给相对轨迹；已预留 GPS 因子接口。
3. **伪标签是教师**：网络学的是规则，规则本身的偏差会传递（验证集准确率见文档记录：`docs/净化效果.md` 为 63.8%~65.7%，本次 6666 重排回归为 63.5%）。
   规则在 `r01_purification/semantics/rules.py` 中集中定义，可审计、可替换为人工标注。
4. **聚类粒度**：一簇可达数千点、跨越 50 m（整条码头岸线），所以语义单元改用 1 m 超体素；
   聚类只用于物体级统计与"岸壁 vs 泊位"的连通域跨度判据。
5. **IMU 姿态补偿不是每个架次都有效**：`7777` 的 IMU 安装角/时序与激光不一致，世界系补偿
   反而让水面更不平，流水线启动时用 `r01_purification/preprocess/calib.py` 自检并自动退回原始点云。
6. **水面高度估计**用 z 直方图峰值，近场无回波时会偏；已做 7 帧中值平滑。
7. **特征提取的得分尺度随场景变**：分位预算意味着"总选出固定比例"，空旷河段也会选出
   最不平的几个平面点当角点；`7777` 面点只有 9.9/帧（`--planar-min-score 0.30` 可到 62）。
   "其他"类占角点 52%（权重 0.3），想更保守可调 `--other-weight`。
8. **关键帧的位姿是 2D 航迹推算**（复用语义阶段的节点配准），无回环、无 IMU 预积分，
   漂移会累积；它只用于"够不够远"这条判据，不是轨迹输出。
9. **三个架次水太静**：最大晃动 4.93 °/s，低于 6 °/s 阈值，晃动否决在默认参数下从未触发；
   机制靠合成风暴（15 °/s）与降阈值实验（`--sway-max 2.2`，57 帧否决、11 次自适应）验证。
   不能声称"实测降低了多少漂移"——那需要真正有浪的航次。
10. **采样时间偏差只在合成数据上验证**：没有相机标定、没有真实像素观测，验证的是
    "解析梯度 = 差分梯度"和"能从 τ=0 解到真值"，不是实测精度；三状态联合（位姿+外参+τ）
    还缺因子图后端，当前只在标量 τ 上求解。
11. **`max_interval` 在否决期间会被突破**（实测 45 > 40）：被否决的帧不能强制成为关键帧，
    宁可间隔变长也不放高晃动帧进后端；如需严格连续，应改为"超时强制 + 打 `low_quality` 标记"。
12. **采集程序未在真机上跑过**：`r07_dataset/acquisition/` 的 Livox 解码按 SDK2 公开协议实现，首次上船需
    `--dump-packets 200` 落盘核对包布局；相机逐帧时间戳含 RTSP 传输延迟（约 100–300 ms 的系统偏差），
    这台相机没有硬件触发，τ 的绝对值只能靠后处理联合估计，不能当成毫秒级真值。
13. **GNSS 只做了接口与降级判据**：内容 6 的状态机与权重、轨迹真值评估都还没有真实 NMEA 数据驱动；
    现有三个架次完全没有 GPS。

---

## 7. 数据采集（船上，Win7 SP1 / Win10 工控机）

```bat
run_probe.bat     :: 自检所选数据：磁盘 / Livox UDP / 相机 RTSP / GNSS 串口
run_acq.bat       :: 图形界面，"开始采集 / 停止并保存"
```

- 可采齐 **点云 + 视频 + 相机逐帧时间戳 + GNSS + IMU**，也可在界面勾选只采点云/相机/GNSS/IMU
  或任意组合；未选的数据不生成文件，`session.json` 记录本次选择的 `streams`；
- **可视化界面**：左边相机实时画面，右边点云俯视图（颜色=高度），中间一行选择要采的数据，
  下方卫星数/定位质量/速度/点云体积/磁盘余量，右上角"距分段"倒计时（见 [docs/acq_gui.png](docs/acq_gui.png)）；
- **自动分段**：默认每 5 分钟切成 `<架次>`、`<架次>_p2`…，采集不断流；
- 采完立刻 `python r04_time_offset\scripts\check_data.py --dataset <架次>` 体检（列名/时基/激励/σ_τ/GNSS 质量）；
- 无硬件也能验：`python -m r07_dataset.acquisition.acq --simulate --duration 8 --raw-root D:\acq_test`；
  分开采集示例：`python -m r07_dataset.acquisition.acq --simulate --streams camera --duration 8 --raw-root D:\acq_test`。

**打包成船上双击即用**（绿色包，免装 Python）：

```bat
python r07_dataset\acquisition\make_portable.py
```

得到 `dist\USVAcq_portable\`（约 240 MB，含 Python 3.14 + numpy/opencv/Pillow/pyserial）
与同名 zip：解压到船上任意路径，双击 `启动采集.bat` 即可，不需要联网、不需要 pip。

**Win7 SP1 工控机**必须用 Python 3.8.10 单独打包（3.9+ 会缺 Win7 没有的
`api-ms-win-core-path-l1-1-0.dll`）：

```bat
C:\Python38\python.exe r07_dataset\acquisition\make_portable.py --out dist\USVAcq_portable_win7
```

Win7 包还需系统已安装 KB2999226（通用 C 运行库）；若 `build\wheels\vc_redist.x64.exe`
存在，包里会附带 `安装Win7运行库.bat` 供离线补装。详见采集程序 README。

细节（IP 配置、Livox 目的地址、防火墙、RTSP 地址、打包与故障）见
[`r07_dataset/acquisition/README.md`](r07_dataset/acquisition/README.md)；要补哪些数据见
[`docs/数据需求清单.md`](docs/数据需求清单.md)。