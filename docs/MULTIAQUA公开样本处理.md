# MULTIAQUA 公开样本处理记录（2026-12-15，ZED RGB 82/82）

## 1. 选型与来源

为“语义分割 / 跨模态融合”补一套**真实 LiDAR + RGB + 像素级语义标签 + 相机标定**的公开数据，
选 MULTIAQUA：它同时提供 LiDAR 点云、ZED RGB、逐像素语义标签，以及 LiDAR–ZED 外参，
不需要先用规则拼 7 类伪标签，正好能验证“图像标签 → LiDAR 点 / 超体素”的跨模态链路。

- 官网：<https://lmi.fe.uni-lj.si/en/MULTIAQUA/>
- 论文：<https://arxiv.org/abs/2512.17450>
- 本次用的样本：<https://data.lmi.link/datasets/MULTIAQUA_full_sample.zip>（约 1.2 GB）
- 完整数据 <https://data.lmi.link/datasets/MULTIAQUA_full.zip>（约 45.9 GB）、夜间 <https://data.lmi.link/datasets/MULTIAQUA_night.zip>（约 11.1 GB）；本工程只用 sample，没有下载完整数据。
- 2026-12-15 已把 sample 的 **82 帧 ZED RGB** 补齐；`depth` 仍只有 1 帧，`stereo/thermal/polarization` 未拉取。
- 许可与使用条款以官网/数据发布方为准；本记录只覆盖工程接入和验证。

样本解压目录：
`E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_full_sample`

## 2. 样本实测结果

### 2.1 帧数、类别和命名

样本只有**一个序列** `adr1_11`，共 **82 帧**带标注帧。源标签是 uint8 单通道 PNG，
尺寸 `2208×1242`。官方 viewer 的较新类别表还定义了 `5=Water hole / 6=Ignore / 7=Recording boat`，
本次样本的标注图实际用到 `0–4`；读取器把 `5–7` 也按忽略处理：

| 源 ID | 含义 | 本工程 4 类 |
|---|---|---|
| 0 | ignore / recording boat | -1 |
| 1 | static obstacle | 2 |
| 2 | dynamic obstacle | 3 |
| 3 | water | 1 |
| 4 | sky | 0 |
| 5–7 | 新表扩展类（本样本未见） | -1 |

`point_labels` 的约定是 `-1=ignore/outside, 0=sky, 1=water, 2=static, 3=dynamic`；
它与工程原来的 7 类（0 其他、1 水面、2 岸壁、3 桥墩、4 泊位、5 植被、6 动态漂浮物）
**不是同一套标签**。后者仍然由规则教师产出；MULTIAQUA 只有水面和动态类能直接对上，
静态障碍不能拆成岸壁/桥墩/泊位/植被。因此本次训练的 4 类权重是独立实验，不冒充 7 类语义净化权重。

### 2.2 时间不是连续帧（重要）

帧名尾号每次递增 50，但**不能把尾号当毫秒**。用 `data/GPSIMU` 的 `timestamp1` 计算：

- 段内相邻样本帧的 GPS 时间差：**3.31–5.83 s，中位 3.38 s**；
- 三处跨段跳变：**73.4 s / 80.43 s / 114.38 s**；
- 82 帧总跨度：**546.34 s**。

段内尾号 +50 与中位 3.38 s 的间隔大致符合“源视频 15 fps 下隔 50 帧取一帧”，
但无论源视频帧率如何，样本都不是连续时间帧。转换器只把它们**按顺序重排成 10 Hz**
（`frame_dt=0.1 s`）用于语义/跨模态实验，**不能用于真实 SLAM 时序、激光-相机时间同步或 IMU 预积分验证**。

此外，样本的 `GPSIMU` 是定位/姿态记录，**没有原始陀螺仪和加速度计**。
前面按论文 B 做的 IMU 预积分、时延估计、晃动自适应，在本样本上无法做真实数据验证。

### 2.3 LiDAR、投影和深度一致性

LiDAR 每帧一个 `.npy`，float32，形状 `(N,4)`，四列是 `(x, y, z, power)`。
按工程 `LidarReader` 的口径，只保留有限且 `x/y/z` 不全为 0 的点；
82 帧共 **213,998 个有效点**，其中 **96,869 个**落入 ZED 画面。
单帧有效点数 2–6,182，点云分布很不均匀（例如 `adr1_11_001000` 只有 2 个有效点、0 个落入画面）。

原始 `.npy` 中大量行的 `xyz=0` 但 `power` 非零。这里没有给这些行赋语义，也不把它们当有效点；
保留下来的点在投影和深度上都自洽，说明该过滤口径可用于语义实验。零坐标行是否有额外物理含义，
需要向数据方确认或用官方 challenge 的预处理脚本核对。

标定和投影：

- `calibration/zed.yaml`：`imageSize [2208, 1242]`，`fx=fy=1365.43274`，
  `cx=1094.44934`，`cy=624.207886`，`distCoeffs` 全 0，水平 FOV ≈ 77.91°；
- `calibration/lidar_zed.yaml`：`p_cam = R @ (C @ p_lidar) + T`，读取器合成
  `R_cam_lidar = R @ C`、`t_cam_lidar = T`；
- 投影取整用 `floor`（与官方 viewer 约定一致）；不在画面内/相机后的点为 -1。

用一个有 depth 的帧做几何自检：`adr1_11_008500` 的 ZED depth 与 LiDAR 深度相比，
**2,485 / 2,971 个点（83.6%）落在 ±10% 内，帧内中位深度比 0.972**。
样本只下载了这一帧 depth，所以深度验证是“单帧强验证”，不是全量统计。

投影后 4 类点标签（82 帧合计）：

| 类别 | 点数 | 占落入画面点 |
|---|---:|---:|
| sky | 2,124 | 2.19% |
| water | 9,860 | 10.18% |
| static | 39,964 | 41.26% |
| dynamic | 44,921 | 46.37% |
| 合计 | 96,869 | 100% |

点级类别占比是 LiDAR 采样后的占比，不是像素占比；LiDAR 回波对船体/构筑物更敏感，
动态点占比高于像素占比并不矛盾。标注本身的语义正确性仍以数据发布方为准；
本次只验证了投影几何（图像位置、深度）和标签搬运链路。
**MULTIAQUA 给的是像素级标签；本工程的点级标签是投影搬运，不是独立的 3D 真值。**
因此点级 accuracy 只能按这套投影标签评价，不能等价于真实三维语义精度。

### 2.4 工程默认门限不适配开放水面

工程 `gate.r_max` 默认 70 m。样本的开放水面点常在约 84 m 总距离（约 64–68 m 深度），
默认门限会把 `adr1_11_000800/001200` 这类稀疏帧全部过滤掉。
给 `run_purify.py` 和训练脚本显式传 `--r-max 120` 后：
- 82 帧 `run_purify` 全部产出节点，共 **167,133** 个门内点；
- 4 类训练的 80 帧样本（2 帧节点数 <5 被跳过，见 §4.3）共 **20,174** 个带标签节点。

**接 MULTIAQUA 时建议显式写 `--r-max 120`**，不要静默使用 70 m 默认值。

## 3. 工程接入

新增/修改的文件：

| 文件 | 作用 |
|---|---|
| `r07_dataset/io/multiaqua.py` | 读 MULTIAQUA：标定 YAML 解析、相机模型、标签映射、LiDAR 过滤、标签投影 |
| `r07_dataset/scripts/import_multiaqua.py` | 转工程布局：LiDAR CSV + mp4 + 相机 JSON + 图像/标签拷贝 + `frames.csv` |
| `r07_dataset/scripts/check_multiaqua.py` | 全 82 帧投影统计和 depth 自检，输出 JSON/CSV |
| `r07_dataset/scripts/train_multiaqua.py` | 4 类真实 RGB + LiDAR 跨模态监督训练 |
| `r01_purification/semantics/pipeline.py` | 从 `cfg.vision.extrinsics` 加载相机 JSON；缺失直接报错 |
| `r01_purification/scripts/run_purify.py` | 新增 `--data-root`、`--extrinsics`、`--r-max` |
| `r07_dataset/tests/test_multiaqua.py` | 标定解析、投影/映射、LiDAR 过滤、配置相机加载、合成时间分窗 6 项测试 |

样本 82 帧 ZED RGB 已补齐（82/82），`import_multiaqua.py` 默认选“标注 + LiDAR + ZED”齐全的帧，当前转换集为 **82 帧**：

- 完整转换集：
  `E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready`
  含 `LIDAR/adr1_11_radar.csv`（82 帧、213,998 个有效点）、`videoi/adr1_11.mp4`（82 帧、10 fps）、
  `calibration/adr1_11_camera.json`、`images/`、`annotations/`、`point_labels/`、
  `frames.csv`、`summary.json`。CSV 的 `label/instance` 留空，避免和工程 7 类规则标签混淆。
- 按工程 `raw_data` 标准入口另存：
  - `raw_data\LIDAR\adr1_11_radar.csv`
  - `raw_data\videoi\adr1_11.mp4`
  - `raw_data\camera\adr1_11_camera.json`
  样本没有原始 IMU，因此不生成 `IMU\adr1_11_imu.csv`。

时间戳口径：MULTIAQUA 不是连续帧，转换器只用等间隔合成时间做语义实验。首帧点时间为 0，
后续帧放在 `(i+0.01)*frame_dt` 的帧窗内部，使 `LidarReader` 的 `floor` 分组严格一帧一窗；
初版 `idx*0.1` 曾因 `4.3/0.1=42.999...` 把第 43、81 帧并入前帧，现已修复并加回归测试。
**这些合成时间不可用于真实同步/IMU 实验。**

`raw_data\public\MULTIAQUA_full_sample` 仍保留 82 帧标注/LiDAR/GPSIMU 和已补齐的 ZED RGB；
`depth` 只有 1 帧，`stereo/thermal/polarization` 等其他传感器未拉取。

## 4. 跑通结果

### 4.1 投影统计（82 帧）

`r07_dataset/scripts/check_multiaqua.py` 的输出：

- 有效 LiDAR 点 **213,998**，落入画面 **96,869**；
- 4 类点标签和占比见 §2.3；
- `adr1_11_008500` depth 自检 **83.6% / 中位 0.972**；
- 产物：`outputs/multiaqua_projection_stats.json`、`outputs/multiaqua_projection_stats.csv`。

### 4.2 82 帧的语义净化链路

`run_purify.py --r-max 120 --vision video` 在 82 帧转换集上成功：

- 82 帧、分布门内点 **167,133**；剔除 **60,343（36.1%）**；
- 工程 7 类统计（泊位 0）：其他/保留 70,036、水面 10,953、岸壁 36,540、桥墩 214、植被 22,770、动态漂浮物 26,620；
- 平均节点数 455.6，耗时 46.9 s（571.7 ms/帧）；
- 输出：`outputs/purify_multiaqua/`；此前 8 帧子集结果保留在 `outputs/purify_multiaqua_8frame/`。

注意：这一步用的是工程原有的**规则教师 + 7 类净化**，不是 MULTIAQUA 的 4 类网络。
它验证的是真实 MULTIAQUA 点云能进现有处理链路；4 类监督结果在 §4.3。

### 4.3 4 类跨模态监督（82 帧）

`r07_dataset/scripts/train_multiaqua.py --epochs 8 --batch-frames 4 --r-max 120 --modality real`：

- 82 帧中有 2 个极稀疏帧 `adr1_11_000950`、`adr1_11_001000`（分别 2、1 个超体素）因 `<5` 被训练脚本跳过；
  实际构建 **80 帧**样本；全部 82 帧的标签/点云仍在转换集中。
- 80 帧共 **20,174 个带标签超体素节点**，类别频率：sky 932 / water 2,054 / static 6,722 / dynamic 10,466。
- 按帧 80/20、seed 7：训练 64 帧、验证 16 帧；验证集 **3,811** 个带标签节点。
- 训练 8 轮：train acc 44.9% → 62.5%；val loss 1.200 → 0.918；
  - 最优 epoch 8：**val acc 61.2%（2,333/3,811）**；
  - 分类别 recall：sky 40.5%（70/173）、water 35.7%（149/417）、static 71.5%（804/1,124）、dynamic 62.5%（1,310/2,097）；
  - 宏平均 recall **52.5%**；混淆矩阵见 `outputs/multiaqua_train_history.json`。
- 产物：`outputs/semantics_weights_multiaqua.npz`、`outputs/multiaqua_train_history.json`。

8 个 epoch 下 val loss 仍在下降，天空/水面召回明显偏低；这 82 帧结果说明读取、投影、
标签投票、手写反向传播和保存链路可用，**不是最终精度，也不能把 4 类权重直接当工程 7 类权重**。

## 5. 限制与下一步

1. **ZED RGB 82/82 已齐，其他传感器未全量**：本次按“语义分割/跨模态”需要补的是 ZED RGB；
   `depth` 仍只有 1 帧，`stereo/thermal/polarization` 未拉取；4 类训练实际用 80 帧
   （2 帧节点数 <5 跳过）。完整 45.9 GB 数据仍需另行下载。
2. **时间不连续、无原始 IMU**：样本不能用于论文 B 的 IMU 预积分/时延/晃动验证，也不能用于
   真实 SLAM 回放；这些仍需自有 `6666/7777/99999` 架次或完整 MULTIAQUA。
3. **标签体系不同**：4 类（sky/water/static/dynamic）不能直接当工程的 7 类净化标签；
   目前只在水面和动态类上可直接对应，静态类需另行拆分，不能静默映射。
4. **LiDAR 稀疏/零坐标行**：有效点 2–6,182/帧；`xyz=0, power≠0` 行的物理含义待向数据方确认；
   建议完整数据上用官方预处理脚本交叉核对。
5. **类别不平衡、精度仍有限**：80 帧验证 61.2%、宏 recall 52.5%；sky/water recall 40.5%/35.7%，
   模型偏向 static/dynamic；8 轮未收敛，不能当作最终精度。
6. **合成时间戳并帧已修复**：`idx*0.1` 的浮点边界曾让第 43、81 帧并入前一帧；已改为帧窗内部时间，
   82 帧转换集当前一帧一窗；回归测试为 `r07_dataset/tests/test_multiaqua.py` 的第 6 项。

复现命令（最终 82 帧）：

```powershell
python r07_dataset\scripts\check_multiaqua.py
python r07_dataset\scripts\import_multiaqua.py --sample "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_full_sample" --out "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready"
# 重新导入后同步工程标准入口（本次已同步）
Copy-Item "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready\LIDAR\adr1_11_radar.csv" "E:\pycharm project\pacp——csv\数据处理\raw_data\LIDAR\adr1_11_radar.csv" -Force
Copy-Item "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready\videoi\adr1_11.mp4" "E:\pycharm project\pacp——csv\数据处理\raw_data\videoi\adr1_11.mp4" -Force
Copy-Item "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready\calibration\adr1_11_camera.json" "E:\pycharm project\pacp——csv\数据处理\raw_data\camera\adr1_11_camera.json" -Force
python r01_purification\scripts\run_purify.py --dataset adr1_11 --data-root "E:\pycharm project\pacp——csv\数据处理\raw_data" --frames 82 --vision video --video "E:\pycharm project\pacp——csv\数据处理\raw_data\videoi\adr1_11.mp4" --extrinsics "E:\pycharm project\pacp——csv\数据处理\raw_data\camera\adr1_11_camera.json" --r-max 120 --out outputs/purify_multiaqua --save-plays 1
python r07_dataset\scripts\train_multiaqua.py --ready "E:\pycharm project\pacp——csv\数据处理\raw_data\public\MULTIAQUA_ready" --epochs 8 --batch-frames 4 --r-max 120 --modality real
```

验收：

- `r07_dataset/tests/test_multiaqua.py` **6/6** 通过；
- 全工程 13 个测试文件全部通过（含原有 12 个）；
- `r08_integration/tools/audit_repo.py` **45 条关键实现全部在位**，94 个模块导入，编译/配置/装配/实跑全部通过；
- 82 帧投影 213,998 有效点 / 96,869 落入画面，depth 自检 83.6%；`run_purify` 82 帧，
  4 类训练 80 帧、验证 61.2%。
