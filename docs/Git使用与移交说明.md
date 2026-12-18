# USV_SeqSLAM · Git 使用与项目移交说明

> 本文记录 2026-12-15 把 `USV_SeqSLAM` 从本地工程整理成 Git 仓库并上传 GitHub 的实际过程，  
> 同时作为下一次交接的操作手册。命令默认在项目根目录执行，PowerShell / Bash 均可按需调整。
>
> **2026-12-16 目录重排**：源码已按论文八项研究内容移到 `r01_purification/`–`r08_integration/`，公共支撑移到 `common/`；旧顶层 `usv_slam/`、`scripts/`、`tests/`、`tools/` 已移除。本文 §2、§3 保留 2026-12-15 首次入库时的历史路径说明；当前目录和回归命令以 [`README.md`](../README.md) 与 [`八个研究内容分类.md`](八个研究内容分类.md) 为准，§4 的日常命令已同步为当前新路径。

## 1. 交接信息速查

| 项目 | 内容 |
|---|---|
| 本地目录 | `C:\Users\Administrator\Desktop\USV_SeqSLAM` |
| GitHub 仓库 | <https://github.com/aixiaode1/USV_SeqSLAM> |
| 可见性 | **Private（私有）** |
| 默认分支 | `main` |
| 初始提交 | `fc3fccf` — `chore: 初始化 USV_SeqSLAM 项目并导入源码与文档` |
| 初始提交内容 | 117 个文件，约 1.3 MB（未压缩） |
| 单元测试 | 10 个测试脚本全部通过（见 §3.4） |
| 原始数据 | 不入库，仍在 `E:\pycharm project\pacp——csv\数据处理\raw_data` |
| 嵌套仓库备份 | `C:\Users\Administrator\Desktop\USV_SeqSLAM_usv_slam_nested_backup_20261215.bundle` |

> 仓库是私有的。下一任需要访问时，由仓库所有者在 GitHub  
> `Settings → Collaborators` 添加账号，或由接手人使用自己的 GitHub 账号申请权限。  
> 不要生成长期有效的个人令牌后写进代码、脚本或文档。

---

## 2. 这次实际做了什么

### 2.1 先检查“大文件”和“隐藏仓库”

工程最初没有 `.git`，但 `usv_slam/` 子目录里残留了一个独立 Git 仓库。该仓库只有一条提交  
（`0242d27 一`），没有远端，历史价值很小；如果直接提交，Git 只会把 `usv_slam` 记录成一个  
“嵌入式仓库”（gitlink），别人克隆后拿不到里面的源码。

处理方式：

1. 先把子仓库历史完整备份成 bundle；
2. 再删除 `usv_slam/.git`，只删除 Git 元数据，源码文件全部保留；
3. 用外层仓库统一管理整个工程。

备份命令：

```powershell
git -C .\usv_slam bundle create ..\..\USV_SeqSLAM_usv_slam_nested_backup_20261215.bundle --all
git -C .\usv_slam bundle verify ..\..\USV_SeqSLAM_usv_slam_nested_backup_20261215.bundle
```

确认备份完整后再删除 `usv_slam\.git`。备份文件放在桌面，**不在仓库里**；它只用于回看旧历史，  
不是运行项目所必需。

### 2.2 什么入库，什么不入库

本工程体积主要来自环境、实验结果和打包产物：

| 路径 | 大小（约） | 处理 | 原因 |
|---|---:|---|---|
| `.venv/` | 841 MB | 忽略 | 本机 Python 环境，可由 `requirements.txt` 重建 |
| `outputs/` | 868 MB | 忽略（仅保留少量文档示例） | 实验输出可用脚本重新生成 |
| `dist/` | 311 MB | 忽略 | 采集程序便携包，可由 `make_portable.py` 重建 |
| `build/`、`scripts/outputs/` | 小 | 忽略 | 构建和早期脚本临时产物 |
| `.idea/`、`__pycache__/` | 小 | 忽略 | IDE / Python 缓存 |
| `usv_slam/`、`scripts/`、`tests/`、`tools/` | 源码 | 入库 | 项目本体 |
| `docs/`、`README.md`、`requirements.txt` | 文档/依赖 | 入库 | 交接所需 |
| `config/default.json` | 配置样例 | 入库 | 下一任按本机路径修改 |

`outputs/` 中只保留 README / 文档直接引用的少量文件：

- `outputs/summary_classes.png`
- `outputs/keyframes_6666/figures/timeline.png`
- `outputs/semantics_weights_6666.npz`
- `outputs/train_curve.png`、`outputs/train_history_6666.json`
- `outputs/calib_feasibility.json`、`outputs/calib_feasibility.png`
- `outputs/timeoffset_ablation.json`

规则集中在 `.gitignore`。以后新增输出目录时，请先想清楚是否需要入库，再改忽略规则。

### 2.3 行尾和文本/二进制规则

新增 `.gitattributes`：

- `.py`、`.md`、`.json`、`.txt`、`.sh` 在仓库中统一为 LF；
- `.bat`、`.cmd`、`.ps1` 使用 CRLF（Windows 直接双击运行更稳）；
- 图片、`.npz`、`.docx`、`.ply`、`.mp4`、`.zip` 标记为 binary，避免 Git 做文本转换。

这些规则不改变代码逻辑。Windows 上首次提交时看到 “LF will be replaced by CRLF” 一类提示属于  
正常的行尾转换警告。

### 2.4 提交和上传

本地提交：

```powershell
git init -b main
git add -A
git status --short
git commit -m "chore: 初始化 USV_SeqSLAM 项目并导入源码与文档"
```

GitHub 上创建仓库时：

- 仓库名 `USV_SeqSLAM`；
- **Private**；
- 不勾选 “Add a README / .gitignore / license”（避免与本地文件冲突）。

本次是通过本机保存的 GitHub 凭据调用 GitHub REST API（`POST /user/repos`）创建；网页上  
“New repository” 是等价操作。令牌只从 Windows 凭据管理器读取，不写入仓库，也不写进命令历史。

然后：

```powershell
git remote add origin https://github.com/aixiaode1/USV_SeqSLAM.git
git push -u origin main
```

---

## 3. 本次操作的完整流程（可复现）

### 3.1 进入项目并确认起点

```powershell
Set-Location C:\Users\Administrator\Desktop\USV_SeqSLAM
Test-Path .git
git status
```

本次开始时 `.git` 不存在，但 `usv_slam\.git` 存在。先按 §2.1 备份并删除嵌套仓库。

### 3.2 写入忽略规则和行尾规则

在项目根目录创建：

- `.gitignore`：忽略 `.venv`、`outputs`、`dist`、`build`、`scripts/outputs`、缓存、日志和敏感文件；
- `.gitattributes`：固定文本行尾，标记二进制文件。

`.gitignore` 对 `outputs/` 使用“先全部忽略，再逐个放行”的写法。放行示例：

```gitignore
outputs/*
!outputs/summary_classes.png
!outputs/semantics_weights_6666.npz
```

修改规则后先检查实际会被忽略什么：

```powershell
git check-ignore -v .venv\pyvenv.cfg outputs\purify_6666\stats.csv
git status --short
```

### 3.3 初始化仓库并审阅暂存区

```powershell
git init -b main
git add -A
git status --short
git diff --cached --stat
```

重点确认：

- 没有 `.venv/`、`dist/`、`build/`；
- 没有 `outputs/` 下的大型帧目录；
- 没有 `usv_slam/.git` 或 gitlink；
- 没有 `.env`、真实密码、个人令牌。

本次暂存结果是 117 个文件、16574 行新增。

### 3.4 提交前跑检查

先做语法编译检查：

```powershell
.\.venv\Scripts\python.exe -m compileall -q usv_slam scripts tests tools
```

再跑测试（每个脚本直接运行，退出码 0 表示通过）：

```powershell
$tests = @(
  'test_core.py', 'test_deskew.py', 'test_tracking.py', 'test_features.py',
  'test_keyframe.py', 'test_timeoffset.py', 'test_gnss.py',
  'test_semantic_spatial.py', 'test_acq.py', 'test_view.py'
)
foreach ($t in $tests) {
  Write-Host "=== $t ==="
  .\.venv\Scripts\python.exe (Join-Path tests $t)
  if ($LASTEXITCODE -ne 0) { throw "$t failed" }
}
```

本次结果：

| 测试 | 覆盖内容 | 结果 |
|---|---|---|
| `test_core.py` | SE3、GraphSAGE、GAT、kNN 数值梯度 | PASS |
| `test_deskew.py` | 合成场景去畸变 | PASS |
| `test_tracking.py` | 动态漂浮物跟踪 | PASS |
| `test_features.py` | 语义加权特征与硬禁止 | PASS |
| `test_keyframe.py` | 关键帧判据、晃动否决、自适应阈值 | PASS |
| `test_timeoffset.py` | 时间偏差雅可比与求解 | PASS |
| `test_gnss.py` | GNSS 解析与落盘 | PASS |
| `test_semantic_spatial.py` | 空间一致性（需要原始数据） | PASS |
| `test_acq.py` | 采集链路模拟与文件结构 | PASS |
| `test_view.py` | 视图工具与绿色包结构 | PASS |

> `test_semantic_spatial.py` 会读取原始点云数据；新机器上如果还没恢复数据，先跳过这一项，  
> 不要在无数据情况下把失败误判成代码回归。`test_acq.py` 会写 `outputs/_acq_test/`，已被忽略。

### 3.5 提交

```powershell
git add -A
git commit -m "chore: 初始化 USV_SeqSLAM 项目并导入源码与文档"
```

提交后核对：

```powershell
git log -1 --format='%H%n%an <%ae>%n%ad%n%s' --date=iso
git status --short --branch
```

本次初始提交哈希为 `fc3fccf45cfa67b89ced4ae8acf224106ab194d2`。

### 3.6 上传到 GitHub 并验证

```powershell
git remote add origin https://github.com/aixiaode1/USV_SeqSLAM.git
git push -u origin main
```

验证：

```powershell
git remote -v
git status -sb
git log --oneline --decorate -5
git ls-remote --heads origin
```

`git status -sb` 应显示 `## main...origin/main`，且没有未提交文件。  
浏览器打开 <https://github.com/aixiaode1/USV_SeqSLAM> 应能看到 `main` 分支和提交记录。

---

## 4. 下一任如何接手

### 4.1 拿到仓库

仓库是私有的，先让所有者在 GitHub  `Settings → Collaborators` 里添加接手人账号。然后：

```powershell
git clone https://github.com/aixiaode1/USV_SeqSLAM.git
Set-Location USV_SeqSLAM
```

不想加协作者时，也可以由接手人生成自己的 GitHub PAT（只选必要的仓库权限，设置较短有效期），  
在 clone/push 时由 Git 提示输入；不要把 PAT 写进 `remote` URL，也不要提交到仓库。

### 4.2 重建 Python 环境

原开发环境是 Windows + Python 3.14.5 + PyCharm；`.venv` 没有入库：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果本机系统代理不通，可按 README §2 的说明使用清华镜像并设置 `NO_PROXY`。  
`open3d` 和 `plotly` 在 requirements 中是可选依赖，不装也能跑主流程。

### 4.3 恢复原始数据

代码不包含原始点云、IMU、视频。当前原始数据在：

```text
E:\pycharm project\pacp——csv\数据处理\raw_data
```

要求至少有：

```text
raw_data/
  LIDAR/<架次>_radar.csv
  IMU/<架次>_imu.csv
  videoi/...              （只有启用 --vision video 时才需要）
```

下一任可把数据继续放在 E 盘同名路径，或者修改：

- `config/default.json` 的 `data_root`；
- `r*/scripts/*.py` 顶部当前指向 E 盘的 `DATA_ROOT` / `IN_*` 常量；
- `r07_dataset/acquisition/config.json` 的 `raw_root`。

查找本机路径硬编码：

```powershell
Select-String -Path config\default.json,r*\scripts\*.py,r07_dataset\acquisition\config.json -Pattern 'E:\\pycharm|C:\\Users'
```

仓库里的 `config/default.json` 是样例配置，不保证新机器的绝对路径存在。

### 4.4 验证环境和数据

```powershell
.\.venv\Scripts\python.exe -m compileall -q common r01_purification r02_features r03_keyframes r04_time_offset r05_loop_closure r06_gnss_berth r07_dataset r08_integration
.\.venv\Scripts\python.exe r01_purification\tests\test_core.py
.\.venv\Scripts\python.exe r01_purification\tests\test_deskew.py
```

确认原始数据到位后，再按 §3.4 跑全量测试。  
实际跑一个最小流程可参考 README §2：

```powershell
.\.venv\Scripts\python.exe r01_purification\scripts\run_purify.py --dataset 6666 --frames 20
```

输出会落在 `outputs/purify_6666/`，该目录默认不入库。

---

## 5. 日常开发与提交

```powershell
# 每天开始前先同步
git pull --rebase origin main

# 修改后查看状态和差异
git status
git diff

# 只提交本次相关的文件
git add <文件或目录>
git commit -m "fix: 修正水面高度估计在近场无回波时的偏差"
git push
```

约定：

- 提交信息建议带类型前缀：`feat:` 新功能、`fix:` 修复、`docs:` 文档、`test:` 测试、`chore:` 构建/杂项；
- 一次提交只做一个主题，方便回滚和代码审查；
- 提交前确认 `git status` 里没有 `.venv/`、`outputs/` 大型结果、真实密码或令牌；
- 数据、模型和长视频不要直接进 Git。GitHub 对单文件有 100 MB 限制，超限文件应走网盘 / Release / 数据仓库；
- 当前没有使用 Git LFS。

---

## 6. 下次移交清单

- [ ] 本地 `git status` 干净，所有需要移交的改动已提交；
- [ ] `git push` 成功，GitHub 网页能看到最新提交；
- [ ] 涉及运行方式/参数/数据格式的改动，同步更新 README 或 `docs/`；
- [ ] 跑一遍 `compileall` 和相关测试，记录失败项及原因；
- [ ] 确认原始数据已单独交接（本项目不会随 Git 仓库带上原始数据）；
- [ ] 确认相机口令、GitHub 令牌等敏感信息没有进入仓库；
- [ ] 确认接手人已被加入 GitHub 协作者，或有可用的克隆方式；
- [ ] 需要留档时，另外备份 `outputs/`、`.venv/` 和船上采集包（这些不在 Git 里）；
- [ ] 大版本节点可打 tag：

```powershell
git tag -a v0.1.0 -m "第一阶段：语义净化、特征、关键帧与时间偏差"
git push origin v0.1.0
```

---

## 7. 离线打包移交（没有 GitHub 访问时）

GitHub 不是唯一渠道。用 `git bundle` 可以把完整历史打成一个文件：

```powershell
git bundle create ..\USV_SeqSLAM_20261215.bundle --all
git bundle verify ..\USV_SeqSLAM_20261215.bundle
```

对方收到后：

```powershell
git clone USV_SeqSLAM_20261215.bundle USV_SeqSLAM
```

如果对方已有仓库，也可以把 bundle 当远端抓取：

```powershell
git fetch USV_SeqSLAM_20261215.bundle main:refs/remotes/bundle/main
```

> 离线包只包含 Git 仓库内容（源码、文档、已入库的少量示例），不包含 `.venv`、完整 `outputs` 和  
> 原始数据；这些仍需另外拷贝。

---

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `Repository not found` 或 GitHub 返回 404 | 仓库是私有的、账号没有权限，或 remote URL 写错。先确认协作者权限，再检查 `git remote -v` |
| `Authentication failed` / 403 | Windows 凭据失效或 PAT 权限不足。重新登录 GitHub，或在 Git Credential Manager 中更新凭据 |
| `push` 被拒绝（non-fast-forward） | 远端有新提交。先 `git pull --rebase origin main`，解决冲突后再 push |
| 把 `.venv` 或 `outputs` 误加入了暂存区 | `git restore --staged <路径>`；确认 `.gitignore` 后重新 `git status` |
| 克隆后没有 `outputs/summary_classes.png` 等示例图 | 说明首次提交时该文件未放行；检查 `.gitignore` 的 `!` 规则并 `git add -f` 后提交 |
| 克隆后 `test_semantic_spatial.py` 失败 | 该测试依赖原始数据；先恢复 `raw_data` 并检查 `config/default.json` |
| 新机器上直接跑 `.venv\Scripts\python.exe` 报找不到 | `.venv` 不入库，需按 §4.2 重建 |
| 行尾出现 `M` 但内容没变 | 行尾规则 / `core.autocrlf` 差异。`git diff --ignore-space-at-eol` 确认内容，必要时统一 `.gitattributes` |
| 误把真实相机密码写进 `r07_dataset/acquisition/config.json` | 该文件在版本控制中，提交前必须改回 `PASSWORD` 占位符，或用命令行参数临时传入 |
| 出现“embedded git repository”警告 | 某个子目录里有独立 `.git`。先备份该子仓库，再删除它的 `.git`，然后重新 `git add` |

---

## 9. 维护约定

- 每次改变数据路径、输出结构或启动命令，同时更新 README 对应小节；
- 技术说明放在 `docs/`，操作手册放在根目录或 `docs/`，不要只留在聊天记录里；
- 文档里的路径优先写相对路径；必须写绝对路径时标明“本机配置，需修改”；
- 交接前最后一步永远是：`git status`、`git log --oneline -5`、`git remote -v`、GitHub 网页各确认一次。
