# 船载数据采集程序（工控机 Win7 SP1 / Win10 / Win11）

采集 **Livox Mid-360L 点云 + 海康 DS-2DF7C440MXR-D/EPC 视频 + GNSS + 内置 IMU**，
四路共用一个时钟基准，落盘格式与本仓库 `common/io` 的读取器完全兼容。
四路可以**一起采集**，也可以**只选其中一路或任意组合**（界面勾选、命令行 `--streams`、配置 `streams`）。

```
r07_dataset/acquisition/
  acq.py        主程序（命令行 / 图形界面 / 模拟自测）
  streams.py    数据路选择（点云/相机/GNSS/IMU 的开关与校验）
  probe.py      采集前自检（只检查所选数据）
  sources.py    四个采集源（UDP / RTSP / 串口 / 模拟）
  protocol.py   Livox 包解码 + NMEA 解析
  writers.py    落盘（CSV / MP4 / 元数据）
  gui.py        操作员界面
  config.json   配置文件（IP、密码、串口、分辨率）
```

---

## 1. 一分钟上手

```bat
:: 1) 自检（按 config.json 的 streams 检查所选数据；默认四路）
run_probe.bat

:: 2) 无硬件自测（8 秒，验证磁盘与格式）
python -m r07_dataset.acquisition.acq --simulate --duration 8 --raw-root D:\acq_test

:: 2') 只采相机跑 10 秒（分开采集示例）
python -m r07_dataset.acquisition.acq --simulate --streams camera --duration 10 --raw-root D:\acq_test

:: 3) 实采（图形界面，按"开始采集"；界面里勾选要采的数据）
run_acq.bat

:: 3') 实采（命令行，Ctrl+C 停止；--streams 不写默认全选）
python -m r07_dataset.acquisition.acq --config r07_dataset\acquisition\config.json
```

第一次上船，**务必先跑 `--probe`**。它会按当前 `streams` 告诉你所选数据里哪一路没通、该改什么。

界面长这样（左：相机实时画面；右：点云俯视图，颜色=高度；下：卫星/质量/速度/体积；
中间多了一行「采集数据」四个勾选框）：

![采集界面](../../docs/acq_gui.png)

> 这张图是程序自己的 `--gui-check` 截的，不是效果图：
> `python -m r07_dataset.acquisition.acq --simulate --gui --gui-check outputs\gui.png --gui-seconds 8`

**自动分段**：默认每 5 分钟切一个新架次（`config.json` 的 `split_minutes`），
文件名变成 `<架次>_p2`、`_p3`…，采集不中断、不断帧。界面上有"距分段 mm:ss"倒计时。
建议 3–5 分钟一段：单段太大不利于后续排查，也避免一次 U 盘拷贝几十 GB。

---

## 1.2 分开采集 / 一起采集

三种用法效果相同，任选其一：

**图形界面**：开始前在「采集数据」一行勾选 点云 / 相机 / GNSS / IMU。
全勾=一起采；只勾一个=单独采；任意组合都行。点「全选」可一键恢复四路。
每次点「开始采集」都按当前勾选新建一个架次；停止后可改勾选再开始。

**命令行**（`--streams` 不写时沿用 config.json；四个 `--no-*` 可再关掉某一路）：

```bat
python -m r07_dataset.acquisition.acq --streams all
python -m r07_dataset.acquisition.acq --streams lidar,gnss
python -m r07_dataset.acquisition.acq --streams camera
python -m r07_dataset.acquisition.acq --streams all --no-camera --no-gnss
python -m r07_dataset.acquisition.acq --probe --streams camera
```

**config.json**：

```json
"streams": {"lidar": true, "camera": true, "gnss": true, "imu": true}
```

要点：

- 只选部分数据时，只打开对应的数据源和写入器；**未选的数据不生成文件**。
- 点云和 IMU 都来自 Livox 的同一个 UDP。只选 IMU 时仍会监听 Livox UDP，
  但只生成 `IMU/` 文件；只选点云时不会写 IMU。
- `session.json` 里 `streams` 记录本次选择，`files` 只列出已选路。
  下游 `check_data.py` 默认按四路检查，只采部分数据时会提示缺其他路，这是正常的。
- 自检只检查所选数据；`自检.bat` 按 `config.json` 的 `streams` 检查。
- 如果勾了相机却没填 `camera_url`，或勾了 GNSS 却没填 `gnss_port` / `gnss_tcp`，
  程序会直接提示启动失败，避免生成空文件——填上对应地址或取消该路即可。

---

## 1.5 打包成免安装程序（只用绿色包）

Win10 / Win11：

```bat
python r07_dataset\acquisition\make_portable.py --out dist\USVAcq_portable
```

Win7 SP1 64 位（**必须**用 Python 3.8.10，Python 3.9 起官方不再支持 Win7）：

```bat
C:\Python38\python.exe -m pip install -r r07_dataset\acquisition\requirements_acq_win7.txt
C:\Python38\python.exe r07_dataset\acquisition\make_portable.py --out dist\USVAcq_portable_win7
```

> Win7 包不要用 Python 3.9+ 打，否则运行时会报
> `api-ms-win-core-path-l1-1-0.dll` 缺失。Win7 还需系统已安装
> KB2999226（通用 C 运行库）；安装包里的 `启动采集.bat` 会先检查。
>
> 把 VC++ 2015-2019 x64 运行库安装器保存为
> `build\wheels\vc_redist.x64.exe`，打包时会一起放进 `runtime\`，
> 缺 KB2999226 时双击 `安装Win7运行库.bat` 即可离线补装。

得到 `dist\USVAcq_portable\`（约 240 MB，含解释器与 numpy/opencv/Pillow/pyserial），
里面三个双击即可的脚本：

| 脚本 | 作用 |
|---|---|
| `启动采集.bat` | 打开上面的界面（可勾选要采的数据） |
| `自检.bat` | 按 `config.json` 的 `streams` 自检所选数据 |
| `模拟测试.bat` | 无硬件跑 8 秒，验证整包（四路模拟） |

整个文件夹拷到船上任意路径即可运行（U 盘也行，但建议**先解压到本地盘再跑**——
直接在 zip 里双击会解到临时目录，数据会丢）。`dist\USVAcq_portable_<日期>.zip`
是同一个包的压缩版，便于拷贝。

包内已包含：打包用的 Python 解释器（Win7 包用 3.8.10，Win10/11 可用更新版本）、numpy、
opencv（含 `opencv_videoio_ffmpeg`，能直接拉 RTSP）、Pillow、pyserial 3.5、
VC++ 运行库 dll。**船上不需要联网、不需要 Python、不需要 pip。**
系统前提：**Windows 7 SP1 / 10 / 11 64 位**；Win7 需先装 KB2999226。

> 不做单文件 exe：PyInstaller 要多装一套工具链、打包时容易漏 opencv 的 dll，
> 而且采集是长期驻留的程序，启动快一点没有意义——绿色包拷过去就能跑，
> 出问题还能直接改 `app\tools\acq\*.py` 复现，排障成本最低。

---

## 2. 硬件连接与网络（最容易出错的地方）

| 设备 | 默认地址 | 说明 |
|---|---|---|
| 工控机网口 | `192.168.1.50 / 255.255.255.0` | 与雷达、相机同网段，**不要用 DHCP** |
| Livox Mid-360L | `192.168.1.1xx`（看机身标签） | 数据发到主机 UDP **57000** |
| 海康相机 | `192.168.1.64` | RTSP 端口 554，账号 `admin` |
| GNSS 组合导航 | 串口 `COMx`，**115200 8N1** | 输出 `$GPCHC` / `#INSPVAX` / `#HEADINGA`，也认 GGA/RMC/GSA/GSV |

**Livox 目的地址必须设一次**：本程序只监听、不发控制命令。用 Livox 官方上位机
（Livox Viewer 2 / Livox Center）连上雷达，把「点云数据上传 / Data Destination」
设成 `192.168.1.50:57000`，并把采样率设为 10 Hz、打开 IMU 输出。设完断电重启会记住。

**防火墙**（管理员 PowerShell，一次即可）：

```powershell
New-NetFirewallRule -DisplayName "Livox UDP 57000" -Direction Inbound -Protocol UDP -LocalPort 57000 -Action Allow
New-NetFirewallRule -DisplayName "RTSP 554" -Direction Outbound -Protocol TCP -RemotePort 554 -Action Allow
```

**相机**：DS-2DF7C440MXR-D/EPC 主码流地址

```
rtsp://admin:你的密码@192.168.1.64:554/Streaming/Channels/101
```

把密码填进 `config.json` 的 `camera_url`。建议：分辨率 1280×720、帧率 15、
编码 H.264、**关闭"智能编码/H.264+"**（否则 OpenCV 解码会掉帧）。

**GNSS**：设备管理器里看是哪个 COM 口，填 `gnss_port`。若用串口服务器，填 `gnss_tcp: "192.168.1.66:9000"`。

现场装的不是普通 NMEA 接收机，而是**组合导航**（与无人船控制程序 ASV_pc 同一台）。它按帧混发四种语句，程序全部认：

| 语句 | 内容 | 说明 |
|---|---|---|
| `$GPCHC` | 航向/俯仰/横滚、经纬、ENU 三向速度、卫星数 | 主语句，10 Hz |
| `#INSPVAX` | 分号后给经纬、ENU 速度、航向 | NovAtel 风格 |
| `#HEADINGA` | 双天线航向 + 卫星数 | 只补航向，不含位置 |
| `GPS;lat;N;lng;E;heading;pitch;speed` | 船控程序往外发的 ASCII 行 | 串口被船控占用时，改从它的 socket 收（`gnss_tcp`） |

三个现场注意点：

1. **COM 口独占**：船控程序开着时那个 COM 口就被它占着，本程序打不开（自检会报"打不开 COMx"）。
   两条路：采集时先关船控；或问船控的 `ServerIP/SockPort`，用 `gnss_tcp` 收它转发的 `GPS;...` 行。
   但**船控的 socket 推送是 2 s 一次（0.5 Hz）、每个订阅端最多 20 条**，只够当粗参考，
   要 5 Hz 以上的 GPS 必须走串口。
2. **字段下标写在配置里**：`gnss_fieldmap` 默认值照船控 `LowerDevice.cs` 的实际解析写法
   （`$GPCHC` 要 ≥24 段，取 12/13/18/20；`#INSPVAX` 分号后取 2/3/6..8/11；`#HEADINGA` 取 3/12）。
   换固件后若 `lat/lon` 明显不对（自检会报"经纬度越界"），只改 `config.json`，不用改代码。
3. **速度单位在船控里是两套**：`$GPCHC` 分支直接取第 18 段（m/s，代码里 `×3.6` 被注释掉了），
   `#INSPVAX` 分支是 `√(ve²+vn²+vu²)×3.6`（km/h）。本程序统一换算成 m/s 存 `speed_mps`，
   另存一列 `speed_kmh`；船控 `GPS;` 行的单位由 `gnss_fieldmap.boat_unit` 声明（默认 `m/s`）。
   自检里若速度比雷达里程计快约 3.6 倍，就说明那条链路是 km/h，改这个键即可。

---

## 3. 安装依赖（**只有走源码路线才需要**）

> 直接用 §1.5 的绿色包 / exe，**这一节整节跳过**——依赖已经在包里了，
> 船上不需要 Python、不需要联网、不需要 pip。下面是"我要在这台机器上改代码跑"时才做的。

```bat
python -m venv .venv
.venv\Scripts\pip install -r r07_dataset\acquisition\requirements_acq.txt
```

三行依赖分别管什么：

| 包 | 用途 | 缺了会怎样 |
|---|---|---|
| `numpy` | 点云/IMU 的数组运算、CSV 批量写 | 程序起不来 |
| `opencv-python` | 拉 RTSP、解码、写 mp4 | 没视频；点云/GNSS 仍照常 |
| `pyserial` | 读串口 GNSS（NMEA） | **只有串口 GNSS 不出数**，其余三路正常；用 `gnss_tcp` 时根本不需要它 |

**"opencv-python 带 FFmpeg"** 指的是：pip 装的这个轮子里自带
`opencv_videoio_ffmpeg5xx_64.dll`，所以 `cv2.VideoCapture("rtsp://...")` 能直接解网络流，
**不需要**再单独安装 FFmpeg 程序、也不用装 VLC。换成 `opencv-python-headless` 或某些精简版
就没有这个 dll，那时只能读本地文件、拉不到 RTSP。

**"pyserial 只在用串口时需要"**：你的 GNSS 若是 USB/RS232 接到工控机的 `COMx`，就需要它；
若 GNSS 走串口服务器（`gnss_tcp: "192.168.1.66:9000"`）或这趟干脆不接 GNSS，就不用装。
它是按需导入的，缺了不会让程序崩，只会打印一行"缺 pyserial"并跳过 GNSS 那一路。

装完自查（三条都应打印版本号；FFMPEG 那行必须是 `YES`）：

```bat
.venv\Scripts\python -c "import numpy, cv2, PIL, serial; print(numpy.__version__, cv2.__version__, serial.__version__)"
.venv\Scripts\python -c "print([l for l in cv2.getBuildInformation().splitlines() if 'FFMPEG' in l][:2])"
.venv\Scripts\python -c "from serial.tools import list_ports; print([p.device for p in list_ports.comports()])"
```

Python 3.8+ 均可（Win7 用 3.8.10；本仓库分析环境实测 3.14.5）。

---

## 4. 输出文件（与管线对接）

```
<raw_root>\
  LIDAR\<架次>_radar.csv          x,y,z,power,timestamp       （10 Hz，约 100 MB/分钟）
  IMU\<架次>_imu.csv              timestamp,...,angular_velocity_*,linear_acceleration_*
  videoi\<架次>.mp4               视频
  camera\<架次>_frames.csv        frame,timestamp             （逐帧时间戳，τ 估计要用）
  GNSS\<架次>_gnss.nmea           原始语句（GPCHC/INSPVAX/HEADINGA/NMEA 全留）
  GNSS\<架次>_gnss.csv            utc,lat,lon,alt,quality,n_sat,hdop,pdop,speed_mps,
                                  course_deg,pc_time,src,heading_deg,pitch_deg,speed_kmh
  calib\<架次>.json               内参/外参模板（标定后填 fx,fy,k1,k2）
  acq_logs\<架次>_session.json    元数据：时长、计数、四路时钟偏移、本次 streams
```

> 只采了一部分数据时，上表中未选的那几路不会有文件；`session.json` 的 `files`
> 也只列已选路。用 `check_data.py` 体检时，缺路提示属正常。

采集完立刻体检：

```bat
python r04_time_offset\scripts\check_data.py --dataset <架次>
```

它会把"缺什么、激励够不够、能不能进在线标定"一次说清楚。

**容量**：点云 CSV 约 **1.5 MB/s（90 MB/分钟）**，视频 720p/15fps 约 1–2 MB/s。
10 分钟≈2 GB。低于 5 GB 时程序会告警。单次建议 **3–5 分钟一段**——
这正是 `split_minutes` 默认 5 的原因，程序会自动切成 `<架次>`、`<架次>_p2`…

---

## 5. 时间同步（决定 τ 能不能标）

四路时间来源不同，程序统一记录到 `session.json`：

- **点云**：用雷达自己的时间戳（ns），并记下 `clock_offset_wall_minus_lidar_s`；
- **视频**：每帧抓取时的 PC 墙钟（`camera/<架次>_frames.csv`），含网络传输延迟（约 100–300 ms，系统性）；
- **GNSS**：语句自带的时间（`utc` 列，`$GPCHC` 由 GPSTime 换算）+ PC 接收时刻（`pc_time`）；
- **IMU**：雷达包内时间戳（与点云同一时钟）。

后处理时先用 `camera_frames.csv` 的墙钟与 `clock_offset` 把视频对齐到雷达时基，
残余的常数偏差就是待估的 τ。**如果相机和雷达有硬件同步（PPS/触发），这个残余会小一个量级。**

---

## 6. 采集规范（直接决定能不能写论文）

1. **每段开始静置 10 s**（水面、船不动）——便于估水面高度与噪声；
2. **标定航段**：≥1 m/s 直航 + 2–3 次 ≥20 °/s 的转向（S 弯或过弯），60–120 s，
   正前方 5–30 m 有纹理岸壁/码头立面/桥墩；
3. **标定板参照段**：船头举棋盘格静止 10 s（激光+图像同时录），给外参真值；
4. 尽量避开大量动态船只；**不要对着太阳**（曝光过曝会让图像特征失效）；
5. 过桥孔、近泊位、有浪的航段各录一段（内容 5/6 要用）。

---

## 7. 常见故障

| 现象 | 原因 | 处理 |
|---|---|---|
| `probe` 报 LiDAR 无包 | 网段不对 / 没设目的 IP / 防火墙 | 先 `ping 192.168.1.1xx`，再按 §2 设置 |
| 有包但"未识别"多 | 固件数据布局不同 | `--dump-packets 200` 落盘，把包体字节数发我，我调 `protocol.py` |
| 点云帧数只有一半 | CPU 不足或 UDP 丢包 | 增大接收缓冲（已 16 MB）、关掉其他软件、网卡关"节能以太网" |
| 相机 ping 不通 / 报“打开 RTSP 超时/失败” | 工控机以太网口没设成 `192.168.1.50/24`（常见是 `169.254.x.x`） | 以太网 IPv4 设 `192.168.1.50`、掩码 `255.255.255.0`、不用 DHCP；再 ping 相机 IP |
| 相机打不开 | 密码错 / 通道号 / 智能编码 | 浏览器先能看，再用 URL；`/Streaming/Channels/102` 试子码流 |
| 视频 0 帧 | 编码是 H.265 | 相机改成 H.264；或 `video_fourcc` 改 `avc1` |
| GNSS 无数据 | 波特率 / 线序 / 未定位 / **COM 口被船控占用** | 试 115200、9600；先让接收机在室外定位；关掉船控或改用 `gnss_tcp` |
| GNSS 有行数但"经纬度越界" | 固件字段位置和默认值不一致 | 按 §3 的 `gnss_fieldmap` 调下标，用 `.nmea` 原始行对照 |
| 磁盘涨太快 | 点云 CSV 本身大 | 缩短单段时长，或换盘（`raw_root` 改到 D:/E:） |
| 界面能开但画面黑 | 采集没开始（按钮没按）/ 相机没出图 | 按"开始采集"；`probe` 里看相机是否 OK |
| 某几栏显示"未采集" | 这几路没有勾选 | 正常。要用就在「采集数据」里勾上，再点开始 |
| 界面卡顿 | 点云 10 Hz + 视频解码抢 CPU | 关掉别的程序；`preview_fps` 调低；或 `show_cloud: false` 只留视频 |
| 绿色版闪退 | 目录被移动/改名 | 保持 `python/` `site-packages/` `app/` 同级，重跑 `模拟测试.bat` 看报错 |

---

## 8. 自测（无硬件也能验）

```bat
python -m r07_dataset.acquisition.acq --simulate --duration 8 --raw-root D:\acq_test
python r04_time_offset\scripts\check_data.py --data-root D:\acq_test --dataset <上面打印的架次>

:: 只采相机/只采 IMU 也能模拟
python -m r07_dataset.acquisition.acq --simulate --streams camera --duration 2 --raw-root D:\acq_test_camera
python -m r07_dataset.acquisition.acq --simulate --streams imu --duration 2 --raw-root D:\acq_test_imu

:: 界面也能自检（跑到 6 秒自动截图后退出）
python -m r07_dataset.acquisition.acq --simulate --gui --gui-check outputs\gui.png --gui-seconds 8
```

模拟源会生成与真机同口径的点云/IMU/图像/NMEA（含 RTK↔单点的降级段），
跑完 `check_data` 应显示"数据齐、激励够"。`--streams` 只采部分数据时，不要用
`check_data` 的全四路结论去要求缺的那几路。四路一起和只采一路都通过了
`r07_dataset\tests\test_acq.py` 的自动测试。

---

## 9. 文件清单（改哪儿看哪儿）

| 文件 | 作用 |
|---|---|
| `acq.py` | 主程序：按所选数据启动/关闭源和写入器、自动分段、状态、命令行 |
| `streams.py` | 四路开关解析/校验（`all`、`lidar,camera,...`、旧 `imu` 配置兼容） |
| `sources.py` | 数据源：Livox UDP 组帧、RTSP 拉流、串口/TCP NMEA、模拟器 |
| `protocol.py` | Livox SDK2 包解码、NMEA 解析与校验 |
| `writers.py` | 落盘：点云 CSV（线程批量）、IMU、视频+逐帧时间戳、NMEA/CSV、session.json |
| `view.py` | 可视化件：俯视图栅格化（自动视野）、视频缩放、最新帧缓冲 |
| `gui.py` | 界面：视频 + 点云 + 采集数据勾选 + 状态面板 + 分段倒计时 + 截图 |
| `probe.py` | 按所选数据自检 |
| `make_portable.py` | 打绿色包（解释器 + 依赖 + 程序 + 启动脚本） |
| `config.json` | 全部可调参数（IP/密码/COM 口/分段/预览） |

测试：`python r07_dataset\tests\test_acq.py`（协议、四路一起/分开落盘）、
`python r07_dataset\tests\test_view.py`（可视化与绿色包）。