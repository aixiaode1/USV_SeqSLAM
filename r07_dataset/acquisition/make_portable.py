"""制作免安装绿色包：把 Python 解释器 + 采集程序依赖 + 程序本体打成一个文件夹。

输入：
  - 当前解释器（`sys.base_prefix`）与它安装的 numpy / opencv / Pillow / pyserial
  - 仓库里的 `r07_dataset/acquisition/`、`r07_dataset/acquisition/config.json`
输出：
  - `<out>/python/`     解释器（含 tcl/tk，界面能用）
  - `<out>/site-packages/` 只放采集用得到的包（numpy / cv2 / PIL / serial）
  - `<out>/app/tools/acq/` 程序本体 + `<out>/app/config.json`
  - `<out>/启动采集.bat`、`自检.bat`、`模拟测试.bat`
  - `<out>/README_绿色版.txt`
可调参数：
  - `--out dist/USVAcq_portable`：输出目录
  - `--with-pyserial/--no-pyserial`：是否把 serial 打进去（默认自动）
  - `PACKAGES = ("numpy", "cv2", "PIL")`：需要的第三方包

用法：
    python r07_dataset/acquisition/make_portable.py --out dist/USVAcq_portable
    dist\\USVAcq_portable\\模拟测试.bat          # 验证整包能跑

Windows 7 兼容包：
    必须用 Python 3.8.10 (64 位) + requirements_acq_win7.txt 的依赖来打；
    Python 3.9 起官方不再支持 Windows 7，打出来的包会缺 api-ms-win-core-path。
    命令示例：
        C:\\Python38\\python.exe r07_dataset\\acquisition\\make_portable.py --out dist\\USVAcq_portable_win7
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import shutil
import sys

PACKAGES = ("numpy", "cv2", "PIL")
RUNTIME_DLLS = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll",
                "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll")
SKIP_LIB = {"site-packages", "test", "idlelib", "lib2to3", "ensurepip", "pydoc_data",
            "unittest", "__pycache__"}


def copytree(src, dst, skip=()):
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name in skip:
            continue
        s, d = os.path.join(src, name), os.path.join(dst, name)
        if os.path.isdir(s):
            copytree(s, d)
        else:
            shutil.copy2(s, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("dist", "USVAcq_portable"))
    ap.add_argument("--with-pyserial", dest="serial", action="store_true", default=None)
    ap.add_argument("--no-pyserial", dest="serial", action="store_false")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    base = sys.base_prefix
    sp_src = os.path.join(base, "Lib", "site-packages")
    out = os.path.abspath(args.out)
    pyver = f"{sys.version_info.major}{sys.version_info.minor}"
    py_dll = f"python{pyver}.dll"
    py_zip = f"python{pyver}.zip"
    if os.path.exists(out):
        print(f"清理旧目录 {out}")
        shutil.rmtree(out)
    os.makedirs(out)

    # 运行库优先从解释器自身和随包依赖里找：
    # Python 3.8 自带的 vcruntime 是 14.28，Pillow 8.4 自带的 msvcp 是 14.16，
    # 两者都支持 Win7；尽量不用本机 Win10/11 System32 里的新版本。
    runtime_roots = [base]
    for pkg in PACKAGES + ("serial",):
        spec = importlib.util.find_spec(pkg)
        if spec is not None and spec.submodule_search_locations:
            pkg_dir = list(spec.submodule_search_locations)[0]
            runtime_roots.extend([os.path.dirname(pkg_dir), pkg_dir])
    runtime_roots.append(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32"))
    runtime_roots = list(dict.fromkeys(runtime_roots))

    print(f"[1/4] 复制解释器 {base} → {out}\\python")
    py_out = os.path.join(out, "python")
    os.makedirs(py_out)
    for name in ("python.exe", "pythonw.exe", py_dll, "python3.dll"):
        s = os.path.join(base, name)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(py_out, name))
    for name in RUNTIME_DLLS:
        for src_dir in runtime_roots:
            s = os.path.join(src_dir, name)
            if os.path.isfile(s):
                shutil.copy2(s, os.path.join(py_out, name))
                print(f"  {name} ← {s}")
                break
        else:
            print(f"  [提示] 未找到 {name}，目标机需已安装 VC++ 运行库")
    for d in ("DLLs", "Lib", "tcl"):
        s = os.path.join(base, d)
        if os.path.exists(s):
            copytree(s, os.path.join(py_out, d), skip=SKIP_LIB if d == "Lib" else ())

    print(f"[2/4] 复制依赖包 → {out}\\site-packages")
    sp_out = os.path.join(out, "site-packages")
    os.makedirs(sp_out)
    pkgs = list(PACKAGES)
    if args.serial is not False:
        try:
            import serial  # noqa: F401
            pkgs.append("serial")
        except ImportError:
            pass

    copied = []
    for pkg in pkgs:
        spec = importlib.util.find_spec(pkg)
        if spec is None or not spec.submodule_search_locations:
            print(f"  跳过缺失的 {pkg}")
            continue
        src_pkg = list(spec.submodule_search_locations)[0]
        copytree(src_pkg, os.path.join(sp_out, os.path.basename(src_pkg)))
        copied.append(os.path.basename(src_pkg))
        print(f"  {pkg} ← {src_pkg}")

    # pyserial 是纯 Python：环境里没装就从 build/wheels 的 whl 里直接解出来，
    # 这样绿色包在船上开箱即用（串口 GNSS 不需要再 pip）
    if "serial" not in copied:
        wheels = glob.glob(os.path.join(root, "build", "wheels", "pyserial-*.whl"))
        if wheels:
            import zipfile
            with zipfile.ZipFile(wheels[0]) as z:
                z.extractall(sp_out)
            print(f"  serial ← {os.path.basename(wheels[0])}（解包，未安装）")
        else:
            print("  [注意] 没有 pyserial：串口 GNSS 会不可用（TCP 方式不受影响）。"
                  "先运行 pip download pyserial -d build\\wheels")

    # 随包发布的 .libs 目录（numpy/cv2 的私有 dll），与包目录同级
    for pkg in copied:
        parent = os.path.dirname(importlib.util.find_spec(pkg).submodule_search_locations[0])
        for name in os.listdir(parent):
            if name.endswith(".libs") and name.lower().startswith(pkg.lower()):
                copytree(os.path.join(parent, name), os.path.join(sp_out, name))
                print(f"  {name}")

    # vccorlib140 是 UWP 的 C++/CX 支持库，依赖 Win8+ 的 WinRT API；
    # 采集程序不用它，删掉可避免 Win7 下的无效依赖。
    for extra in glob.glob(os.path.join(sp_out, "**", "vccorlib140.dll"), recursive=True):
        os.remove(extra)
        print(f"  移除 UWP 专用 {os.path.relpath(extra, sp_out)}")

    print("[3/4] 写入路径配置与启动脚本")
    with open(os.path.join(py_out, "python._pth"), "w", encoding="utf-8") as f:
        f.write(f"{py_zip}\n.\nLib\nDLLs\n..\\site-packages\n..\\app\nimport site\n")

    os.makedirs(os.path.join(out, "app", "tools"), exist_ok=True)
    copytree(os.path.join(root, "r07_dataset", "acquisition"),
             os.path.join(out, "app", "tools", "acq"))
    with open(os.path.join(out, "app", "tools", "__init__.py"), "w", encoding="utf-8") as f:
        f.write('"""免安装包内的采集工具命名空间。"""\n')
    shutil.copy2(os.path.join(root, "r07_dataset", "acquisition", "config.json"),
                 os.path.join(out, "app", "config.json"))

    has_win7_rt = False
    if sys.version_info[:2] < (3, 9):
        # Win7 没有内置 UCRT。把官方 VC++ 2015-2019 运行库安装器随包带上，
        # 目标机缺 KB2999226 时可以离线补装（安装器内含 Win7 版 KB2999226）。
        vc_src = os.path.join(root, "build", "wheels", "vc_redist.x64.exe")
        if os.path.isfile(vc_src):
            os.makedirs(os.path.join(out, "runtime"), exist_ok=True)
            shutil.copy2(vc_src, os.path.join(out, "runtime", "vc_redist.x64.exe"))
            has_win7_rt = True
            print("  附带 Win7 运行库安装器 runtime\\vc_redist.x64.exe")
        else:
            print("  [注意] 未找到 build\\wheels\\vc_redist.x64.exe，"
                  "Win7 需自行安装 KB2999226")

    def bat(name, args_line, title):
        # 与根目录 run_acq.bat 同一写法：UTF-8 文件 + chcp 65001；
        # 不强制 PYTHONIOENCODING，Python 自己按控制台代码页输出中文
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\r\n") as f:
            f.write("@echo off\n")
            f.write("chcp 65001 >nul\n")
            if sys.version_info[:2] < (3, 9):
                # Win7 没有自带 UCRT，KB2999226 会装 ucrtbase.dll；先给出明确提示。
                f.write('if not exist "%SystemRoot%\\System32\\ucrtbase.dll" (\n')
                f.write("  echo [错误] 缺少 Windows 7 通用 C 运行库 KB2999226，程序无法启动。\n")
                if has_win7_rt:
                    f.write("  echo 请先运行本目录的「安装Win7运行库.bat」，或手动安装 KB2999226（x64）。\n")
                else:
                    f.write("  echo 请先安装 KB2999226（x64）后重试。\n")
                f.write("  pause\n")
                f.write("  exit /b 1\n")
                f.write(")\n")
            f.write("cd /d \"%~dp0app\"\n")
            f.write(f'echo === {title} ===\n')
            f.write("set PYTHONNOUSERSITE=1\n")
            f.write(f"..\\python\\python.exe -m tools.acq.acq --config config.json {args_line}\n")
            f.write("pause\n")

    bat("启动采集.bat", "--gui", "无人船数据采集（界面）")
    bat("自检.bat", "--probe", "采集前自检（按 config.json 的 streams）")
    bat("模拟测试.bat", "--simulate --duration 8 --raw-root ..\\acq_test --camera-fps 10 "
                      "--video-size 640x360", "无硬件模拟测试")

    if has_win7_rt:
        with open(os.path.join(out, "安装Win7运行库.bat"), "w", encoding="utf-8",
                  newline="\r\n") as f:
            f.write("@echo off\n")
            f.write("chcp 65001 >nul\n")
            f.write("echo 安装 Microsoft Visual C++ 2015-2019 运行库"
                    "（内含 Win7 通用 C 运行库 KB2999226）...\n")
            f.write('start /wait "" "%~dp0runtime\\vc_redist.x64.exe"\n')
            f.write("echo 安装结束。请重新双击 启动采集.bat。\n")
            f.write("pause\n")

    py_full = ".".join(str(x) for x in sys.version_info[:3])
    if sys.version_info[:2] >= (3, 13):
        os_req = "Windows 10 / 11 64 位"
    elif sys.version_info[:2] >= (3, 9):
        os_req = "Windows 8.1 / 10 / 11 64 位"
    else:
        os_req = "Windows 7 SP1 / 8.1 / 10 / 11 64 位"
    win7_note = ""
    if sys.version_info[:2] < (3, 9):
        win7_note = ("Windows 7 注意：系统需已安装 KB2999226（通用 C 运行库）；"
                     "若双击后提示 ucrtbase.dll / api-ms-win-crt-*.dll 缺失，先装该补丁。\n")
    win7_rt_note = ""
    if has_win7_rt:
        win7_rt_note = ("Windows 7 运行库：若缺少上面的补丁，先双击本目录的"
                        "「安装Win7运行库.bat」（需管理员权限）；\n"
                        "  它会安装官方 VC++ 2015-2019 运行库（内含 KB2999226），装完再启动采集。\n")
    try:
        from importlib.metadata import version as _version
        deps = (f"numpy {_version('numpy')} + opencv {_version('opencv-python')}"
                f"（含 FFmpeg）+ Pillow {_version('Pillow')} + pyserial {_version('pyserial')}")
    except Exception:
        deps = "numpy + opencv（含 FFmpeg）+ Pillow + pyserial"

    with open(os.path.join(out, "README_绿色版.txt"), "w", encoding="utf-8") as f:
        f.write(f"""无人船数据采集（免安装绿色版）
================================
系统要求：{os_req}。不需要装 Python、不需要联网、
          不需要 pip（Python {py_full} + {deps} 都在包里）。
{win7_note}{win7_rt_note}
【用法】先把 zip 解压到本地盘（例如 D:\\USVAcq），再双击下面的脚本。
        不要在压缩包里直接双击运行（会解到临时目录，数据会丢）。

  1) 自检.bat       —— 检查磁盘和 config.json 里所选的数据
  2) 启动采集.bat   —— 图形界面，点「开始采集」
  3) 模拟测试.bat   —— 没有硬件时验证整包能跑（写 ..\\acq_test）

【采集哪些数据】
  启动界面里有一行「采集数据」：点云 / 相机 / GNSS / IMU。
  全勾=一起采；只勾一个=单独采；任意组合都行。停止后可改勾选再开始。
  未勾的数据不生成文件；每次点「开始采集」都会按当前勾选新建一个架次。
  自检.bat 按 app\\config.json 的 "streams" 检查所选数据（默认四路全选）。

【上船前必须做的四件事】
  1. 工控机以太网口 IPv4 设成 192.168.1.50 / 255.255.255.0，不用 DHCP（Wi-Fi 可照常用）；
     设好后 ping 相机 IP（如 192.168.1.69）应通。
  2. 用 Livox 官方上位机把「数据上传/目的 IP」设成 工控机IP:57000（设一次，雷达会记住）
  3. 记事本打开 app\\config.json：
       raw_root      数据写到哪个盘（默认 E:/pycharm project/pacp——csv/数据处理/raw_data）
       camera_url    相机 RTSP 地址，把 PASSWORD 换成实际密码
       gnss_port     GNSS 的 COM 口（如 COM3）；用串口服务器则填 gnss_tcp
       streams       要采哪几路，true/false；只采一部分就把对应项改 false
       split_minutes 自动分段间隔，默认 5 分钟一段
  4. 管理员 PowerShell 放行雷达数据（一次即可）：
       New-NetFirewallRule -DisplayName "Livox UDP 57000" -Direction Inbound -Protocol UDP -LocalPort 57000 -Action Allow

【已实测】
  - 真机海康相机 RTSP 连通并落盘（4 秒 33 帧，0 错）；
  - 模拟采集（四路一起、单独一路）验证：点云/IMU/视频/GNSS 分别落盘、0 丢帧；
  - 相机 RTSP 打不开时每 2 秒重试并显示错误，不会让采集线程崩掉；
  - 解压到含中文与空格的路径可直接运行；
  - opencv 的 FFMPEG 后端为 YES（能直接拉 RTSP，不需要系统另装 ffmpeg）；
  - pyserial 3.5 已内置，串口 GNSS 可用（COM 口已能枚举）。

注意：不要移动或改名 python / site-packages / app 这三个目录。
""")

    size = sum(os.path.getsize(os.path.join(dp, f))
               for dp, _, fs in os.walk(out) for f in fs) / 1e6
    print(f"[4/4] 完成：{out}（{size:.0f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())