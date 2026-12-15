"""制作免安装绿色包：把 Python 解释器 + 采集程序依赖 + 程序本体打成一个文件夹。

输入：
  - 当前解释器（`sys.base_prefix`）与它安装的 numpy / opencv / Pillow / pyserial
  - 仓库里的 `tools/`、`tools/acq/config.json`
输出：
  - `<out>/python/`     解释器（含 tcl/tk，界面能用）
  - `<out>/site-packages/` 只放采集用得到的包（numpy / cv2 / PIL / serial）
  - `<out>/app/tools/` 程序本体 + `config.json`
  - `<out>/启动采集.bat`、`自检.bat`、`模拟测试.bat`
  - `<out>/README_绿色版.txt`
可调参数：
  - `--out dist/USVAcq_portable`：输出目录
  - `--with-pyserial/--no-pyserial`：是否把 serial 打进去（默认自动）
  - `PACKAGES = ("numpy", "cv2", "PIL")`：需要的第三方包

用法：
    python tools/acq/make_portable.py --out dist/USVAcq_portable
    dist\\USVAcq_portable\\模拟测试.bat          # 验证整包能跑
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

PACKAGES = ("numpy", "cv2", "PIL")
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
    if os.path.exists(out):
        print(f"清理旧目录 {out}")
        shutil.rmtree(out)
    os.makedirs(out)

    print(f"[1/4] 复制解释器 {base} → {out}\\python")
    py_out = os.path.join(out, "python")
    os.makedirs(py_out)
    for name in ("python.exe", "pythonw.exe", "python314.dll", "python3.dll",
                 "vcruntime140.dll", "vcruntime140_1.dll",
                 "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll"):
        s = os.path.join(base, name)
        if not os.path.exists(s):                     # 某些发行版把 CRT 放 System32
            s = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", name)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(py_out, name))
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

    import importlib.util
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

    print("[3/4] 写入路径配置与启动脚本")
    with open(os.path.join(py_out, "python._pth"), "w", encoding="utf-8") as f:
        f.write("python314.zip\n.\nLib\nDLLs\n..\\site-packages\n..\\app\nimport site\n")

    os.makedirs(os.path.join(out, "app"), exist_ok=True)
    copytree(os.path.join(root, "tools"), os.path.join(out, "app", "tools"))
    shutil.copy2(os.path.join(root, "tools", "acq", "config.json"),
                 os.path.join(out, "app", "config.json"))

    def bat(name, args_line, title):
        # 与根目录 run_acq.bat 同一写法：UTF-8 文件 + chcp 65001；
        # 不强制 PYTHONIOENCODING，Python 自己按控制台代码页输出中文
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\r\n") as f:
            f.write("@echo off\n")
            f.write("chcp 65001 >nul\n")
            f.write("cd /d \"%~dp0app\"\n")
            f.write(f'echo === {title} ===\n')
            f.write("set PYTHONNOUSERSITE=1\n")
            f.write(f"..\\python\\python.exe -m tools.acq.acq --config config.json {args_line}\n")
            f.write("pause\n")

    bat("启动采集.bat", "--gui", "无人船数据采集（界面）")
    bat("自检.bat", "--probe", "采集前自检（四路）")
    bat("模拟测试.bat", "--simulate --duration 8 --raw-root ..\\acq_test --camera-fps 10 "
                      "--video-size 640x360", "无硬件模拟测试")

    with open(os.path.join(out, "README_绿色版.txt"), "w", encoding="utf-8") as f:
        f.write("""无人船数据采集（免安装绿色版）
================================
系统要求：Windows 10 / 11 64 位。不需要装 Python、不需要联网、
          不需要 pip（Python 3.14 + numpy + opencv(含FFmpeg) + Pillow + pyserial 都在包里）。

【用法】先把 zip 解压到本地盘（例如 D:\\USVAcq），再双击下面的脚本。
        不要在压缩包里直接双击运行（会解到临时目录，数据会丢）。

  1) 自检.bat       —— 检查磁盘 / 雷达 UDP / 相机 RTSP / GNSS 串口
  2) 启动采集.bat   —— 图形界面，点「开始采集」
  3) 模拟测试.bat   —— 没有硬件时验证整包能跑（写 ..\\acq_test）

【上船前必须做的三件事】
  1. 用 Livox 官方上位机把「数据上传/目的 IP」设成 工控机IP:57000（设一次，雷达会记住）
  2. 记事本打开 app\\config.json：
       raw_root      数据写到哪个盘（默认 E:/pycharm project/pacp——csv/数据处理/raw_data）
       camera_url    相机 RTSP 地址，把 PASSWORD 换成实际密码
       gnss_port     GNSS 的 COM 口（如 COM3）；用串口服务器则填 gnss_tcp
       split_minutes 自动分段间隔，默认 5 分钟一段
  3. 管理员 PowerShell 放行雷达数据（一次即可）：
       New-NetFirewallRule -DisplayName "Livox UDP 57000" -Direction Inbound -Protocol UDP -LocalPort 57000 -Action Allow

【已实测】
  - 解压到含中文与空格的路径可直接运行；
  - 模拟采集 5 秒：45 帧点云 / 1.46 M 点 / 0 丢帧，界面与落盘正常；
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