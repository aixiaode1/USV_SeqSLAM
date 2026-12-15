"""采集可视化界面：视频预览 + 点云俯视图 + GNSS/统计面板 + 分段倒计时。

输入：
  - `Acq` 实例（含四路采集源、写入器、最新帧缓冲 `cloud_latest` / `video_latest`）
输出：
  - Tkinter 窗口；采集结果与命令行模式完全一致（同一套写入器）
  - 自检模式（`autoclose_s` + `shot`）会把整窗截图写成 png
可调参数：
  - `REFRESH_MS = 200`（界面 5 Hz；点云每 2 次刷新画一次）
  - `BEV_RANGE_M` / `BEV_PX` / `VIDEO_SIZE` 在 `view.py`
  - `SHOT_AFTER_S = 6`（自检模式多久后截图）

用法：
    python -m tools.acq.acq --gui
    python -m tools.acq.acq --gui --simulate --gui-check outputs/gui_preview.png
"""

from __future__ import annotations

import os
import threading
import time

import tkinter as tk
from tkinter import messagebox

from PIL import ImageGrab, ImageTk

from . import view

REFRESH_MS = 200
CLOUD_EVERY = 2
SHOT_AFTER_S = 6.0

BG = "#11161f"
FG = "#d7dde6"
ACCENT = "#2f6fd0"
OKC = "#39b06a"
WARNC = "#d9a13b"


def _btn(parent, text, cmd, bg=ACCENT, state="normal"):
    return tk.Button(parent, text=text, command=cmd, bg=bg, fg="white",
                     activebackground="#25589f", activeforeground="white",
                     relief="flat", font=("Microsoft YaHei", 11), padx=16, pady=8,
                     cursor="hand2", state=state)


def run(app, autoclose_s: float | None = None, shot: str | None = None) -> int:
    root = tk.Tk()
    root.title("无人船数据采集 — Mid-360L / 海康 PTZ / GNSS / IMU")
    root.geometry("1040x680")
    root.configure(bg=BG)
    root.minsize(960, 620)

    state = {"running": False, "t0": None, "tick": 0, "shots": 0}
    want_fps = max(float(app.cfg.get("preview_fps") or 5.0), 1.0)
    interval = int(1000 / want_fps)
    cloud_every = 2                                    # 点云比视频少画一半，省 CPU
    show_cloud = bool(app.cfg.get("show_cloud", True))
    show_video = bool(app.cfg.get("show_video", True))

    top = tk.Frame(root, bg=BG)
    top.pack(fill="x", padx=14, pady=(12, 6))
    tk.Label(top, text="USV 采集", font=("Microsoft YaHei", 15, "bold"),
             bg=BG, fg="#ffffff").pack(side="left")
    seg_lbl = tk.Label(top, text="", font=("Consolas", 11), bg=BG, fg="#8fb3e0")
    seg_lbl.pack(side="left", padx=(14, 0))
    disk_lbl = tk.Label(top, text="", font=("Consolas", 10), bg=BG, fg="#8b94a3")
    disk_lbl.pack(side="right")

    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=14)

    left = tk.Frame(body, bg=BG)
    left.pack(side="left", fill="both", expand=False)
    tk.Label(left, text="相机画面", font=("Microsoft YaHei", 10), bg=BG, fg="#8b94a3",
             anchor="w").pack(fill="x")
    video_lbl = tk.Label(left, bg="#0b0e13", borderwidth=0)
    video_lbl.pack(pady=(4, 0))

    right = tk.Frame(body, bg=BG)
    right.pack(side="left", fill="both", expand=True, padx=(14, 0))
    tk.Label(right, text="点云俯视图", font=("Microsoft YaHei", 10), bg=BG, fg="#8b94a3",
             anchor="w").pack(fill="x")
    cloud_lbl = tk.Label(right, bg="#0b0e13", borderwidth=0)
    cloud_lbl.pack(pady=(4, 0))

    panel = tk.Frame(root, bg="#161d28", highlightthickness=0)
    panel.pack(fill="x", padx=14, pady=(10, 0))

    def kv(parent, label, size=11):
        f = tk.Frame(parent, bg="#161d28")
        f.pack(side="left", padx=(16, 6), pady=8)
        tk.Label(f, text=label, font=("Microsoft YaHei", 9), bg="#161d28",
                 fg="#7f8899").pack(anchor="w")
        v = tk.Label(f, text="—", font=("Consolas", size, "bold"), bg="#161d28", fg=FG)
        v.pack(anchor="w")
        return v

    v_time = kv(panel, "本段时长")
    v_cloud = kv(panel, "点云帧 / 点率")
    v_imu = kv(panel, "IMU")
    v_video = kv(panel, "视频帧")
    v_gnss = kv(panel, "卫星 / 质量")
    v_speed = kv(panel, "速度 / 航向")
    v_size = kv(panel, "点云体积")

    bar = tk.Frame(root, bg=BG)
    bar.pack(fill="x", padx=14, pady=10)
    b_start = _btn(bar, "开始采集", lambda: start())
    b_start.pack(side="left")
    b_stop = _btn(bar, "停止并保存", lambda: stop(), bg="#5a6473")
    b_stop.pack(side="left", padx=10)
    b_shot = _btn(bar, "截图", lambda: save_shot(), bg="#3d4857")
    b_shot.pack(side="left")
    tk.Label(bar, text="分段：每 5 分钟自动切成新架次（config.json 的 split_minutes）",
             font=("Microsoft YaHei", 9), bg=BG, fg="#6f7787").pack(side="right")

    status = tk.Label(root, text="就绪", font=("Microsoft YaHei", 10), bg=BG, fg=OKC,
                      anchor="w")
    status.pack(fill="x", padx=16, pady=(0, 8))

    def draw_cloud():
        item = app.cloud_latest.get()
        if item is None:
            return
        _t, xyz = item
        img = view.render_bev(xyz, size=view.BEV_PX, rng=None,
                              title=f"俯视图 {int(view.BEV_RANGE_M)} m（颜色=高度）")
        photo = ImageTk.PhotoImage(img)
        cloud_lbl.configure(image=photo)
        cloud_lbl.image = photo

    def draw_video():
        item = app.video_latest.get()
        if item is None:
            return
        _t, frame = item
        img = view.render_video(frame, size=view.VIDEO_SIZE)
        photo = ImageTk.PhotoImage(img)
        video_lbl.configure(image=photo)
        video_lbl.image = photo

    def refresh():
        st = app.status_snapshot()
        if state["running"]:
            el = time.time() - (state["t0"] or time.time())
            seg = time.time() - app.seg_t0
            split = float(app.cfg.get("split_minutes") or 0) * 60
            v_time.configure(text=f"{int(el)//60:02d}:{int(el)%60:02d}")
            if split > 0:
                left_s = max(0, int(split - seg))
                seg_lbl.configure(text=f"{app.part_name} · 第 {app.part} 段 · "
                                       f"本段 {int(seg)//60:02d}:{int(seg)%60:02d} · "
                                       f"距分段 {left_s//60:02d}:{left_s%60:02d}")
            else:
                seg_lbl.configure(text=f"{app.part_name} · 第 {app.part} 段")

        v_cloud.configure(text=st.get("cloud", "—"))
        v_imu.configure(text=st.get("imu", "—"))
        v_video.configure(text=st.get("video", "—"))
        v_gnss.configure(text=st.get("gnss", "—"), fg=st.get("gnss_color", FG))
        v_speed.configure(text=st.get("speed", "—"))
        v_size.configure(text=st.get("size", "—"))
        disk_lbl.configure(text=st.get("disk", ""))

        if state["running"] and show_cloud and state["tick"] % cloud_every == 0:
            draw_cloud()
        if state["running"] and show_video:
            draw_video()
        state["tick"] += 1
        root.after(interval, refresh)

    def start():
        if state["running"]:
            return
        try:
            app.start()
        except Exception as e:                      # noqa: BLE001
            messagebox.showerror("启动失败", str(e))
            return
        state["running"] = True
        state["t0"] = time.time()
        status.configure(text="采集中…", fg=OKC)
        b_start.configure(state="disabled", bg="#2a3340")
        b_stop.configure(bg="#8a3d3d")

    def stop():
        if not state["running"]:
            return
        state["running"] = False
        status.configure(text="正在收尾（写元数据、封视频）…", fg=WARNC)

        def _finish():
            app.close()
            print(f"已保存：{app.part_name}")
            status.configure(text=f"已保存：{app.part_name}", fg=OKC)
            b_start.configure(state="normal", bg=ACCENT)
            b_stop.configure(bg="#5a6473")
        threading.Thread(target=_finish, daemon=True).start()

    def grab(path: str):
        root.update_idletasks()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        w, h = root.winfo_width(), root.winfo_height()
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        img.save(path)
        return path

    def save_shot():
        state["shots"] += 1
        path = os.path.abspath(os.path.join("outputs", f"acq_shot_{state['shots']}.png"))
        grab(path)
        status.configure(text=f"已截图：{path}", fg=OKC)

    if autoclose_s:
        def auto():
            start()

            def snap():
                if shot:
                    grab(shot)
                    print(f"[gui] 截图 → {shot}")

            root.after(int(SHOT_AFTER_S * 1000), snap)
            root.after(int(autoclose_s * 1000), lambda: (stop(),
                                                         root.after(1600, root.destroy)))
        root.after(400, auto)

    root.protocol("WM_DELETE_WINDOW", lambda: (stop(), root.after(1200, root.destroy)))
    refresh()
    root.mainloop()
    return 0