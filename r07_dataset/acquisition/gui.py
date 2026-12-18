"""采集可视化界面：视频预览 + 点云俯视图 + GNSS/统计面板 + 分段倒计时。

界面里可勾选点云 / 相机 / GNSS / IMU：全选=一起采集，只勾一路或任意组合=分开采集。
每点一次「开始采集」都新建一个 Acq 实例，停掉后可改勾选再开始。
"""

from __future__ import annotations

import os
import threading
import time

import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageGrab, ImageTk

from . import streams as stream_defs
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


def run(cfg: dict, autoclose_s: float | None = None, shot: str | None = None) -> int:
    base_cfg = dict(cfg)
    selected0 = stream_defs.ensure(base_cfg)

    root = tk.Tk()
    root.title("无人船数据采集 — Mid-360L / 海康 PTZ / GNSS / IMU")
    root.geometry("1040x720")
    root.configure(bg=BG)
    root.minsize(960, 660)

    state = {"running": False, "t0": None, "tick": 0, "shots": 0, "closing": False}
    current = None                                     # 当前/最近一次 Acq 实例
    stream_vars = {
        key: tk.BooleanVar(value=bool(selected0.get(key)))
        for key in stream_defs.STREAM_KEYS
    }

    want_fps = max(float(base_cfg.get("preview_fps") or 5.0), 1.0)
    interval = int(1000 / want_fps)
    cloud_every = CLOUD_EVERY
    show_cloud = bool(base_cfg.get("show_cloud", True))
    show_video = bool(base_cfg.get("show_video", True))

    def selected_streams() -> dict:
        return {key: bool(var.get()) for key, var in stream_vars.items()}

    def select_all():
        for var in stream_vars.values():
            var.set(True)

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
    cam_head = tk.Label(left, text="相机画面", font=("Microsoft YaHei", 10), bg=BG,
                        fg="#8b94a3", anchor="w")
    cam_head.pack(fill="x")
    video_lbl = tk.Label(left, bg="#0b0e13", borderwidth=0)
    video_lbl.pack(pady=(4, 0))

    right = tk.Frame(body, bg=BG)
    right.pack(side="left", fill="both", expand=True, padx=(14, 0))
    cloud_head = tk.Label(right, text="点云俯视图", font=("Microsoft YaHei", 10), bg=BG,
                          fg="#8b94a3", anchor="w")
    cloud_head.pack(fill="x")
    cloud_lbl = tk.Label(right, bg="#0b0e13", borderwidth=0)
    cloud_lbl.pack(pady=(4, 0))

    cam_placeholder = ImageTk.PhotoImage(Image.new("RGB", view.VIDEO_SIZE, "#0b0e13"))
    cloud_placeholder = ImageTk.PhotoImage(
        Image.new("RGB", (view.BEV_PX, view.BEV_PX), "#0b0e13"))
    video_lbl.configure(image=cam_placeholder)
    video_lbl.image = cam_placeholder
    cloud_lbl.configure(image=cloud_placeholder)
    cloud_lbl.image = cloud_placeholder

    selection = tk.Frame(root, bg="#161d28")
    selection.pack(fill="x", padx=14, pady=(8, 0))
    tk.Label(selection, text="采集数据：", font=("Microsoft YaHei", 10), bg="#161d28",
             fg=FG).pack(side="left", padx=(10, 4), pady=6)
    stream_checks = {}
    for key in stream_defs.STREAM_KEYS:
        cb = tk.Checkbutton(
            selection, text=stream_defs.STREAM_LABELS[key], variable=stream_vars[key],
            bg="#161d28", fg=FG, activebackground="#161d28", activeforeground=FG,
            selectcolor="#0b0e13", font=("Microsoft YaHei", 10),
            highlightthickness=0, bd=0)
        cb.pack(side="left", padx=4, pady=4)
        stream_checks[key] = cb
    b_all = tk.Button(selection, text="全选", command=select_all, bg="#3d4857", fg="white",
                      activebackground="#4b5a6e", activeforeground="white", relief="flat",
                      font=("Microsoft YaHei", 9), padx=10, pady=3, cursor="hand2")
    b_all.pack(side="left", padx=(10, 0), pady=4)
    tk.Label(selection, text="全选=一起采；只勾一路=分开采",
             font=("Microsoft YaHei", 9), bg="#161d28",
             fg="#8b94a3").pack(side="right", padx=(0, 10))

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
    b_stop = _btn(bar, "停止并保存", lambda: stop(), bg="#5a6473", state="disabled")
    b_stop.pack(side="left", padx=10)
    b_shot = _btn(bar, "截图", lambda: save_shot(), bg="#3d4857")
    b_shot.pack(side="left")
    split_min = float(base_cfg.get("split_minutes") or 0)
    split_txt = (f"分段：每 {split_min:g} 分钟自动切成新架次（config.json 的 split_minutes）"
                 if split_min > 0 else "分段：不分段（config.json 的 split_minutes=0）")
    tk.Label(bar, text=split_txt, font=("Microsoft YaHei", 9), bg=BG,
             fg="#6f7787").pack(side="right")

    status = tk.Label(root, text="就绪：勾选要采的数据，点「开始采集」",
                      font=("Microsoft YaHei", 10), bg=BG, fg=OKC, anchor="w")
    status.pack(fill="x", padx=16, pady=(0, 8))

    def set_headings(chosen: dict):
        cam_head.configure(text="相机画面" if chosen.get("camera") else "相机画面（本次未采集）")
        cloud_head.configure(text="点云俯视图" if chosen.get("lidar") else "点云俯视图（本次未采集）")

    def draw_cloud():
        if current is None:
            return
        item = current.cloud_latest.get()
        if item is None:
            return
        _t, xyz = item
        img = view.render_bev(xyz, size=view.BEV_PX, rng=None,
                              title=f"俯视图 {int(view.BEV_RANGE_M)} m（颜色=高度）")
        photo = ImageTk.PhotoImage(img)
        cloud_lbl.configure(image=photo)
        cloud_lbl.image = photo

    def draw_video():
        if current is None:
            return
        item = current.video_latest.get()
        if item is None:
            return
        _t, frame = item
        img = view.render_video(frame, size=view.VIDEO_SIZE)
        photo = ImageTk.PhotoImage(img)
        video_lbl.configure(image=photo)
        video_lbl.image = photo

    def refresh():
        if current is not None and not state["closing"]:
            st = current.status_snapshot()
            if state["running"]:
                el = time.time() - (state["t0"] or time.time())
                seg = time.time() - current.seg_t0
                split = float(current.cfg.get("split_minutes") or 0) * 60
                v_time.configure(text=f"{int(el)//60:02d}:{int(el)%60:02d}")
                if split > 0:
                    left_s = max(0, int(split - seg))
                    seg_lbl.configure(text=f"{current.part_name} · 第 {current.part} 段 · "
                                           f"本段 {int(seg)//60:02d}:{int(seg)%60:02d} · "
                                           f"距分段 {left_s//60:02d}:{left_s%60:02d}")
                else:
                    seg_lbl.configure(text=f"{current.part_name} · 第 {current.part} 段")

            v_cloud.configure(text=st.get("cloud", "—"))
            v_imu.configure(text=st.get("imu", "—"))
            v_video.configure(text=st.get("video", "—"))
            v_gnss.configure(text=st.get("gnss", "—"), fg=st.get("gnss_color", FG))
            v_speed.configure(text=st.get("speed", "—"))
            v_size.configure(text=st.get("size", "—"))
            disk_lbl.configure(text=st.get("disk", ""))

        if state["running"] and current is not None:
            if current.streams.get("lidar") and show_cloud and state["tick"] % cloud_every == 0:
                draw_cloud()
            if current.streams.get("camera") and show_video:
                draw_video()
        state["tick"] += 1
        root.after(interval, refresh)

    def start():
        nonlocal current
        if state["running"] or state["closing"]:
            return
        chosen = selected_streams()
        if not any(chosen.values()):
            messagebox.showwarning("未选择数据", "请至少勾选 点云 / 相机 / GNSS / IMU 中的一项。")
            return
        cfg_run = dict(base_cfg)
        cfg_run["streams"] = dict(chosen)
        new_app = None
        try:
            from .acq import Acq
            new_app = Acq(cfg_run)
            new_app.start()
        except Exception as e:                      # noqa: BLE001
            if new_app is not None:
                try:
                    new_app.close()
                except Exception:
                    pass
            messagebox.showerror("启动失败", str(e))
            return

        current = new_app
        state["running"] = True
        state["t0"] = time.time()
        state["tick"] = 0
        set_headings(chosen)
        status.configure(text=f"采集中：{stream_defs.describe(chosen)}", fg=OKC)
        for cb in stream_checks.values():
            cb.configure(state="disabled")
        b_all.configure(state="disabled")
        b_start.configure(state="disabled", bg="#2a3340")
        b_stop.configure(state="normal", bg="#8a3d3d")
        video_lbl.configure(image=cam_placeholder)
        video_lbl.image = cam_placeholder
        cloud_lbl.configure(image=cloud_placeholder)
        cloud_lbl.image = cloud_placeholder
        v_time.configure(text="00:00")
        seg_lbl.configure(text="")

    def stop():
        if not state["running"] or current is None:
            return
        state["running"] = False
        state["closing"] = True
        finished = current
        status.configure(text="正在收尾（写元数据、封视频）…", fg=WARNC)
        b_stop.configure(state="disabled", bg="#5a6473")

        def _finish():
            try:
                finished.close()
                msg = f"已保存：{finished.part_name}"
                print(msg)
                color = OKC
            except Exception as e:                  # noqa: BLE001
                msg = f"保存出错：{e}"
                print(f"[错误] {msg}")
                color = "#d9534f"
            state["closing"] = False
            status.configure(text=msg, fg=color)
            for cb in stream_checks.values():
                cb.configure(state="normal")
            b_all.configure(state="normal")
            b_start.configure(state="normal", bg=ACCENT)
            b_stop.configure(state="disabled", bg="#5a6473")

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

    def on_close():
        if state["running"] or state["closing"]:
            stop()
            root.after(3000, root.destroy)
        else:
            root.destroy()

    if autoclose_s:
        def auto():
            start()

            def snap():
                if shot:
                    grab(shot)
                    print(f"[gui] 截图 → {shot}")

            root.after(int(SHOT_AFTER_S * 1000), snap)
            root.after(int(autoclose_s * 1000), lambda: (stop(),
                                                         root.after(3000, root.destroy)))
        root.after(400, auto)

    root.protocol("WM_DELETE_WINDOW", on_close)
    refresh()
    root.mainloop()
    return 0
