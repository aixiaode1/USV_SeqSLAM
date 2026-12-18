"""可视化件与打包自检：俯视图/视频渲染、最新帧缓冲、绿色包目录结构。

输入：
  - 合成点云与合成视频帧；不依赖任何硬件
输出：
  - 断言结果（退出码 0=通过）；不写任何业务文件
可调参数：
  - 无（阈值写在断言里：非底图像素占比 4%~70%，视频方差 > 25）

用法：
    python r07_dataset/tests/test_view.py
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r07_dataset.acquisition import view                                  # noqa: E402

BG = np.array([18, 22, 30])


def test_bev_draws_points():
    rng = np.random.default_rng(0)
    n = 20000
    xyz = np.column_stack([rng.uniform(-14, 14, n), rng.uniform(-14, 14, n),
                           rng.normal(0.0, 1.0, n)])
    img = view.render_bev(xyz, size=380)
    a = np.asarray(img).astype(int)
    frac = (np.abs(a - BG).sum(2) > 25).mean()
    assert 0.04 < frac < 0.70, f"点云像素占比异常 {frac:.3f}"
    assert a.std() > 8, "俯视图几乎没有对比度（可能没画上点）"
    print(f"  BEV 点占比 {frac:.2f}，std {a.std():.1f}  OK")


def test_bev_empty_is_placeholder():
    img = view.render_bev(np.zeros((0, 3)))
    a = np.asarray(img)
    assert a.shape[2] == 3 and a.std() < 40
    print("  空点云的占位图  OK")


def test_video_scales():
    frame = np.zeros((270, 480, 3), np.uint8)
    frame[:, :240] = (40, 160, 220)          # 左半亮、右半暗，缩完应有明显方差
    img = view.render_video(frame, size=(480, 270))
    a = np.asarray(img).astype(int)
    assert a.shape == (270, 480, 3)
    assert a.std() > 25, f"视频帧缩放后对比度太低 {a.std():.1f}"
    print(f"  视频帧缩放 std {a.std():.1f}  OK")


def test_latest_is_lossy_and_threadsafe():
    buf = view.Latest()

    def writer():
        for i in range(500):
            buf.set((i, np.zeros(3)))

    th = threading.Thread(target=writer)
    th.start()
    got = []
    for _ in range(200):
        v = buf.get()
        if v is not None:
            got.append(v[0])
    th.join()
    assert buf.n == 500, buf.n
    assert got == sorted(got), "读到的序号必须单调（覆盖式，不排队）"
    print(f"  Latest 覆盖 {buf.n} 次、读到 {len(got)} 次且单调  OK")


def test_portable_bundle_layout():
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "dist", "USVAcq_portable")
    if not os.path.isdir(root):
        print("  绿色包未构建，跳过（make_portable.py 后才有）")
        return
    must = ["python/python.exe", "site-packages/numpy", "site-packages/cv2",
            "app/tools/acq/acq.py", "app/tools/acq/streams.py",
            "app/config.json", "启动采集.bat", "自检.bat"]
    miss = [m for m in must if not os.path.exists(os.path.join(root, m))]
    assert not miss, f"绿色包缺文件：{miss}"
    print(f"  绿色包结构完整（{len(must)} 项）  OK")


if __name__ == "__main__":
    fails = 0
    for fn in (test_bev_draws_points, test_bev_empty_is_placeholder, test_video_scales,
               test_latest_is_lossy_and_threadsafe, test_portable_bundle_layout):
        try:
            fn()
        except AssertionError as e:
            fails += 1
            print(f"  [FAIL] {fn.__name__}: {e}")
    print("=== PASS ===" if not fails else f"=== {fails} FAILED ===")
    sys.exit(1 if fails else 0)