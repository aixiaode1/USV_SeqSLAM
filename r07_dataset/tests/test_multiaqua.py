"""MULTIAQUA 璇诲彇鍣ㄦ祴璇曪細鏍囧畾 YAML銆佹爣绛炬姇褰?鏄犲皠銆佺偣浜戣繃婊ゃ€侀厤缃浉鏈哄姞杞姐€?
杈撳叆锛?  - 鏃犲閮ㄦ暟鎹紙涓存椂鐢熸垚鐨勬爣瀹?YAML / NPY / 鐩告満 JSON锛?杈撳嚭锛?  - 鎺у埗鍙?`=== 5/5 passed ===`锛涢€€鍑虹爜 0/1
鍙皟鍙傛暟锛?  - 鎶曞奖娴嬭瘯鐢?5x4 鐩告満銆乫x=fy=2锛涘彧楠岃瘉鍧愭爣涓?floor 鍙栨暣鍙ｅ緞
"""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from r01_purification.tests.test_core import check                              # noqa: E402
from common.config import PipelineCfg                        # noqa: E402
from r07_dataset.io import multiaqua as mq                        # noqa: E402
from r01_purification.semantics.pipeline import SemanticProcessor      # noqa: E402
from r01_purification.vision.imagefeat import CameraModel              # noqa: E402


def _write_calib(d: str, with_dist: bool = False) -> None:
    zed = textwrap.dedent("""\
        %%YAML:1.0
        ---
        DataType: CameraCalibration
        imageSize: [ 4, 3 ]
        cameraMatrix: !!opencv-matrix
           rows: 3
           cols: 3
           dt: d
           data: [10.0, 0.0, 2.0, 0.0, 10.0, 1.5, 0.0, 0.0, 1.0]
        distCoeffs: !!opencv-matrix
           rows: 1
           cols: 5
           dt: d
           data: [%s]
        """ % ("1.0, 0.0, 0.0, 0.0, 0.0" if with_dist else "0.0, 0.0, 0.0, 0.0, 0.0"))
    lidar = textwrap.dedent("""\
        %YAML:1.0
        ---
        R: !!opencv-matrix
           rows: 3
           cols: 3
           dt: d
           data: [1, 0, 0, 0, 1, 0, 0, 0, 1]
        T: !!opencv-matrix
           rows: 3
           cols: 1
           dt: d
           data: [0.1, 0.2, 0.3]
        C: !!opencv-matrix
           rows: 3
           cols: 3
           dt: i
           data: [1, 0, 0, 0, 0, -1, 0, 1, 0]
        """)
    with open(os.path.join(d, "zed.yaml"), "w", encoding="utf-8") as f:
        f.write(zed)
    with open(os.path.join(d, "lidar_zed.yaml"), "w", encoding="utf-8") as f:
        f.write(lidar)


def test_parse_and_camera_model():
    with tempfile.TemporaryDirectory(prefix="mta_cal_") as d:
        _write_calib(d)
        cam = mq.load_camera_model(d)
        ok = check("camera size", np.array([cam.width, cam.height]), np.array([4, 3]), 1e-12)
        ok &= check("camera K", np.array([cam.fx, cam.cx, cam.cy]),
                    np.array([10.0, 2.0, 1.5]), 1e-9)
        C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        ok &= check("R_cam_lidar = R @ C", cam.R_cam_lidar, C, 1e-12)
        ok &= check("t_cam_lidar", cam.t_cam_lidar, np.array([0.1, 0.2, 0.3]), 1e-12)
        _write_calib(d, with_dist=True)
        try:
            mq.load_camera_model(d)
            ok = False
            print("[FAIL] 闈為浂鐣稿彉搴斿綋鎶ラ敊")
        except NotImplementedError:
            pass
        return ok


def test_label_projection_and_mapping():
    cam = CameraModel(width=5, height=4, fx=2.0, fy=2.0, cx=2.5, cy=1.5,
                      R_cam_lidar=np.eye(3), t_cam_lidar=np.zeros(3))
    label_img = np.array([
        [10, 10, 10, 10, 10],
        [10, 10, 20, 30, 10],
        [10, 10, 40, 50, 10],
        [10, 10, 10, 10, 10],
    ], dtype=np.uint8)
    pts = np.array([[0, 0, 1], [0.25, 0, 1], [0, 0, -1],
                    [10, 0, 1], [0, 0, 0.1]], dtype=float)
    labels, uv, depth, valid = mq.project_labels(pts, label_img, cam)
    ok = check("source labels", labels, np.array([20, 30, -1, -1, -1]), 1e-12)
    ok &= check("uv center", uv[0], np.array([2.5, 1.5]), 1e-12)
    ok &= check("valid mask", valid.astype(int), np.array([1, 1, 0, 0, 0]), 1e-12)
    ok &= check("4-class mapping", mq.map_labels_4(np.array([0, 1, 2, 3, 4, 5])),
                np.array([-1, 2, 3, 1, 0, -1]), 1e-12)
    try:
        mq.project_labels(pts, label_img[:-1], cam)
        ok = False
        print("[FAIL] 鏍囩鍥惧昂瀵镐笉鍖归厤搴斿綋鎶ラ敊")
    except ValueError:
        pass
    return ok


def test_lidar_filter():
    with tempfile.TemporaryDirectory(prefix="mta_npy_") as d:
        p = os.path.join(d, "a.npy")
        np.save(p, np.array([[0, 0, 0, 5], [1, 2, 3, 0],
                             [np.nan, 0, 0, 1], [0, 0, 0, 0]], dtype=np.float32))
        xyz, power = mq.load_lidar(p)
        ok = check("only nonzero finite xyz", xyz,
                   np.array([[1.0, 2.0, 3.0]]), 1e-12)
        ok &= check("power kept aligned", power, np.array([0.0], dtype=np.float32), 1e-12)
        return ok


def test_list_frames():
    with tempfile.TemporaryDirectory(prefix="mta_frames_") as d:
        os.makedirs(os.path.join(d, "annotations"))
        os.makedirs(os.path.join(d, "data", "zed"))
        for name in ("b", "a"):
            open(os.path.join(d, "annotations", name + ".png"), "w").close()
        open(os.path.join(d, "data", "zed", "a.png"), "w").close()
        fs = mq.list_frames(d)
        ok = fs == ["a", "b"]
        fs_rgb = mq.list_frames(d, require_rgb=True)
        ok &= fs_rgb == ["a"]
        if not ok:
            print("[FAIL] list_frames", fs, fs_rgb)
        return ok


def test_pipeline_camera_from_config():
    with tempfile.TemporaryDirectory(prefix="mta_camjson_") as d:
        path = os.path.join(d, "cam.json")
        R = np.array([[1.0, 0, 0], [0, 0.2, -0.98], [0, 0.98, 0.2]])
        cam = CameraModel(width=2208, height=1242, fx=1365.0, fy=1365.0,
                          cx=1094.0, cy=624.0, R_cam_lidar=R,
                          t_cam_lidar=np.array([0.07, -0.82, -0.03]))
        cam.save(path)
        cfg = PipelineCfg()
        cfg.vision.extrinsics = path
        proc = SemanticProcessor(cfg, net=None)
        ok = check("cfg camera size", np.array([proc.cam.width, proc.cam.height]),
                   np.array([2208, 1242]), 1e-12)
        ok &= check("cfg camera R", proc.cam.R_cam_lidar, R, 1e-12)
        cfg.vision.extrinsics = os.path.join(d, "missing.json")
        try:
            SemanticProcessor(cfg, net=None)
            ok = False
            print("[FAIL] 缂哄け鐩告満鏍囧畾搴斿綋鎶ラ敊")
        except FileNotFoundError:
            pass
        return ok


def test_synthetic_timestamps_stay_in_bins():
    """82 帧语义重排时间戳必须各自落回 idx 号时间窗，不能被浮点边界并帧。"""
    dt = 0.1
    ts = np.array([mq.synthetic_timestamp(i, dt) for i in range(82)], dtype=np.float64)
    idx = np.floor((ts - ts[0]) / dt).astype(np.int64)
    ok = np.array_equal(idx, np.arange(82))
    if not ok:
        print("[FAIL] synthetic timestamp bins", idx.tolist())
    return ok


def main():
    results = [test_parse_and_camera_model(), test_label_projection_and_mapping(),
               test_lidar_filter(), test_list_frames(),
               test_pipeline_camera_from_config(),
               test_synthetic_timestamps_stay_in_bins()]
    print("\n=== %d/%d passed ===" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
