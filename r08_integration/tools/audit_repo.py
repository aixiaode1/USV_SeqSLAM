# -*- coding: utf-8 -*-
"""全工程自检：一次把"能不能跑、改的东西还在不在"全查一遍。

分四层，任何一层失败都返回非 0：

1. **编译**：所有 ``.py`` 走 ``compileall``（跳过 outputs/dist/build/.venv）；
2. **导入**：逐模块 ``import``，抓拼写错、循环导入、缺依赖；
3. **口径**：``config/default.json`` 与 ``PipelineCfg`` 各子 dataclass 字段对齐；
   源码里几条**关键实现**必须在位（防止改动被覆盖回去）；
4. **实跑**：6666 帧 0 跑一遍语义流水线，核三条硬指标
   （水面点不高过水面、桥是 1 个连通块、桥点不越出岸壁线）。

输入：
    工程根目录（由本文件位置推出），数据集路径读 ``config/default.json``
输出：
    ``<OUT_DIR>/audit_report.md``   人类可读报告
    ``<OUT_DIR>/audit_report.json`` 机读结果
    控制台打印逐项 ok/FAIL
"""

from __future__ import annotations

import compileall
import dataclasses as dc
import glob
import importlib
import json
import os
import re
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

# ==== 可调参数 ====
OUT_DIR = "outputs/audit"        # 报告目录（相对工程根）
SKIP_DIRS = ("outputs", "dist", "build", "__pycache__", ".venv", ".idea", ".git")
PROBE_DATASET = "6666"           # 实跑用哪个架次
WATER_TOL = 0.31                 # 水面点允许高出水位多少（代码里是 0.30）
BRIDGE_OUT_FRAC = 0.02           # 桥点允许越出岸壁线的比例

# 关键实现：路径 -> 必须在源码里出现的片段（防止改动被覆盖回去）
MARKERS = {
    "r01_purification/semantics/rules.py": [
        ("bbox 按 (xmin,xmax,ymin,ymax) 解析", "xmin, xmax, ymin, ymax = (float(v) for v in bb)"),
        ("z_deck 换算成绝对高度", "+ (float(water_z) if water_z is not None else 0.0)"),
        ("桥面并入桥下支撑", "sup = inbox & (node_xyz[:, 2] < z)"),
        ("桥只留最大连通块", "_largest_component(node_xyz, deck)"),
        ("水面高度上限 0.25", "WATER_LABEL_ZMAX = 0.25"),
        ("水面点级校正", "def fix_water_points("),
    ],
    "r01_purification/semantics/bridge.py": [
        ("只返回一座桥", "return bridges[:1]"),
    ],
    "r01_purification/semantics/water.py": [
        ("两侧同一条直线模型", "anchor = float("),
        ("峰位离粗线太远不认", "if abs(anchor - edge) > 1.5"),
        ("岸壁线拟合函数", "def fit_bank_lines("),
    ],
    "common/utils/cli.py": [
        ("命令行架次校验", "def pick_datasets("),
    ],
    "r01_purification/semantics/pipeline.py": [
        ("教师标签唯一入口", "def rule_labels("),
        ("流水线走 rule_labels", "rules, region, bridges, wz = rule_labels("),
        ("记录规则水位", 'stats["water_z_rules"]'),
        ("真视频相机标定配置入口", "CameraModel.from_json(cfg.vision.extrinsics)"),
    ],
    "r07_dataset/io/multiaqua.py": [
        ("MULTIAQUA 标定解析", "def load_camera_model("),
        ("MULTIAQUA 标签投影", "def project_labels("),
    ],
    "r07_dataset/scripts/import_multiaqua.py": [
        ("MULTIAQUA 工程布局转换", "LIDAR_COLUMNS"),
    ],
    "r07_dataset/scripts/train_multiaqua.py": [
        ("MULTIAQUA 跨模态监督训练", "SemanticNet("),
    ],
    "r07_dataset/tests/test_multiaqua.py": [
        ("MULTIAQUA 投影/标定测试", "def test_label_projection_and_mapping("),
    ],
    "r01_purification/preprocess/calib.py": [
        ("去畸变门限：比值", "TILT_RATIO_TOL"),
        ("去畸变门限：绝对差", "TILT_ABS_TOL"),
        ("两条件同时满足才退回", "if worse else"),
    ],
    "r07_dataset/scripts/train_semantics.py": [
        ("训练教师走 rule_labels", "rule_labels(fg, sv)"),
    ],
    "common/io/session.py": [
        ("统一会话装配", "def open_session("),
        ("统一帧读取", "def frame_reader("),
        ("去畸变自检唯一入口", "def resolve_deskew("),
    ],
    "common/utils/plotstyle.py": [
        ("六类配色唯一来源", "CLASS_HEX = {"),
        ("水面区域画方块", "def water_patch("),
    ],
    "r01_purification/legacy/berth.py": [
        ("泊位判据已归档", "def is_berth("),
    ],
    "r01_purification/semantics/nn.py": [
        ("跨模态注意力层", "class CrossModalAttention("),
        ("模态门控层", "class ModalityGate("),
    ],
    "r01_purification/semantics/fusion.py": [
        ("网络接入跨模态注意力", "self.cm = nn.CrossModalAttention("),
        ("网络接入模态门控", "self.gate = nn.ModalityGate("),
        ("图像 token 字段", "img_tokens: np.ndarray | None = None"),
        ("旧权重回退 concat", "cross = bool(int(dims[7])) if len(dims) >= 8 else False"),
    ],
    "r01_purification/tests/test_crossmodal.py": [
        ("跨模态梯度校验", "def test_cross_attention("),
        ("门控梯度校验", "def test_modality_gate("),
    ],
    "r03_keyframes/frontend/keyframe.py": [
        ("前 3 条至少 2 条（论文 B）", "votes_required: int = 2"),
        ("晃动阈值按比例上调（论文 B）", "self.thresh * cfg.adapt_gain"),
    ],
    "r04_time_offset/calib/preint.py": [
        ("IMU 反向预积分", "def backward_state("),
        ("常体旋量合成 IMU", "def synthetic_imu_from_twist("),
    ],
    "r04_time_offset/calib/timeoffset.py": [
        ("预积分三状态残差", "def residual_preint("),
        ("预积分位姿雅可比（地图点）", "def pose_jacobian_preint("),
        ("旧等速旋量基线保留", "def residual_map("),
    ],
}


def _skip(path: str) -> bool:
    parts = os.path.normpath(path).split(os.sep)
    return any(p in SKIP_DIRS for p in parts)


def check_compile() -> tuple[bool, str]:
    ok = compileall.compile_dir(ROOT, quiet=1, force=True,
                                rx=re.compile(r"[\\/](%s)[\\/]" % "|".join(SKIP_DIRS)))
    return bool(ok), "compileall 全部通过" if ok else "有文件编译失败"


def _modules() -> list[str]:
    mods = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if not f.endswith(".py"):
                continue
            rel = os.path.relpath(os.path.join(root, f), ROOT)[:-3]
            mod = rel.replace(os.sep, ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            mods.append(mod)
    return sorted(set(mods))


def check_import() -> tuple[bool, str]:
    bad = []
    mods = _modules()
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as exc:                      # noqa: BLE001
            bad.append(f"{m}: {type(exc).__name__}: {exc}")
    if bad:
        return False, "导入失败 %d 个：\n" % len(bad) + "\n".join(bad)
    return True, f"{len(mods)} 个模块全部导入成功"


def check_config() -> tuple[bool, str]:
    from common.config import PipelineCfg
    cfg = PipelineCfg()
    path = os.path.join(ROOT, "config", "default.json")
    if not os.path.exists(path):
        return False, "缺少 config/default.json"
    data = json.load(open(path, encoding="utf-8"))
    bad = [k for k in data if not hasattr(cfg, k)]
    if bad:
        return False, "未知顶层键：%s" % bad
    lines = []
    for k, v in data.items():
        if not isinstance(v, dict):
            continue
        sub = getattr(cfg, k)
        fields = {f.name for f in dc.fields(type(sub))}
        extra = [kk for kk in v if kk not in fields]
        if extra:
            bad.append(f"{k}.{extra}")
        lines.append(f"{k} {len(v)}/{len(fields)}")
    if bad:
        return False, "字段不匹配：%s" % bad
    return True, "配置键全部对齐（%s）" % "，".join(lines)


def _stats_keys(path: str, names: tuple[str, ...], store: bool,
                owners: tuple[str, ...] = ("res",)) -> set[str]:
    """从 AST 里抠 ``stats["k"]``（store=写入 / False=读取）以及 ``stats.update({...})``。"""
    import ast
    try:
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    except SyntaxError:
        return set()
    out: set[str] = set()
    pool = set(names)
    for node in ast.walk(tree):                    # `s = res.stats` 这类别名也要跟
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) \
                and node.value.attr == "stats" \
                and isinstance(node.value.value, ast.Name) \
                and node.value.value.id in owners:
            for t in node.targets:
                if isinstance(t, ast.Name):
                    pool.add(t.id)

    class V(ast.NodeVisitor):
        def visit_Subscript(self, node):
            if (isinstance(node.value, ast.Name) and node.value.id in pool
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                    and isinstance(node.ctx, ast.Store) == store):
                out.add(node.slice.value)
            self.generic_visit(node)

        def visit_Call(self, node):
            f = node.func
            if store and isinstance(f, ast.Attribute) and f.attr == "update" \
                    and isinstance(f.value, ast.Name) and f.value.id in pool:
                for a in node.args:                     # stats.update({...})
                    if isinstance(a, ast.Dict):
                        for k in a.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                out.add(k.value)
                for kw in node.keywords:                # stats.update(water_z=..., ...)
                    if kw.arg:
                        out.add(kw.arg)
            if store and isinstance(f, ast.Name) and f.id == "dict":
                for kw in node.keywords:                # stats = dict(n_raw=..., ...)
                    if kw.arg:
                        out.add(kw.arg)
            self.generic_visit(node)

    V().visit(tree)
    return out


def check_stats_keys() -> tuple[bool, str]:
    """脚本读的 stats 键，pipeline 必须真的写出来（防止改名后静默读空）。"""
    pipe = os.path.join(ROOT, "r01_purification", "semantics", "pipeline.py")
    if not os.path.exists(pipe):
        return False, "缺少 pipeline.py"
    writes = _stats_keys(pipe, ("stats",), True)
    # pipeline 里的 stats 是 dict(fg.stats) 起家，几何阶段的键也要算进来
    writes |= _stats_keys(os.path.join(ROOT, "r01_purification", "semantics", "geom.py"),
                          ("stats", "g", "out"), True, owners=("fg",))
    reads: dict[str, set[str]] = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "r*", "scripts", "*.py"))):
        name = os.path.basename(p)
        for k in _stats_keys(p, ("stats", "st", "row"), False):
            reads.setdefault(k, set()).add(name)
    missing = {k: sorted(v) for k, v in reads.items() if k not in writes}
    if missing:
        return False, "脚本读了 pipeline 没写的键：%s" % missing
    return True, "stats 键读写一致（pipeline 写 %d 个，脚本读 %d 个）" % (
        len(writes), len(reads))


def check_no_inline_assembly() -> tuple[bool, str]:
    """脚本里不许再手搓 `SemanticProcessor(...)` / `GeomProcessor(...)`。

    这正是 6666 水位差 1.45 m 的来源：一个入口问了去畸变自检、其他入口硬开。
    装配只允许走 `common/io/session.py`。
    """
    bad = []
    for p in sorted(glob.glob(os.path.join(ROOT, "r*", "scripts", "*.py"))):
        name = os.path.basename(p)
        text = open(p, encoding="utf-8").read()
        for pat in ("SemanticProcessor(", "GeomProcessor("):
            if pat in text:
                bad.append("%s: %s" % (name, pat[:-1]))
    if bad:
        return False, "脚本仍在手搓装配，请改用 io/session：%s" % bad
    return True, "脚本一律走 io/session 装配（无手搓）"


def check_markers() -> tuple[bool, str]:
    miss = []
    hit = 0
    for rel, items in MARKERS.items():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            miss.append(f"{rel}: 文件不存在")
            continue
        src = open(path, encoding="utf-8").read()
        for name, frag in items:
            if frag in src:
                hit += 1
            else:
                miss.append(f"{rel}: 缺「{name}」→ 期望包含 {frag!r}")
    if miss:
        return False, "关键实现缺失 %d 项：\n" % len(miss) + "\n".join(miss)
    return True, "%d 条关键实现全部在位" % hit


def check_runtime() -> tuple[bool, str]:
    """实跑一帧，把"物理上说得通"的几条断言量出来（与导出脚本/流水线同一套装配）。"""
    import numpy as np
    try:
        from common.config import PipelineCfg
        from common.io.session import frame_reader, open_session
        from r01_purification.semantics.water import estimate_water_level, water_region
    except Exception as exc:                          # noqa: BLE001
        return False, "导入流水线失败：%s" % exc
    try:
        cfg = PipelineCfg(dataset=PROBE_DATASET)
        cfg.vision.mode = "off"
        proc = open_session(cfg, kind="semantic", deskew_check=True, verbose=False)
        frame = next(frame_reader(cfg, max_frames=1).frames())
        res = proc.process(frame)
        fg = proc.geom_proc.process(frame)
    except Exception:                                 # noqa: BLE001
        return False, "实跑失败：\n" + traceback.format_exc(limit=3)

    wz = estimate_water_level(fg.xyz, fg.prior)
    reg = water_region(fg.xyz, wz, fg.prior)
    ax = reg.get("axis")
    if not ax:
        return False, "水面带没识别出来（%s）" % PROBE_DATASET

    n = np.asarray(ax["normal"], float)
    t = np.array([-n[1], n[0]])
    lab = res.point_labels
    msgs, ok = [], True

    m1 = lab == 1
    if m1.any():
        top = float(fg.xyz[m1, 2].max() - wz)
        msgs.append(f"水面点最高高出水位 {top:+.2f} m（限 {WATER_TOL}）")
        ok &= top <= WATER_TOL
    else:
        msgs.append("本帧无水面点（水面是空洞，可接受）")

    m3 = lab == 3
    if m3.any():
        xy = fg.xyz[m3, :2]
        u, v = xy @ t, xy @ n
        ln = [L for L in (ax.get("lines") or []) if L]
        vl = [L for L in ln if L["side"] == "左"][0]
        vr = [L for L in ln if L["side"] == "右"][0]
        hi, lo = vl["a"] * u + vl["b"], vr["a"] * u + vr["b"]
        out = float(((v > hi) | (v < lo)).mean())
        key = np.floor(xy / 2.0).astype(int)
        pts = set(map(tuple, key))
        seen, comps = set(), 0
        for k in pts:
            if k in seen:
                continue
            comps += 1
            stack, seen = [k], seen | {k}
            while stack:
                a = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        b = (a[0] + dx, a[1] + dy)
                        if b in pts and b not in seen:
                            seen.add(b)
                            stack.append(b)
        msgs.append(f"桥 {len(pts)} 个格 / {comps} 个连通块，越线 {out * 100:.1f}%")
        ok &= comps <= 1 and out <= BRIDGE_OUT_FRAC
    else:
        msgs.append("本帧无桥（可接受）")
    return bool(ok), "；".join(msgs)


def main() -> int:
    checks = [
        ("编译", check_compile),
        ("导入", check_import),
        ("配置", check_config),
        ("口径", check_stats_keys),
        ("装配", check_no_inline_assembly),
        ("关键实现", check_markers),
        ("实跑", check_runtime),
    ]
    rows, all_ok = [], True
    for name, fn in checks:
        try:
            ok, detail = fn()
        except Exception:                             # noqa: BLE001
            ok, detail = False, "自检本身异常：\n" + traceback.format_exc(limit=3)
        all_ok &= ok
        rows.append(dict(name=name, ok=ok, detail=detail))
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail.splitlines()[0] if detail else ''}")
        if not ok and detail:
            for line in detail.splitlines()[1:]:
                print("       " + line)

    out = os.path.join(ROOT, OUT_DIR)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(dict(ok=all_ok, checks=rows), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "audit_report.md"), "w", encoding="utf-8") as f:
        f.write("# 工程自检报告\n\n")
        f.write("结论：**%s**\n\n" % ("全部通过" if all_ok else "有失败项"))
        for r in rows:
            f.write("## %s %s\n\n```\n%s\n```\n\n" % ("✅" if r["ok"] else "❌", r["name"], r["detail"]))
    print("\n报告：%s" % os.path.join(OUT_DIR, "audit_report.md"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())