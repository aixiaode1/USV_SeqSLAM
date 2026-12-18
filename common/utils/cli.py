# -*- coding: utf-8 -*-
"""命令行小工具：把 ``sys.argv[1:]`` 变成一批**合法的架次名**。

以前几个导出脚本直接写 ``sys.argv[1:] or DATASETS``，于是：

* ``python r01_purification/scripts/export_water.py -h`` → 把 ``-h`` 当架次名，去读 ``-h_radar.csv``，
  抛一个莫名其妙的 ``FileNotFoundError``；
* ``python r01_purification/scripts/export_water.py 6666x``（打错字）→ 同上；
* ``export_semantics_map.py`` 更安静：打印一行"跳过"就退出 0，看着像跑成功了。

统一走这里：``-h/--help`` 打用法，写错的架次名直接报错并列出可选值（退出码 2）。

输入：
    ``argv``   ``sys.argv[1:]``
    ``known``  该脚本认可的架次名（一般是模块里的 ``DATASETS``）
    ``script`` 脚本名（只用于打印用法）
输出：
    ``list[str]``：要处理的架次名；``argv`` 为空时返回 ``known`` 全量
"""

from __future__ import annotations

import sys

# ==== 可调参数 ====
EXIT_BAD_ARG = 2          # 参数错误时的退出码（与 argparse 一致）
HELP_FLAGS = ("-h", "--help", "-?", "/?")


def pick_datasets(argv: list[str] | None, known, script: str = "") -> list[str]:
    """校验并返回架次名列表；``-h`` 打印用法后正常退出。"""
    known = list(known)
    args = list(argv or [])
    name = script or "脚本"

    if any(a in HELP_FLAGS for a in args):
        print(f"用法: python {name} [架次 ...]")
        print(f"可选架次: {' '.join(known)}")
        print(f"不给参数 = 全部: {' '.join(known)}")
        raise SystemExit(0)

    if not args:
        if not known:
            print(f"{name}: 没有可处理的架次（DATASETS 为空）", file=sys.stderr)
            raise SystemExit(EXIT_BAD_ARG)
        return known

    bad = [a for a in args if a not in known]
    if bad:
        print(f"{name}: 未知架次 {', '.join(bad)}", file=sys.stderr)
        print(f"可选架次: {' '.join(known)}", file=sys.stderr)
        raise SystemExit(EXIT_BAD_ARG)
    seen, out = set(), []
    for a in args:                       # 去重且保序
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out