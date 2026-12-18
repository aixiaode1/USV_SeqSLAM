# -*- coding: utf-8 -*-
"""从远程 zip 按需提取文件（只下载选中的条目，不落整个压缩包）。

用于带宽受限时查看/抽取公开数据集样本，例如 MULTIAQUA：
    python r07_dataset/fetch_remote_zip.py ^
        --url https://data.lmi.link/datasets/MULTIAQUA_full_sample.zip ^
        --out E:\\...\\raw_data\\public\\MULTIAQUA_full_sample ^
        --match "annotations/*" --match "data/lidar/*" --match "calibration/*"

输入：
    `--url` 远程 zip 的 HTTP(S) 地址
    `--match` 可重复的 glob（对 zip 内路径做 fnmatch；不写则默认全部）
    `--list` 只列目录和大小，不下载
输出：
    `<out>/<zip 内相对路径>`；`<out>/_fetch_manifest.json` 记录下载清单
    控制台打印每个下载组的大小与文件数
可调参数：
    `--max-group-mb` 单次连续范围下载上限（默认 32 MB）
    `--min-group-gap` 相邻选中条目间隔小于该字节数时合并成一次范围请求（默认 1024）
    `--overwrite` 覆盖已有文件；默认跳过
    `--timeout` 单次 curl 超时秒数（默认 3600）
    `--no-ipv4` 不强制 IPv4（默认使用 `curl -4`）
    curl 内置连接超时 20 s、低速中止（<1 KB/s 持续 60 s），避免受限链路挂死

实现：
    1. 用 HEAD 取总长度，读末尾 64 KB 找 EOCD（含 ZIP64）；
    2. 只下载中央目录并解析条目（含 ZIP64 extra 里的 size/offset）；
    3. 把选中条目按本地偏移分组，相邻条目合并成一次 Range 下载；
    4. 在内存里按本地头解析、deflate 解压，写出原相对路径。
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import struct
import sys
import tempfile
import zlib
from dataclasses import dataclass

# ============================ 可调参数（只改这一段） ============================
DEFAULT_TIMEOUT = 3600
TAIL_BYTES = 65557
MAX_GROUP_BYTES = 32 * 1024 * 1024
MIN_GROUP_GAP = 1024
# ==============================================================================

EOCD_SIG = b"PK\x05\x06"
CD_SIG = b"PK\x01\x02"
LOCAL_SIG = b"PK\x03\x04"
ZIP64_LOCATOR_SIG = b"PK\x06\x07"
ZIP64_EOCD_SIG = b"PK\x06\x06"


@dataclass
class Entry:
    name: str
    csize: int
    usize: int
    offset: int
    method: int
    flags: int
    crc: int


def _curl_bin() -> str:
    return "curl.exe" if os.name == "nt" and shutil.which("curl.exe") else "curl"


def _run_curl(args: list[str], timeout: int) -> bytes:
    """跑一次 curl；输入 URL 参数需由调用方拼好。返回 stdout 字节。"""
    import subprocess

    cmd = [_curl_bin(), "-sS", "-f", "-L", "--retry", "5", "--retry-delay", "2",
           "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "60",
           "--max-time", str(timeout)] + args
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError("curl 失败(exit=%d): %s" % (proc.returncode, err[:500]))
    return proc.stdout


def get_range(url: str, start: int, end: int, timeout: int,
              ipv4: bool = True) -> bytes:
    """下载闭区间 [start, end]；用临时文件避开大块 stdout 管道。"""
    if end < start:
        raise ValueError("非法范围 %d..%d" % (start, end))
    fd, tmp = tempfile.mkstemp(prefix="remotezip_", suffix=".part")
    os.close(fd)
    try:
        args = []
        if ipv4:
            args += ["-4"]
        args += ["-r", "%d-%d" % (start, end), "-o", tmp, url]
        _run_curl(args, timeout)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def get_total_size(url: str, timeout: int, ipv4: bool = True) -> int:
    # HEAD 偶发不支持；用 0-0 范围拿 Content-Range 更稳
    args = (["-4"] if ipv4 else []) + ["-r", "0-0", "-D", "-", "-o", os.devnull, url]
    cmd = [_curl_bin(), "-sS", "-L", "--retry", "5", "--retry-delay", "2",
           "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "60",
           "--max-time", str(timeout)] + args
    import subprocess
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError("取总长度失败: %s" % err[:500])
    text = proc.stdout.decode("latin-1", "replace")
    for line in text.splitlines():
        if line.lower().startswith("content-range:"):
            try:
                return int(line.rsplit("/", 1)[1])
            except ValueError:
                pass
    # 退化：HEAD
    args = (["-4"] if ipv4 else []) + ["-I", url]
    proc = subprocess.run([_curl_bin(), "-sS", "-L", "--max-time", str(timeout)] + args,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for line in proc.stdout.decode("latin-1", "replace").splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError("响应里没有 Content-Range / Content-Length")


def parse_central_directory(data: bytes) -> list[Entry]:
    entries: list[Entry] = []
    p = 0
    while p + 46 <= len(data):
        if data[p:p + 4] != CD_SIG:
            break
        (_, _vm, _vn, flags, method, _mt, _md, crc, csize, usize,
         nlen, elen, clen, _disk, _iattr, _eattr, off) = struct.unpack_from(
            "<4sHHHHHHIIIHHHHHII", data, p)
        name_raw = data[p + 46:p + 46 + nlen]
        name = name_raw.decode("utf-8" if flags & 0x800 else "cp437", "replace")
        extra = data[p + 46 + nlen:p + 46 + nlen + elen]
        if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or off == 0xFFFFFFFF:
            z = _zip64_extra(extra)
            if z:
                vals = list(z)
                if usize == 0xFFFFFFFF and vals:
                    usize = vals.pop(0)
                if csize == 0xFFFFFFFF and vals:
                    csize = vals.pop(0)
                if off == 0xFFFFFFFF and vals:
                    off = vals.pop(0)
        entries.append(Entry(name=name, csize=int(csize), usize=int(usize),
                             offset=int(off), method=int(method),
                             flags=int(flags), crc=int(crc)))
        p += 46 + nlen + elen + clen
    return entries


def _zip64_extra(extra: bytes) -> tuple[int, ...]:
    p = 0
    while p + 4 <= len(extra):
        header_id, size = struct.unpack_from("<HH", extra, p)
        p += 4
        if header_id == 0x0001:
            body = extra[p:p + size]
            return struct.unpack_from("<%dQ" % (size // 8), body)
        p += size
    return ()


def fetch_directory_info(url: str, timeout: int, ipv4: bool = True):
    total = get_total_size(url, timeout, ipv4)
    start = max(0, total - TAIL_BYTES)
    tail = get_range(url, start, total - 1, timeout, ipv4)
    pos = tail.rfind(EOCD_SIG)
    if pos < 0:
        raise RuntimeError("zip 尾部找不到 EOCD")
    (_sig, _disk, _cd_disk, _n_disk, n_total, cd_size, cd_off,
     _clen) = struct.unpack_from("<4sHHHHIIH", tail, pos)
    if n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        loc = tail.rfind(ZIP64_LOCATOR_SIG)
        if loc < 0:
            raise RuntimeError("zip64 中央目录缺少 locator")
        z64_off = struct.unpack_from("<Q", tail, loc + 8)[0]
        z = get_range(url, z64_off, z64_off + 55, timeout, ipv4)
        if z[:4] != ZIP64_EOCD_SIG:
            raise RuntimeError("zip64 EOCD 签名不对")
        (_, _zsize, _vm, _vn, _disk, _cd_disk, _n_disk, n_total,
         cd_size, cd_off) = struct.unpack_from("<4sQHHIIQQQQ", z, 0)
    cd = get_range(url, cd_off, cd_off + cd_size - 1, timeout, ipv4)
    entries = parse_central_directory(cd)
    if n_total and len(entries) != n_total:
        print("[warn] 中央目录条目数 %d 与 EOCD 声明 %d 不一致"
              % (len(entries), n_total), file=sys.stderr)
    return total, entries


def group_entries(entries: list[Entry], max_group: int, min_gap: int):
    """按本地偏移相邻程度分组；返回 [(start, end, [Entry...])]。"""
    selected = sorted(entries, key=lambda e: e.offset)
    groups: list[tuple[int, int, list[Entry]]] = []
    cur: list[Entry] = []
    cur_end = -1
    for e in selected:
        guess_end = e.offset + 30 + len(e.name.encode("utf-8")) + 256 + e.csize
        if cur and (e.offset - cur_end > min_gap
                    or (guess_end - cur[0].offset) > max_group):
            groups.append((cur[0].offset, cur_end, cur))
            cur = []
        if not cur:
            cur_end = -1
        cur.append(e)
        cur_end = max(cur_end, guess_end)
    if cur:
        groups.append((cur[0].offset, cur_end, cur))
    return groups


def extract_entry_from(buf: bytes, base_offset: int, entry: Entry) -> bytes:
    """从以 base_offset 为起点的连续二进制里解出某个条目（含本地头）。"""
    rel = entry.offset - base_offset
    if rel < 0 or rel + 30 > len(buf):
        raise ValueError("缓冲区里没有 %s 的本地头" % entry.name)
    if buf[rel:rel + 4] != LOCAL_SIG:
        raise ValueError("%s 本地头签名不对" % entry.name)
    (_, _vn, _flags, method, _mt, _md, _crc, _csize, _usize,
     nlen, elen) = struct.unpack_from("<4sHHHHHIIIHH", buf, rel)
    data_start = rel + 30 + nlen + elen
    data_end = data_start + entry.csize
    if data_end > len(buf):
        raise ValueError("%s 压缩数据被截断（需要 %d，只有 %d）"
                         % (entry.name, data_end, len(buf)))
    raw = buf[data_start:data_end]
    if method == 0:
        out = raw
    elif method == 8:
        out = zlib.decompress(raw, -15)
    else:
        raise ValueError("%s 使用不支持的压缩方法 %d" % (entry.name, method))
    if len(out) != entry.usize:
        raise ValueError("%s 解压长度 %d != %d" % (entry.name, len(out), entry.usize))
    if zlib.crc32(out) & 0xFFFFFFFF != entry.crc:
        raise ValueError("%s CRC 校验失败" % entry.name)
    return out


def safe_join(root: str, rel: str) -> str:
    rel = rel.replace("\\", "/")
    parts = [p for p in rel.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError("拒绝解压到上级目录: %s" % rel)
    path = os.path.abspath(os.path.join(root, *parts))
    root_abs = os.path.abspath(root)
    if not (path == root_abs or path.startswith(root_abs + os.sep)):
        raise ValueError("解压路径越界: %s" % rel)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="从远程 zip 按需提取选中文件")
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", action="append", default=None,
                    help="zip 内路径 glob，可重复；不传则选全部")
    ap.add_argument("--list", action="store_true", help="只列目录，不下载")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument("--max-group-mb", type=float, default=MAX_GROUP_BYTES / 1024 ** 2)
    ap.add_argument("--min-group-gap", type=int, default=MIN_GROUP_GAP)
    ap.add_argument("--no-ipv4", action="store_true")
    args = ap.parse_args()
    ipv4 = not args.no_ipv4

    total, all_entries = fetch_directory_info(args.url, args.timeout, ipv4)
    entries = [e for e in all_entries if not e.name.endswith("/")]
    if args.match:
        entries = [e for e in entries
                   if any(fnmatch.fnmatchcase(e.name, pat) for pat in args.match)]
    print("zip 大小 %.1f MB，中央目录 %d 个文件，选中 %d 个"
          % (total / 1e6, len(all_entries), len(entries)))
    if args.list:
        for e in entries:
            print("%10d  %s" % (e.usize, e.name))
        return 0
    if not entries:
        print("没有匹配到条目")
        return 0

    os.makedirs(args.out, exist_ok=True)
    groups = group_entries(entries, int(args.max_group_mb * 1024 ** 2),
                           args.min_group_gap)
    print("分成 %d 个下载组，最大组 %.1f MB" % (
        len(groups), max((g[1] - g[0]) for g in groups) / 1e6))

    manifest = {"url": args.url, "out": os.path.abspath(args.out),
                "entries": [], "groups": []}
    for gi, (start, end, group) in enumerate(groups):
        end = min(total - 1, end)
        need = [e for e in group
                if args.overwrite or not os.path.exists(safe_join(args.out, e.name))]
        if not need:
            print("[%d/%d] 跳过（已存在）%d 个文件" % (gi + 1, len(groups), len(group)))
            continue
        print("[%d/%d] 下载 %d 个文件，范围 %.1f MB ..."
              % (gi + 1, len(groups), len(need), (end - start + 1) / 1e6))
        try:
            buf = get_range(args.url, start, end, args.timeout, ipv4)
        except Exception as exc:                             # noqa: BLE001
            print("  组下载失败，改逐条：%s" % exc, file=sys.stderr)
            buf = b""
        ok = 0
        for e in need:
            try:
                if buf:
                    data = extract_entry_from(buf, start, e)
                else:
                    end1 = min(total - 1, e.offset + 30 + len(e.name.encode("utf-8"))
                               + 256 + e.csize)
                    one = get_range(args.url, e.offset, end1, args.timeout, ipv4)
                    data = extract_entry_from(one, e.offset, e)
                path = safe_join(args.out, e.name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
                manifest["entries"].append({"name": e.name, "size": len(data)})
                ok += 1
            except Exception as exc:                         # noqa: BLE001
                print("  [失败] %s: %s" % (e.name, exc), file=sys.stderr)
        manifest["groups"].append({"start": start, "end": end,
                                   "files": len(group), "extracted": ok,
                                   "bytes": len(buf)})
        print("  -> 写出 %d 个文件" % ok)

    # 合并已有清单（重复运行/分段下载时不丢旧记录）
    mpath = os.path.join(args.out, "_fetch_manifest.json")
    old = None
    if os.path.exists(mpath):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                old = json.load(f)
        except Exception:                                    # noqa: BLE001
            old = None
    if old and "entries" in old:
        by = {x["name"]: x for x in old["entries"]}
        for x in manifest["entries"]:
            by[x["name"]] = x
        manifest["entries"] = [by[k] for k in sorted(by)]
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("汇总：写出 %d 条，清单 %s" % (len(manifest["entries"]), mpath))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
