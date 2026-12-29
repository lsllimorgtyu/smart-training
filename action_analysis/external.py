"""外部公开数据集接入：RacketVision（职业比赛视频）的抓取与可用性探测。

为什么要单独一个模块：
    公开数据集里只有 RacketVision 是「不用申请、不用邮件、体积可控」的职业比赛素材，
    但它是双人对拉的广播机位，不是给单人技术分析拍的。所以「下下来」不等于「能用」，
    得先探测每个片段能不能稳定锁住一个球员、人够不够大。这个模块把这两件事做完。

用法：
    python -m action_analysis.external --list
    python -m action_analysis.external --fetch 2
    python -m action_analysis.external --probe
    python -m action_analysis.external --probe --probe-limit 8

数据来源：
    RacketVision (AAAI 2026 Oral)，linfeng302/RacketVision，乒乓球 780 个回合片段 / 2.26 GB。
    走 hf-mirror.com 镜像，官方站点在本机不可达。
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request

REPO = "linfeng302/RacketVision"
MIRROR = "https://hf-mirror.com"
TREE_API = "%s/api/datasets/%s/tree/main/tabletennis/videos" % (MIRROR, REPO)
RESOLVE = "%s/datasets/%s/resolve/main/tabletennis/videos/" % (MIRROR, REPO)

DEFAULT_OUT = os.path.join("dataset", "external", "racketvision", "tabletennis")
DEFAULT_PROBE = os.path.join("dataset", "external", "racketvision", "probe.csv")

# 小于这个体积的文件一定是 429 之类的错误页，不是视频
MIN_VALID_BYTES = 50000


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_clips():
    """返回 (文件名列表, 场次统计)。"""
    data = json.loads(_get(TREE_API, timeout=45).decode("utf-8"))
    names = sorted(os.path.basename(x["path"]) for x in data if x["type"] == "file")
    matches = {}
    for n in names:
        matches.setdefault(n.split("_")[0], 0)
        matches[n.split("_")[0]] += 1
    return names, matches


def fetch(names, out_dir, per_match=1, pause=0.6, quiet=False):
    """每场取前 per_match 个片段；已存在且体积正常的直接跳过。"""
    os.makedirs(out_dir, exist_ok=True)
    seen = {}
    picks = []
    for n in names:
        m = n.split("_")[0]
        if seen.get(m, 0) < per_match:
            picks.append(n)
            seen[m] = seen.get(m, 0) + 1

    ok, skipped, failed = 0, 0, []
    for i, n in enumerate(picks, 1):
        dst = os.path.join(out_dir, n)
        if os.path.exists(dst) and os.path.getsize(dst) > MIN_VALID_BYTES:
            skipped += 1
            continue
        got = False
        for attempt in range(4):
            try:
                blob = _get(RESOLVE + n, timeout=120)
                if len(blob) > MIN_VALID_BYTES:
                    with open(dst, "wb") as fh:
                        fh.write(blob)
                    ok += 1
                    got = True
                    break
            except urllib.error.HTTPError as exc:
                # 镜像站限流，退避后重试；其他 4xx 直接放弃
                if exc.code == 429:
                    time.sleep(4 + attempt * 5)
                    continue
                break
            except Exception:
                time.sleep(2 + attempt * 3)
        if not got:
            failed.append(n)
        if not quiet and i % 5 == 0:
            print("  %d/%d  新增 %d  跳过 %d  失败 %d" % (i, len(picks), ok, skipped, len(failed)))
        time.sleep(pause)
    return ok, skipped, failed


def probe(files, limit=None, roi="auto", stride=2, max_frames=180):
    """逐片段测姿态可提取性，返回指标行。"""
    import numpy as np

    from .pose import PoseExtractor
    from . import subject

    files = files[:limit] if limit else files
    ex = PoseExtractor(process_width=640)
    rows = []
    for i, path in enumerate(files, 1):
        row = {"file": os.path.basename(path), "detect": 0.0, "locked": "",
               "coverage": 0.0, "shoulder_w": 0.0, "travel_sw": 0.0, "verdict": ""}
        try:
            d = ex.extract(path, stride=stride, max_frames=max_frames, roi=roi)
            a, v = d["frames"], d["valid"]
            rate = float(v.sum()) / max(1, len(v))
            row["detect"] = round(rate, 3)
            mask, info = subject.select(a, v)
            row["locked"] = info.get("locked", "")
            row["coverage"] = round(float(info.get("coverage") or 0.0), 3)
            if mask.sum() > 5:
                m = mask
                sw = float(np.median(np.abs(a[m, 11, 0] - a[m, 12, 0])))
                wx = a[m, 16, 0]
                row["shoulder_w"] = round(sw, 4)
                row["travel_sw"] = round(float(wx.max() - wx.min()) / max(sw, 1e-6), 2)
            row["verdict"] = _verdict(row, roi)
        except Exception as exc:  # 坏文件不该中断整批
            row["verdict"] = "打不开: %s" % exc
        rows.append(row)
        print("  [%d/%d] %-18s %s" % (i, len(files), row["file"], row["verdict"]))
    ex.close()
    return rows


def _verdict(row, roi="auto"):
    """给片段做体检。这里只判断「能不能测」，不判断「能不能当标准」。

    曾经用「肩宽占画面比例太小」直接否掉素材，那是错的：同一段素材人为降采样到
    处理后肩宽仅 22px，挥拍行程偏差仍只有 1%、肘角跨度偏差 7%，偏差不随分辨率
    单调变化。像素不是瓶颈，别再用它否决素材。
    真正决定能不能当标准的是「有没有动作标签」和「机位是否与分析素材一致」，
    这两件事在数据本身里，不在这些数值里。

    注意 `subject.select` 的 roi 参数只写进 info 做记录，不参与判定；
    真正把画面裁到一侧的是 `PoseExtractor.extract(roi=...)`。
    所以只要裁剪生效，画面里就只剩一个人，期望值始终是 single。
    """
    if row["detect"] < 0.85:
        return "检出率低，弃用"
    if row["locked"] in ("left", "right"):
        if roi in ("left", "right", "center"):
            return "裁剪区内仍有两人，换一侧或弃用"
        return "双人画面，需指定 --roi"
    if row["locked"] == "unstable" or row["coverage"] < 0.9:
        return "锁定不稳（串人），弃用"
    if row["travel_sw"] > 15:
        # 一个肩宽 5% 画面宽的人挥出 15 个肩宽，物理上不成立，多半是检错或串人
        return "轨迹异常（疑似检错），弃用"
    if row["travel_sw"] < 1.5:
        return "行程偏短，可能没挥拍"
    if row["shoulder_w"] < 0.012:
        # 1920 宽下肩宽不足 23px，640 带宽下只剩 8px，这个尺度确实测不准
        return "人体过小（肩宽<23px），只作趋势参考"
    return "可用"


def _write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = ["file", "detect", "locked", "coverage", "shoulder_w", "travel_sw", "verdict"]
    with open(path, "w", encoding="utf-8-sig") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")


def sequence_from_landmarks(frames, valid=None, fps=30.0, width=None, height=None,
                            times=None, stride=1):
    """把「已经是 MediaPipe 33 点」的外部数据包成 features 能吃的序列。

    公开数据集里有几个直接给关键点（比如 figshare 上那个 34 名省级运动员的数据集，
    step1_track.xlsx 就是 MediaPipe 原始输出）。这类数据不需要再跑一遍视频，
    但下游 `features.build_series` 要的是一个固定结构的 dict，所以在这里统一。

    frames  [T, 33, 4]，最后一维是 x, y, z, visibility；x/y 必须是**归一化**到 0-1 的
            图像坐标（y 向下），否则肩宽基准会失真。
    valid   可选，[T] 布尔；不给就按「该帧手腕坐标不全为 0」判断。
    times   可选，真实的逐帧时间戳（秒）。**强烈建议给**。
    stride  抽帧间隔。外部数据常常不是逐帧的（每 2 帧取 1、或 120fps 降采样到 30fps），
            不告诉这里的话时间轴会被压缩，算出来的速度会成倍偏大。

    速度类的指标（peak_wrist_speed、tempo_ratio）对时间轴极其敏感：
    dt 差一倍，速度就差一倍。所以宁可传 times，也别指望默认值蒙对。
    """
    import numpy as np

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (33, 4):
        raise ValueError("frames 需要是 [T,33,4]，收到的是 %s" % (arr.shape,))
    if arr.shape[0] < 2:
        raise ValueError("至少要 2 帧才能构成序列")

    if valid is None:
        # 全零行是检出失败时的占位
        valid = ~np.all(np.abs(arr[:, :, :3]) < 1e-6, axis=(1, 2))
    valid = np.asarray(valid, dtype=bool)

    fps = float(fps) if fps and 1.0 < float(fps) <= 240 else 30.0
    stride = max(1, int(stride))
    if times is not None:
        t = np.asarray(times, dtype=np.float32)
        if t.size != arr.shape[0]:
            raise ValueError("times 长度 %d 与帧数 %d 不一致" % (t.size, arr.shape[0]))
    else:
        t = (np.arange(arr.shape[0], dtype=np.float32) * stride) / fps

    # 宽高只用于各向异性校正（x 按宽、y 按高归一化），缺省按 16:9 估
    w = int(width) if width else 1920
    h = int(height) if height else 1080

    return {
        "frames": arr,
        "valid": valid,
        "times": t,
        "frame_indices": np.arange(arr.shape[0], dtype=np.int32) * stride,
        "fps": fps,
        "stride": stride,
        "width": w,
        "height": h,
        "total_frames": int(arr.shape[0] * stride),
        "duration": float(t[-1] - t[0]) if t.size > 1 else float(1.0 / fps),
        "roi": "auto",
    }


def inspect_table(path, rows=5):
    """打印 xlsx/csv 的结构，供接入外部数据集时确认列名。

    figshare 上的关键点数据集（step1_track.xlsx 等）不提供 schema 说明，
    与其猜列名，不如先把表头和前几行打出来看清楚。
    """
    import pandas as pd

    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        book = pd.ExcelFile(path)
        print("工作表：%s" % ", ".join(book.sheet_names))
        for name in book.sheet_names[:5]:
            df = book.parse(name, nrows=rows)
            cols = list(df.columns)
            print("\n[%s] %d 列 × 前 %d 行" % (name, len(cols), len(df)))
            print("列名：%s" % cols[:24])
            if cols:
                print(df.iloc[:, :10].to_string(max_cols=10))
    else:
        df = pd.read_csv(path, nrows=rows)
        print("%d 列 × 前 %d 行" % (df.shape[1], len(df)))
        print("列名：%s" % list(df.columns)[:24])
        print(df.iloc[:, :10].to_string(max_cols=10))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m action_analysis.external",
        description="公开数据集接入：抓取 RacketVision 职业比赛片段并探测可用性",
    )
    parser.add_argument("--list", action="store_true", help="列出可用的片段与场次统计")
    parser.add_argument("--fetch", type=int, metavar="N", help="每场下载 N 个片段")
    parser.add_argument("--probe", action="store_true", help="对已下载片段测姿态可用性")
    parser.add_argument("--probe-limit", type=int, default=None, help="只测前 N 个")
    parser.add_argument("--inspect", metavar="PATH", help="打印 xlsx/csv 的结构（核对列名用）")
    parser.add_argument("--roi", default="auto", choices=["auto", "left", "right", "center"],
                        help="画面里有两个球员时指定分析哪一侧")
    parser.add_argument("--out", default=DEFAULT_OUT, help="视频存放目录")
    parser.add_argument("--csv", default=DEFAULT_PROBE, help="探测结果输出路径")
    args = parser.parse_args(argv)

    if args.inspect:
        inspect_table(args.inspect)
        return 0

    names, matches = list_clips()

    if args.list:
        print("RacketVision 乒乓球片段：%d 个，来自 %d 场比赛" % (len(names), len(matches)))
        for m in sorted(matches, key=lambda x: (len(x), x)):
            print("  %-10s %d 个" % (m, matches[m]))
        return 0

    if args.fetch:
        print("每场取 %d 个片段 → %s" % (args.fetch, args.out))
        ok, skipped, failed = fetch(names, args.out, per_match=args.fetch)
        print("完成：新增 %d，已存在跳过 %d，失败 %d" % (ok, skipped, len(failed)))
        if failed:
            print("失败清单（多为镜像限流，重跑即可续传）：%s" % ", ".join(failed[:8]))
        return 0

    if args.probe:
        files = []
        for n in names:
            p = os.path.join(args.out, n)
            if os.path.exists(p) and os.path.getsize(p) > MIN_VALID_BYTES:
                files.append(p)
        if not files:
            print("还没下载任何片段，先跑 --fetch")
            return 1
        print("探测 %d 个片段（roi=%s）" % (len(files), args.roi))
        rows = probe(files, limit=args.probe_limit, roi=args.roi)
        _write_csv(rows, args.csv)
        good = sum(1 for r in rows if r["verdict"] == "可用")
        print("\n可用 %d / %d，明细写入 %s" % (good, len(rows), args.csv))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
