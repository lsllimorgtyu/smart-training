# -*- coding: utf-8 -*-
"""figshare 外部参考数据集接入。

数据集：Table Tennis Forehand Stroke Mediapipe Datasets（figshare 28881086，CC BY 4.0）
        34 名省级运动员的正手击球，step1_track.xlsx 存的是 MediaPipe 原始 33 点 3D 坐标，
        与系统自己的 pose.py 同源，因此可以直接进 features，不必再跑一遍视频。

用法：
    # 先看结构（列名未知时这是第一步）
    python -m action_analysis.figshare --inspect dataset/figshare/Stroke_Data/P1/step1_track.xlsx

    # 再生成标准
    python -m action_analysis.figshare --build dataset/figshare/Stroke_Data --action 正手攻球 --fps 30

为什么 fps 必须显式给：peak_wrist_speed / swing_time / tempo_ratio 三项直接依赖时间轴，
dt 错一倍速度就错一倍（以前踩过：stride 没处理，速度从 8.20 虚高到 10.88）。
数据集没有记录帧率，所以不传 --fps 时这三项一律跳过，继续沿用人工区间。
"""

import glob
import json
import os
import re
import sys

import numpy as np

# 依赖时间轴的三项，缺 fps 时不能用来覆盖人工值
TIME_KEYS = ("peak_wrist_speed", "swing_time", "tempo_ratio")

TRACK_FILE = "step1_track.xlsx"
SEG_FILE = "step3_segments_fly_hit.xlsx"

_WIDE_RE = re.compile(r"^([xyz])[_\- ]?(?:point|kp|joint|landmark)?[_\- ]?(\d{1,2})$", re.I)


# ---------------------------------------------------------------- 读取与识别

def read_sheets(path):
    """把一个表格文件读成 {sheet名: DataFrame}。"""
    import pandas as pd

    low = path.lower()
    if low.endswith((".xlsx", ".xlsm", ".xls")):
        engine = "openpyxl" if low.endswith((".xlsx", ".xlsm")) else None
        return pd.read_excel(path, sheet_name=None, header=0, engine=engine)
    if low.endswith((".csv", ".txt")):
        return {"csv": pd.read_csv(path)}
    raise ValueError("不认识的文件类型: %s" % os.path.basename(path))


def _numeric_columns(df):
    import pandas as pd

    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def detect_layout(df):
    """判断一张表是「宽表」（每行一帧，x0..x32 各一列）还是「长表」（每行一个点）。

    返回 (layout, mapping)：
        ("wide", {0: {"x": 列名, "y": ..., "z": ...}, ...})
        ("long", {"id": 列名, "x": 列名, "y": ..., "z": ...})
        (None, {}) 表示认不出来
    """
    cols = [str(c) for c in df.columns]

    # 宽表：列名里能抠出「轴 + 点序号」
    wide = {}
    for c in cols:
        m = _WIDE_RE.match(c.strip())
        if not m:
            continue
        axis, idx = m.group(1).lower(), int(m.group(2))
        if 0 <= idx <= 32:
            wide.setdefault(idx, {})[axis] = c
    complete = [i for i, d in wide.items() if {"x", "y"}.issubset(d)]
    if len(complete) >= 20:
        return "wide", wide

    # 长表：一列点序号 + 三列坐标
    lower = {c: c.strip().lower() for c in cols}
    id_col = None
    for c in cols:
        n = lower[c]
        if any(k in n for k in ("landmark", "point", "joint", "keypoint", "kp_id")) \
                and not any(a in n for a in ("_x", "_y", "_z")):
            id_col = c
            break
    axis_cols = {}
    for c in cols:
        n = lower[c].strip()
        for axis in ("x", "y", "z"):
            if n in (axis, axis + "_pos", "pos_" + axis, "coord_" + axis, axis + "_coord"):
                axis_cols.setdefault(axis, c)
    if id_col is not None and {"x", "y"}.issubset(axis_cols):
        mapping = dict(axis_cols)
        mapping["id"] = id_col
        return "long", mapping

    return None, {}


def _fill_visibility(arr):
    """补第 4 列 visibility。外部数据没有这个量时按 1.0 处理（全部可信）。"""
    if arr.shape[2] >= 4:
        vis = arr[:, :, 3]
        vis[~np.isfinite(vis)] = 0.0
        arr[:, :, 3] = vis
    return arr


def layout_to_frames(df, layout, mapping, width=None, height=None):
    """把一张表转成 [T, 33, 4]。坐标若是像素值，会按 width/height 归一化。"""
    if layout == "wide":
        n_row = len(df)
        arr = np.zeros((n_row, 33, 4), dtype=np.float32)
        for idx, axes in mapping.items():
            if idx > 32 or "x" not in axes or "y" not in axes:
                continue
            arr[:, idx, 0] = df[axes["x"]].to_numpy(dtype=np.float32)
            arr[:, idx, 1] = df[axes["y"]].to_numpy(dtype=np.float32)
            arr[:, idx, 2] = df[axes["z"]].to_numpy(dtype=np.float32) if "z" in axes else 0.0
            arr[:, idx, 3] = 1.0
    elif layout == "long":
        ids = df[mapping["id"]].to_numpy()
        order = np.unique(ids)
        # 长表按行序推进：每 33 行一帧
        n_row = len(df)
        if n_row % len(order) != 0:
            raise ValueError("长表行数 %d 不是点数 %d 的整数倍，无法按帧切分" % (n_row, len(order)))
        n_frame = n_row // len(order)
        arr = np.zeros((n_frame, 33, 4), dtype=np.float32)
        x = df[mapping["x"]].to_numpy(dtype=np.float32)
        y = df[mapping["y"]].to_numpy(dtype=np.float32)
        z = df[mapping["z"]].to_numpy(dtype=np.float32) if "z" in mapping else np.zeros(n_row, np.float32)
        idx_series = ids.reshape(n_frame, len(order))
        arr[:, :, 0] = x.reshape(n_frame, len(order))
        arr[:, :, 1] = y.reshape(n_frame, len(order))
        arr[:, :, 2] = z.reshape(n_frame, len(order))
        arr[:, :, 3] = 1.0
    else:
        raise ValueError("认不出表格布局")

    # 像素坐标 -> 归一化
    xmax = float(np.nanmax(np.abs(arr[:, :, 0]))) if arr.size else 0.0
    ymax = float(np.nanmax(np.abs(arr[:, :, 1]))) if arr.size else 0.0
    if xmax > 1.5 or ymax > 1.5:
        if not width or not height:
            raise ValueError(
                "坐标不像归一化值（x 最大 %.1f，y 最大 %.1f），需要 --size 宽x高 才能换算"
                % (xmax, ymax))
        arr[:, :, 0] /= float(width)
        arr[:, :, 1] /= float(height)
    return _fill_visibility(np.nan_to_num(arr))


# ---------------------------------------------------------------- 结构探测

def inspect(path, max_rows=5):
    """打印表格结构。列名未知时先跑这个。"""
    print("=" * 78)
    print(path)
    sheets = read_sheets(path)
    for name, df in sheets.items():
        print("\n-- sheet: %s   shape=%s" % (name, df.shape))
        cols = [str(c) for c in df.columns]
        print("   列（前 18 个）: %s" % ", ".join(cols[:18]))
        if len(cols) > 18:
            print("   ... 共 %d 列" % len(cols))
        layout, mapping = detect_layout(df)
        print("   布局判定: %s" % (layout or "认不出来"))
        if layout == "wide":
            idx = sorted(mapping)
            print("   识别到 %d 个点，序号范围 %d-%d" % (len(idx), idx[0], idx[-1]))
        elif layout == "long":
            ids = np.unique(df[mapping["id"]].to_numpy())
            print("   点序号取值 %d 个：%s" % (len(ids), ids[:8]))
        num = _numeric_columns(df)
        if num:
            stats = df[num].agg(["min", "max"]).T
            print("   数值范围（前 6 列）:")
            for c in num[:6]:
                print("      %-24s min=%-12.4f max=%-12.4f" % (c, stats.loc[c, "min"], stats.loc[c, "max"]))
        print("   前 %d 行:" % max_rows)
        with_pd_opt = df.head(max_rows).to_string(max_cols=12)
        for line in with_pd_opt.splitlines():
            print("      " + line)


# ---------------------------------------------------------------- 转成样本

def sequence_from_track(path, fps=30.0, width=None, height=None, sheet=None):
    """把一个 step1_track.xlsx 转成 features 能吃的序列列表（每个 sheet 一段）。"""
    from .external import sequence_from_landmarks

    out = []
    for name, df in read_sheets(path).items():
        if sheet and name != sheet:
            continue
        layout, mapping = detect_layout(df)
        if layout is None:
            raise ValueError("%s / %s 认不出列结构，先跑 --inspect" % (os.path.basename(path), name))
        frames = layout_to_frames(df, layout, mapping, width, height)
        if frames.shape[0] < 10:
            continue
        seq = sequence_from_landmarks(frames, None, fps, width or 1920, height or 1080)
        seq["source"] = os.path.basename(path)
        seq["sheet"] = name
        out.append(seq)
    return out


def build(root, action, fps=None, width=None, height=None, save=True, dry_run=False):
    """遍历目录下所有 step1_track.xlsx，逐板取样本，拟合成标准。"""
    from . import calibrate, features

    files = sorted(glob.glob(os.path.join(root, "**", TRACK_FILE), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(root, "**", "*.xlsx"), recursive=True))
        files = [f for f in files if "track" in os.path.basename(f).lower()]
    if not files:
        print("在 %s 下没找到 %s" % (root, TRACK_FILE))
        return None

    print("找到 %d 个轨迹文件，动作标签 = %s" % (len(files), action))
    if fps is None:
        print("未指定 --fps：peak_wrist_speed / swing_time / tempo_ratio 将跳过，沿用人工区间")

    samples, clips, failed = [], 0, 0
    for i, path in enumerate(files, 1):
        try:
            seqs = sequence_from_track(path, fps or 30.0, width, height)
        except Exception as exc:
            failed += 1
            print("  [%d/%d] %-42s 跳过: %s" % (i, len(files), os.path.basename(os.path.dirname(path)), exc))
            continue
        got = 0
        for seq in seqs:
            try:
                one, det = features.extract_samples(seq)
            except Exception as exc:
                print("  [%d/%d] %s / %s 取样本失败: %s" % (i, len(files), seq["source"], seq.get("sheet"), exc))
                continue
            for s in one:
                s["clip"] = "%s#%s" % (seq["source"], seq.get("sheet", ""))
            samples.extend(one)
            got += len(one)
        if got:
            clips += 1
        print("  [%d/%d] %-42s %d 板" % (i, len(files), os.path.basename(os.path.dirname(path)) or path, got))

    print("\n合计 %d 板，来自 %d 个文件（%d 个失败）" % (len(samples), clips, failed))
    if not samples:
        return None

    skip = () if fps else TIME_KEYS
    payload = calibrate.fit_action(action, samples, clips, skip_keys=skip)
    print("拟合%s：%d 项入表，跳过 %d 项%s"
          % ("成功" if payload["applied"] else "未生效", len(payload["ranges"]),
             len(payload["skipped"]),
             ("（" + "、".join(payload["skipped"]) + "）") if payload["skipped"] else ""))
    if payload["suspect"]:
        print("疑似异常、保留人工值：%s" % "、".join(payload["suspect"]))
    if payload["note"]:
        print("说明：%s" % payload["note"])

    if dry_run:
        print("\n[dry-run] 不写盘。区间预览：")
        for k, v in sorted(payload["ranges"].items()):
            print("  %-26s %.4f ~ %.4f" % (k, v[0], v[1]))
        return payload

    profile = calibrate.load_profile()
    profile.setdefault("actions", {})[action] = dict(
        payload, generated_at=calibrate._now(),
        clips=sorted({s.get("clip", "") for s in samples})[:200],
        source="figshare 28881086（34 名省级运动员，MediaPipe 33 点）",
    )
    profile["version"] = 1
    if save:
        calibrate.save_profile(profile)
        from . import reference
        reference.apply_profile(strict=False)
        print("已写入 %s 并应用到内存" % calibrate.PROFILE_PATH)
    return payload


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="figshare", description="figshare 参考数据集接入")
    parser.add_argument("--inspect", metavar="FILE", help="打印表格结构（先跑这个）")
    parser.add_argument("--build", metavar="DIR", help="目录下所有 step1_track.xlsx 转成标准")
    parser.add_argument("--action", default="正手攻球", help="这些数据对应的动作名，默认正手攻球")
    parser.add_argument("--fps", type=float, default=None, help="采集帧率；不给则跳过时间类指标")
    parser.add_argument("--size", default=None, help="原始画面尺寸，如 1920x1080；坐标是像素值时必填")
    parser.add_argument("--dry-run", action="store_true", help="只算不写")
    args = parser.parse_args(argv)

    width = height = None
    if args.size:
        try:
            w, h = args.size.lower().split("x")
            width, height = int(w), int(h)
        except Exception:
            parser.error("--size 要写成 1920x1080")

    if args.inspect:
        inspect(args.inspect)
        return 0
    if args.build:
        payload = build(args.build, args.action, fps=args.fps,
                        width=width, height=height, dry_run=args.dry_run)
        return 0 if payload else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
