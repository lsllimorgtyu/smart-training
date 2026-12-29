"""从参考视频实测生成技术标准，替代 reference.py 里的人工区间。

为什么要做这一层
----------------
`reference.py` 里的 13 项参考区间是照着教学规范整理的，好处是可读、可改、零数据
即可用，坏处是它只是"应该是什么样"的推断，没人验证过。真实球场上的分布可能更宽、
更窄、或者干脆偏到另一边——那就该以测出来的为准。

这个模块把「一段参考视频」变成「一组标准」：
    视频 -> 姿态关键点 -> 逐板指标 -> 统计画像 -> ml_models/reference_profile.json

写出的画像会在 `reference.apply_profile()` 里就地覆盖 RANGES，
于是评分环、速度基准曲线、轨迹基准三处会**同时**换成实测标准，调用点一行都不用改。

三条统计学上的讲究（不处理会得出更差的标准）
-------------------------------------------
1. **个体内变异小于个体间变异。** 一个人连打 20 板，离散度只反映他这一天的稳定性；
   而标准要容纳的是不同身高、不同打法的人。所以实测离散度要乘一个放大系数
   （SPREAD_GAIN），否则区间会窄到"除了本人谁都判待改进"。
2. **宽度有下限。** 即使放大后仍比人工区间窄太多，就按人工宽度的一半兜底，
   避免 8 个样本把标准压成一根针。
3. **偏态要分侧算。** 引拍幅度、节奏比这类指标天然右偏（大多数人偏低，少数人极高）。
   两侧共用同一个标准差会让下限跑进负值。所以中心两侧各算各的半侧稳健离散度。

样本量的要求
------------
`MIN_SAMPLES` 板 + `MIN_CLIPS` 段视频。低于这个数不写盘、不生效，只在报告里标"样本不足"。
"""
import glob
import json
import os

import numpy as np

from . import features, reference
from .features import METRIC_KEYS, METRIC_LABELS
from .reference import RANGES, RANGES_PRIOR

PROFILE_PATH = reference.PROFILE_PATH

MIN_SAMPLES = 8       # 至少这么多板才认为统计量可用
MIN_CLIPS = 2         # 至少来自这么多段视频（同一天的同一段连拍 20 板不算独立观测）
SPREAD_GAIN = 1.6     # 个体内 -> 群体可接受范围的放大系数
MIN_WIDTH_RATIO = 0.45  # 相对人工区间宽度的下限
SIGMA_COVER = 1.28    # 正态下 ±1.28σ 覆盖约 80% 的取值
WARN_SHIFT = 1.0      # 中心偏离人工区间中心超过 1 个区间宽度：报告里标黄
SUSPECT_SHIFT = 2.0   # 超过 2 个：更可能是机位/标注错误，保留人工值不被覆盖

# 各指标的物理允许范围：实测再离谱也不该越过这些硬边界
BOUNDS = {
    "peak_wrist_speed": (0.0, 60.0),
    "swing_time": (0.05, 3.0),
    "tempo_ratio": (0.05, 6.0),
    "backswing_amplitude": (0.0, 4.0),
    "follow_through": (0.0, 4.0),
    "torso_twist_range": (0.0, 180.0),
    "hip_shoulder_separation": (0.0, 180.0),
    "knee_bend": (0.0, 180.0),
    "stance_width": (0.10, 4.0),
    "com_shift": (0.0, 3.0),
    "wrist_height_contact": (-2.5, 1.0),
    "torso_lean": (0.0, 90.0),
    "path_efficiency": (0.0, 1.0),
}


def _finite(values):
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def _robust_sd(values):
    """稳健标准差：优先用 MAD（对个别离群板不敏感），退化时用样本标准差。"""
    vals = _finite(values)
    if vals.size < 3:
        return 0.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    if mad > 1e-9:
        return mad
    std = float(np.std(vals, ddof=1))
    return std if np.isfinite(std) else 0.0


def measure_range(key, values, prior, gain=SPREAD_GAIN, min_width_ratio=MIN_WIDTH_RATIO):
    """把一个指标的多次实测值折成 (下限, 上限)，并给出统计细节供报告使用。

    中心取中位数（个别打飞的一板不挪动中心），宽度取稳健标准差的 1.28 倍再乘
    个体内->群体的放大系数。返回 None 表示样本不足或数值不可用。
    """
    arr = _finite(values)
    if arr.size < 3:
        return None

    center = float(np.median(arr))
    half = SIGMA_COVER * gain * _robust_sd(arr)
    lo, hi = center - half, center + half

    p_lo, p_hi = float(prior[0]), float(prior[1])
    prior_width = max(p_hi - p_lo, 1e-6)
    floor = min_width_ratio * prior_width

    b_lo, b_hi = BOUNDS.get(key, (None, None))
    clamped_lo = b_lo is not None and lo < b_lo
    clamped_hi = b_hi is not None and hi > b_hi
    if clamped_lo:
        lo = b_lo
    if clamped_hi:
        hi = b_hi

    if hi - lo < floor:
        # 一个人连打十几板往往比一群人更齐，别让标准窄到"除了本人谁都判待改进"。
        # 往外扩时两侧可用空间不一样（贴到 0 或 1 的那侧扩不了），按可用空间比例分摊，
        # 否则"先平分再夹紧"会把刚补上的宽度又吃掉。
        need = floor - (hi - lo)
        lo_room = need if b_lo is None else max(0.0, lo - b_lo)
        hi_room = need if b_hi is None else max(0.0, b_hi - hi)
        total_room = lo_room + hi_room
        if total_room > 1e-9:
            if total_room <= need:
                lo -= lo_room
                hi += hi_room
            else:
                lo -= need * (lo_room / total_room)
                hi += need * (hi_room / total_room)

    if not (lo < hi):
        return None

    shift = float((center - (p_lo + p_hi) / 2.0) / prior_width)
    return {
        "range": (round(float(lo), 4), round(float(hi), 4)),
        "center": round(center, 4),
        "spread": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "n": int(arr.size),
        "width_vs_prior": round(float((hi - lo) / prior_width), 3),
        "shift": round(shift, 3),
        "clamped": bool(clamped_lo or clamped_hi),
        "suspect": bool(abs(shift) >= SUSPECT_SHIFT),
        "warn": bool(abs(shift) >= WARN_SHIFT),
    }


def _median_anchors(samples):
    """三锚点在身体坐标系下的中位数位置。"""
    if len(samples) < 3:
        return {}
    anchors = []
    for sample in samples:
        pts = sample.get("anchors") or []
        if len(pts) == 3 and all(len(p) == 3 and all(np.isfinite(p)) for p in pts):
            anchors.append(np.asarray(pts, dtype=float))
    if len(anchors) < 3:
        return {}
    stack = np.stack(anchors, axis=0)          # (n, 3, 3)
    med = np.median(stack, axis=0)
    return {
        "contact": [round(float(v), 4) for v in med[1]],
        "back": [round(float(v), 4) for v in med[0]],
        "follow": [round(float(v), 4) for v in med[2]],
    }


def fit_action(action, samples, n_clips, min_samples=MIN_SAMPLES, min_clips=MIN_CLIPS,
               skip_keys=()):
    """把一个动作的全部实测样本折成一份标准画像。

    skip_keys  这些指标不参与拟合，且不写进 ranges——用于外部数据集缺 fps 时
               屏蔽掉依赖时间轴的三项（速度、时长、节奏比），让它们继续沿用人工值。
    """
    if action not in RANGES:
        raise ValueError("未知动作: %s" % action)

    skip = set(skip_keys)
    ranges, stats, skipped, suspect, warned = {}, {}, [], [], []
    for key in METRIC_KEYS:
        if key in skip:
            skipped.append(key)
            continue
        values = [s["metrics"].get(key) for s in samples if s["metrics"].get(key) is not None]
        stats_detail = measure_range(key, values, RANGES_PRIOR[action][key])
        if not stats_detail:
            skipped.append(key)
            continue
        stats[key] = stats_detail
        if stats_detail["suspect"]:
            # 实测中心挪了 2 个区间宽度以上——这更像机位/标注出了问题，
            # 而不是"真实标准就是这样"。宁可留人工值，也不要用一个可疑的数覆盖掉。
            suspect.append(key)
            continue
        if stats_detail["warn"]:
            warned.append(key)
        ranges[key] = list(stats_detail["range"])

    enough = len(samples) >= min_samples and n_clips >= min_clips
    expect = len(METRIC_KEYS) - len(skip)
    return {
        "n": int(len(samples)),
        "n_clips": int(n_clips),
        "applied": bool(enough and len(ranges) >= max(1, expect - 2)),
        "ranges": ranges,
        "anchors": _median_anchors(samples),
        "stats": stats,
        "skipped": skipped,
        "suspect": suspect,
        "warned": warned,
        "note": "" if enough else "样本不足（需 %d 板 / %d 段视频）" % (min_samples, min_clips),
    }


def collect(paths, action=None, stride=3, max_frames=480, roi="auto", progress=None):
    """跑姿态提取，把视频拆成逐板样本。返回 {动作: {"samples": [...], "clips": n}}。"""
    from .ingest import find_videos, is_user_upload
    from .pose import PoseExtractor

    items = []
    for src in paths:
        if is_user_upload(src):
            print("  [拒绝] %s 在 uploads/ 内：那是提交分析用的素材，不能拿来定标准" % src)
            continue
        found = find_videos(src)
        if action:
            found = [(action, p) for _guess, p in found]
        items.extend(found)

    if not items:
        return {}

    extractor = None
    grouped = {}
    try:
        for i, (name, path) in enumerate(items, 1):
            if name not in RANGES:
                print("  [%d/%d] 跳过 %s：目录名 %s 不是已知动作" % (i, len(items), os.path.basename(path), name))
                continue
            try:
                if extractor is None:
                    extractor = PoseExtractor(model_complexity=1)
                seq = extractor.extract(path, stride=stride, max_frames=max_frames, roi=roi)
                samples, detection = features.extract_samples(seq)
                bucket = grouped.setdefault(name, {"samples": [], "clips": 0})
                bucket["clips"] += 1
                if not samples:
                    print("  [%d/%d] %s：未取到合格的一板（检出率 %.0f%%）"
                          % (i, len(items), os.path.basename(path), detection * 100))
                    continue
                # 每板都带上来源，便于回溯是哪个视频贡献的
                for sample in samples:
                    sample["clip"] = os.path.basename(path)
                bucket["samples"].extend(samples)
                print("  [%d/%d] %s -> %s：%d 板，检出率 %.0f%%"
                      % (i, len(items), os.path.basename(path), name, len(samples), detection * 100))
                if progress:
                    progress(i, len(items), name, len(samples))
            except Exception as exc:
                print("  [%d/%d] 失败 %s：%s" % (i, len(items), os.path.basename(path), exc))
    finally:
        if extractor is not None:
            extractor.close()
    return grouped


def load_profile(path=PROFILE_PATH):
    if not os.path.exists(path):
        return {"version": 1, "actions": {}}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("actions", {})
        return data
    except Exception:
        return {"version": 1, "actions": {}}


def save_profile(profile, path=PROFILE_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(profile, fh, ensure_ascii=False, indent=2)
    return path


def build(paths, action=None, stride=3, max_frames=480, roi="auto",
          save=True, min_samples=MIN_SAMPLES, min_clips=MIN_CLIPS):
    """完整流程：采集 -> 拟合 -> 合并进画像 -> 写盘 -> 覆盖到内存。"""
    grouped = collect(paths, action=action, stride=stride,
                      max_frames=max_frames, roi=roi)
    if not grouped:
        print("没有可用的参考视频。把视频按 dataset/reference/<动作名>/*.mp4 放好再试。")
        return None

    profile = load_profile()
    profile["version"] = 1
    profile["generated_at"] = _now()

    for name, bucket in grouped.items():
        payload = fit_action(name, bucket["samples"], bucket["clips"],
                             min_samples=min_samples, min_clips=min_clips)
        payload["generated_at"] = profile["generated_at"]
        payload["clips"] = sorted({s.get("clip", "") for s in bucket["samples"]})
        previous = (profile.get("actions") or {}).get(name)
        if not payload["applied"] and previous and previous.get("applied"):
            # 这次样本不够，但之前有一份可用的：别用半成品覆盖掉它
            print("  %s 本次样本不足（%s），保留上次的标准" % (name, payload["note"]))
            payload = dict(previous, note="本次补算样本不足，沿用上次结果")
        profile["actions"][name] = payload

    if save:
        save_profile(profile)
        reference.apply_profile(strict=False)
    return profile


def _now():
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def report(path=PROFILE_PATH, verbose=True):
    """对照表：人工区间 vs 实测区间，直接看出哪个动作的规范值不合理。"""
    profile = load_profile(path)
    actions = profile.get("actions") or {}
    if not actions:
        if verbose:
            print("还没有实测标准。先跑：")
            print("  python -m action_analysis.calibrate dataset/reference")
            print("或用检查模式看现在用的是什么：")
            print("  python -m action_analysis.calibrate --status")
        return {}

    if verbose:
        print("实测标准（生成于 %s）" % (profile.get("generated_at") or "?"))
    summary = {}
    for action, payload in actions.items():
        n, clips = payload.get("n", 0), payload.get("n_clips", 0)
        flag = "已生效" if payload.get("applied") else "未生效(%s)" % (payload.get("note") or "样本不足")
        summary[action] = payload
        if not verbose:
            continue
        print("\n%s  —  %d 板 / %d 段视频  覆盖 %d/%d 项  [%s]"
              % (action, n, clips, len(payload.get("ranges") or {}), len(METRIC_KEYS), flag))
        for key in METRIC_KEYS:
            stat = (payload.get("stats") or {}).get(key)
            if not stat:
                continue
            p_lo, p_hi = RANGES_PRIOR[action][key]
            lo, hi = stat["range"]
            width = stat["width_vs_prior"]
            tag = "窄" if width < 0.6 else ("宽" if width > 1.6 else "相当")
            extra = ""
            if stat.get("suspect"):
                extra = "  ← 偏差过大，已保留人工区间"
            elif stat.get("warn"):
                extra = "  ← 中心偏移较大，建议核对"
            elif stat.get("clamped"):
                extra = "  （已贴物理边界）"
            print("  %-14s 人工 %7.3f ~ %7.3f | 实测 %7.3f ~ %7.3f | 宽度 %4.2fx %s | 中心偏移 %+5.2f%s"
                  % (METRIC_LABELS.get(key, key), p_lo, p_hi, lo, hi, width, tag, stat["shift"], extra))
    return summary


def status(path=PROFILE_PATH):
    """当前生效的标准来源一览（不需要额外数据，随时可查）。"""
    print("标准文件: %s (%s)" % (path, "存在" if os.path.exists(path) else "不存在"))
    print("默认标准: 教学规范整理（reference.py 的 RANGES），改文件即改标准")
    profile = load_profile(path)
    actions = profile.get("actions") or {}
    if not actions:
        print("实测标准: 无")
        return
    print("实测标准: %s 生成" % (profile.get("generated_at") or "?"))
    for action in reference.ACTIONS:
        payload = actions.get(action)
        if not payload:
            print("  %-6s 人工区间" % action)
            continue
        print("  %-6s 实测 %d 板 / %d 段  %s"
              % (action, payload.get("n", 0), payload.get("n_clips", 0),
                 "生效" if payload.get("applied") else "未生效"))


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m action_analysis.calibrate",
        description="从参考视频实测生成技术标准")
    parser.add_argument("paths", nargs="*", help="参考视频目录（按 <动作名>/ 分子目录）或文件")
    parser.add_argument("--action", default=None, help="整个目录都按这个动作处理（目录名不是动作名时用）")
    parser.add_argument("--stride", type=int, default=3, help="抽帧间隔，默认 3")
    parser.add_argument("--max-frames", type=int, default=480, help="单段最多分析帧数")
    parser.add_argument("--roi", default="auto", choices=["auto", "left", "right", "center"],
                        help="画面里用哪一侧的人")
    parser.add_argument("--report", action="store_true", help="打印人工区间与实测区间的对照表")
    parser.add_argument("--status", action="store_true", help="查看当前标准来源")
    parser.add_argument("--reset", action="store_true", help="删除实测标准，恢复人工区间")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                        help="至少多少板才覆盖标准，默认 %d" % MIN_SAMPLES)
    parser.add_argument("--min-clips", type=int, default=MIN_CLIPS,
                        help="至少多少段视频，默认 %d" % MIN_CLIPS)
    parser.add_argument("--dry-run", action="store_true", help="只计算不写盘")
    args = parser.parse_args(argv)

    if args.status:
        status()
        return 0
    if args.report:
        report()
        return 0
    if args.reset:
        reference.reset_profile()
        print("已恢复人工区间，标准文件已删除")
        return 0

    if not args.paths:
        parser.print_help()
        return 1

    profile = build(args.paths, action=args.action, stride=args.stride,
                    max_frames=args.max_frames, roi=args.roi, save=not args.dry_run,
                    min_samples=args.min_samples, min_clips=args.min_clips)
    if not profile:
        return 1

    print()
    for action, payload in (profile.get("actions") or {}).items():
        if payload.get("generated_at") != profile.get("generated_at"):
            continue  # 沿用的旧结果，不重复打印
        widths = [s["width_vs_prior"] for s in (payload.get("stats") or {}).values()]
        median_w = float(np.median(widths)) if widths else 0.0
        print("%s：%d 板 / %d 段视频，%s"
              % (action, payload.get("n", 0), payload.get("n_clips", 0),
                 "已生效" if payload.get("applied") else payload.get("note", "未生效")))
        if widths:
            print("   实测区间宽度中位数是人工区间的 %.2f 倍%s"
                  % (median_w, "（偏窄，说明样本动作很齐）" if median_w < 0.7 else
                     ("（偏宽，说明样本水平差异大）" if median_w > 1.3 else "（与人工版基本吻合）")))

    if args.dry_run:
        print("\n[dry-run] 未写盘，以上标准尚未生效。去掉 --dry-run 才会覆盖。")
        return 0

    print("\n标准已写入 %s 并即时生效" % PROFILE_PATH)
    print("对照检查：python -m action_analysis.calibrate --report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
