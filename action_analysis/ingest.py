"""磁盘友好的数据集导入器。

设计前提：本系统训练用的是「13 维运动学特征」，不是视频像素。
因此一段 8 秒 720p 视频（约 5 MB）提完特征后只剩 ~200 字节的一行数字。
原视频用完即可删除，特征缓存可以无限累积而几乎不占空间。

典型用法（在项目根目录执行）::

    # 1) 把一个文件夹的视频当作「正手弧圈」导入，提完特征立刻删原片
    python -m action_analysis.ingest dataset/待导入/正手 --action 正手弧圈 --purge

    # 2) 按子文件夹名当动作名批量导入整个目录，并瘦身（转 640px/20fps 再提特征）
    python -m action_analysis.ingest dataset/下载 --shrink --purge

    # 3) 看看现在攒了多少样本、占多少空间
    python -m action_analysis.ingest --report

    # 4) 用已攒的真实样本检验当前模型的真实水平（合成训练集自评没有意义）
    python -m action_analysis.ingest --evaluate
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np

CACHE_DEFAULT = os.path.join("dataset", "features.csv")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".flv", ".webm")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: 用户上传用于「分析」的视频目录。这些属于业务数据，严禁进入训练集。
UPLOAD_ROOT = os.path.join(PROJECT_ROOT, "uploads")


def is_user_upload(path):
    """判断路径是否落在 uploads/ 内。

    uploads/ 里是用户提交分析用的素材，只能被分析流程读取，
    不允许作为训练数据。所有训练入口都调用本函数做硬性拦截。
    """
    if not path:
        return False
    try:
        target = os.path.normcase(os.path.abspath(path))
        root = os.path.normcase(UPLOAD_ROOT)
    except (OSError, ValueError):
        return False
    return target == root or target.startswith(root + os.sep)


def _reject_user_uploads(paths):
    """从候选路径里剔除 uploads/ 下的内容，并打印拒绝原因。"""
    safe, blocked = [], []
    for path in paths:
        if is_user_upload(path):
            blocked.append(path)
        else:
            safe.append(path)
    if blocked:
        print("  [拒绝] %d 个来源位于 uploads/ —— 那是你提交分析用的视频，不参与训练：" % len(blocked))
        for path in blocked[:5]:
            print("         %s" % path)
        if len(blocked) > 5:
            print("         ...（其余 %d 个同类忽略）" % (len(blocked) - 5))
    return safe, blocked


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.1f %s" % (n, unit)
        n /= 1024.0
    return "%.1f GB" % n


def load_cache(path=CACHE_DEFAULT):
    """读特征缓存；文件不存在时返回空列表。"""
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_cache(rows, path=CACHE_DEFAULT):
    if not rows:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def merge_rows(old, new):
    """按 md5 去重合并，新样本覆盖旧样本（便于修正标签后重跑）。"""
    by_md5 = {}
    for row in old:
        key = row.get("md5") or row.get("file")
        if key:
            by_md5[key] = row
    added = 0
    for row in new:
        key = row.get("md5") or row.get("file")
        if not key:
            continue
        if key not in by_md5:
            added += 1
        by_md5[key] = row
    return list(by_md5.values()), added


def find_videos(root):
    """递归找出目录下所有视频，返回 [(动作名, 绝对路径)]。

    动作名取文件所在目录名；若目录名是 待导入/downloads/videos 之类的容器名，
    调用方应改用 --action 显式指定。
    """
    items = []
    if os.path.isfile(root):
        if root.lower().endswith(VIDEO_EXT):
            items.append((os.path.basename(os.path.dirname(os.path.abspath(root))), root))
        return items
    for dirpath, _dirnames, filenames in os.walk(root):
        action = os.path.basename(dirpath)
        for name in sorted(filenames):
            if name.lower().endswith(VIDEO_EXT):
                items.append((action, os.path.join(dirpath, name)))
    return items


def shrink_video(src, dst, max_width=640, fps=20):
    """把视频转成低分辨率/低帧率副本，体积通常降到原来的 1/8 ~ 1/15。

    姿态关键点在 640px 宽下已经完全够用，更高的分辨率只是浪费磁盘和算力。
    """
    import cv2

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError("无法打开视频: %s" % src)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if width <= 0 or height <= 0:
        cap.release()
        raise IOError("视频尺寸异常: %s" % src)

    scale = min(1.0, float(max_width) / width)
    out_w, out_h = int(width * scale), int(height * scale)
    step = max(1, int(round(src_fps / float(fps))))
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), src_fps / step, (out_w, out_h))
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                writer.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
            idx += 1
    finally:
        cap.release()
        writer.release()
    return dst


def ingest(sources, action=None, stride=4, max_frames=420, cache=CACHE_DEFAULT,
           purge=False, shrink=False, quiet=False):
    """从若干目录/文件导入视频，抽特征写入缓存。

    返回 (新增行, 跳过列表, 失败列表)。
    """
    from . import features
    from .pose import PoseExtractor

    sources, _blocked_sources = _reject_user_uploads(sources)
    if not sources:
        print("没有可用的训练来源（uploads/ 下的分析视频一律不参与训练）")
        return [], [], []

    items = []
    for src in sources:
        if not os.path.exists(src):
            print("  [忽略] 路径不存在: %s" % src)
            continue
        found = find_videos(src)
        if action:
            found = [(action, path) for _guess, path in found]
        items.extend(found)

    # 逐文件再过一遍，防止 sources 是上级目录、视频本身仍在 uploads/ 内
    items = [(label, path) for label, path in items if not is_user_upload(path)]

    if not items:
        print("没有找到任何视频文件（支持 %s）" % ", ".join(VIDEO_EXT))
        return [], [], []

    known = {row.get("md5") for row in load_cache(cache) if row.get("md5")}
    seen = set()
    todo, skipped = [], []
    for label, path in items:
        try:
            digest = _md5(path)
        except OSError as exc:
            print("  [跳过] 无法读取 %s：%s" % (path, exc))
            continue
        if digest in known or digest in seen:
            skipped.append((path, "已存在（md5 相同）"))
            continue
        seen.add(digest)
        todo.append((label, path, digest))

    print("发现 %d 个视频：%d 个待处理，%d 个已存在跳过" % (len(items), len(todo), len(skipped)))
    if not todo:
        return [], skipped, []

    extractor = PoseExtractor(model_complexity=1)
    only_stage = len(todo) == 1
    new_rows, failed = [], []
    tmp_dir = os.path.join("dataset", "_shrink_tmp")
    try:
        for i, (label, path, digest) in enumerate(todo, 1):
            work = path
            shrunk = None
            try:
                if shrink:
                    os.makedirs(tmp_dir, exist_ok=True)
                    shrunk = os.path.join(tmp_dir, "s_%s.mp4" % digest[:12])
                    try:
                        work = shrink_video(path, shrunk)
                    except Exception as exc:
                        if not quiet:
                            print("  [瘦身失败，改用原片] %s：%s" % (os.path.basename(path), exc))
                        work = path
                seq = extractor.extract(work, stride=stride, max_frames=max_frames, roi="center" if only_stage else "auto")
                feat = features.extract(seq)
                if not feat.get("ok"):
                    failed.append((path, feat.get("reason")))
                    if not quiet:
                        print("  [%d/%d] 跳过 %s：%s" % (i, len(todo), os.path.basename(path), feat.get("reason")))
                    continue
                row = {k: round(float(v), 6) for k, v in feat["metrics"].items()}
                row.update({"label": label, "file": path, "md5": digest,
                            "frames": seq.get("n_frames", ""), "quality": round(
                                float(feat.get("quality", {}).get("valid_ratio", 1.0)), 4)})
                new_rows.append(row)
                if not quiet:
                    print("  [%d/%d] %s -> %s" % (i, len(todo), os.path.basename(path), label))
            except Exception as exc:
                failed.append((path, str(exc)))
                if not quiet:
                    print("  [%d/%d] 失败 %s：%s" % (i, len(todo), os.path.basename(path), exc))
            finally:
                if shrunk and os.path.exists(shrunk):
                    os.remove(shrunk)
                if purge and path not in [p for p, _ in failed]:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
    finally:
        extractor.close()
        if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    merged, added = merge_rows(load_cache(cache), new_rows)
    save_cache(merged, cache)
    print("本次新增 %d 条，缓存总计 %d 条 -> %s" % (added, len(merged), cache))
    if purge and new_rows:
        print("原视频已按要求删除（只保留特征，不受影响）")
    return new_rows, skipped, failed


def report(cache=CACHE_DEFAULT, data_roots=None):
    rows = load_cache(cache)
    if not rows:
        print("特征缓存为空：%s" % cache)
        print("可先运行: python -m action_analysis.ingest --help")
        return

    counts, quality = {}, {}
    for row in rows:
        label = row.get("label", "?")
        counts[label] = counts.get(label, 0) + 1
        try:
            quality.setdefault(label, []).append(float(row.get("quality") or 1.0))
        except (TypeError, ValueError):
            pass

    print("特征缓存: %s" % cache)
    print("样本总数: %d   类别数: %d" % (len(rows), len(counts)))
    print("-" * 46)
    print("%-14s %6s %10s %s" % ("动作", "样本", "平均有效率", "评估"))
    for label in sorted(counts, key=lambda k: -counts[k]):
        q = quality.get(label) or [1.0]
        avg = sum(q) / len(q)
        flag = "够用" if counts[label] >= 15 else ("偏少" if counts[label] >= 8 else "严重不足")
        print("%-14s %6d %10.0f%% %s" % (label, counts[label], avg * 100, flag))

    size = os.path.getsize(cache) if os.path.exists(cache) else 0
    print("-" * 46)
    print("缓存文件大小: %s（每个样本约 %d 字节）" % (_human(size), size // max(1, len(rows))))
    if data_roots:
        total = 0
        for root in data_roots:
            for _label, path in find_videos(root):
                try:
                    total += os.path.getsize(path)
                except OSError:
                    pass
        print("原始视频合计: %s" % _human(total))


def evaluate(cache=CACHE_DEFAULT, model_dir="ml_models"):
    """用已缓存真实样本检验当前模型的真实准确率（这才是可信的指标）。"""
    from .features import METRIC_KEYS
    from .model import load_bundle

    rows = load_cache(cache)
    if len(rows) < 10:
        print("样本太少（%d 条），先攒到至少每类 5 条再看评估" % len(rows))
        return

    bundle = load_bundle(model_dir)
    if not bundle:
        print("未找到模型，先运行: python -m action_analysis --bootstrap")
        return

    clf, scaler = bundle["model"], bundle["scaler"]
    classes = list(clf.classes_)
    X = np.array([[float(r[k]) for k in METRIC_KEYS] for r in rows], dtype=float)
    y = [r["label"] for r in rows]
    pred = clf.predict(scaler.transform(X))

    per_class = {}
    for truth, guess in zip(y, pred):
        item = per_class.setdefault(truth, {"n": 0, "hit": 0, "wrong": {}})
        item["n"] += 1
        if guess == truth:
            item["hit"] += 1
        else:
            item["wrong"][guess] = item["wrong"].get(guess, 0) + 1

    hit = sum(v["hit"] for v in per_class.values())
    total = sum(v["n"] for v in per_class.values())
    meta = bundle.get("metadata", {})
    print("当前模型来源: %s（训练时自评 %.1f%%）" % (
        meta.get("source", "-"), (meta.get("cv_mean") or 0) * 100))
    print("-" * 52)
    print("真实样本上：%d/%d = %.1f%%" % (hit, total, hit * 100.0 / max(1, total)))
    print("-" * 52)
    for label in sorted(per_class, key=lambda k: -per_class[k]["n"]):
        v = per_class[label]
        print("%-14s %3d 条  命中 %2d  (%.0f%%)" % (label, v["n"], v["hit"], v["hit"] * 100.0 / v["n"]))
        if v["wrong"]:
            detail = "、".join("%s×%d" % (k, c) for k, c in sorted(v["wrong"].items(), key=lambda x: -x[1]))
            print("               误判为: %s" % detail)
    unseen = [c for c in classes if c not in per_class]
    if unseen:
        print("提示: 模型认识但样本里没有的类别 -> %s" % "、".join(unseen))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="磁盘友好的训练数据导入器（提特征后可选删除原视频）")
    parser.add_argument("sources", nargs="*", help="视频文件或文件夹（可多个）")
    parser.add_argument("--action", help="把来源里所有视频统一标记为该动作名")
    parser.add_argument("--stride", type=int, default=4, help="抽帧间隔，默认 4")
    parser.add_argument("--max-frames", type=int, default=420, help="每段最多处理帧数")
    parser.add_argument("--cache", default=CACHE_DEFAULT, help="特征缓存 csv 路径")
    parser.add_argument("--purge", action="store_true", help="提完特征后删除原视频")
    parser.add_argument("--shrink", action="store_true", help="先转 640px/20fps 再提特征，省磁盘和算力")
    parser.add_argument("--report", action="store_true", help="查看缓存统计")
    parser.add_argument("--evaluate", action="store_true", help="用真实样本检验当前模型")
    parser.add_argument("--model-dir", default="ml_models")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.report:
        report(args.cache, args.sources or None)
        return 0
    if args.evaluate:
        evaluate(args.cache, args.model_dir)
        return 0
    if not args.sources:
        parser.print_help()
        return 1

    ingest(args.sources, action=args.action, stride=args.stride,
           max_frames=args.max_frames, cache=args.cache,
           purge=args.purge, shrink=args.shrink, quiet=args.quiet)
    print()
    report(args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
