"""动作分类模型训练 CLI。

用法（在项目根目录执行）:

    # 1) 生成/刷新基线模型（用专业参考模板合成训练集，开箱即用）
    python -m action_analysis --bootstrap

    # 2) 用真实标注视频训练（推荐）
    #    目录结构: dataset/正手弧圈/*.mp4  dataset/反手推挡/*.mp4 ...
    python -m action_analysis --dataset dataset

    # 3) 用数据库里已有标注的视频快速建集（自动去重）
    #    注意：这会读取 uploads/，默认被阻止，通常不要用。
    python -m action_analysis --from-db            # 会被拒绝
    python -m action_analysis --from-db --allow-user-videos   # 明确知情后才放行

    # 4) 查看当前模型状态
    python -m action_analysis --status

    # 5) 用缓存里的真实样本检验模型真实准确率（合成训练集的自评不可信）
    python -m action_analysis --evaluate

磁盘有限时，先用 action_analysis.ingest 把视频批量提成特征再删原片，
再用本命令训练，速度更快也不会重复解析视频。

注意：本模块训练的是**分类器**（判断"这是哪种球"），不是技术标准。
技术标准（13 项参考区间）由 calibrate 模块从参考视频实测生成：
    python -m action_analysis.calibrate dataset/reference
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np


def _md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def extract_dataset(root, stride=4, max_frames=420, cache="dataset/features.csv"):
    """扫描 dataset/<动作名>/*.mp4，抽取指标特征。

    已存在于缓存中的视频（按 md5 判断）会被跳过，所以可以随时往目录里补新视频、
    反复运行本命令，只处理增量部分。
    """
    from . import features
    from .ingest import is_user_upload, load_cache, merge_rows, save_cache
    from .pose import PoseExtractor

    if is_user_upload(root):
        raise SystemExit(
            "拒绝训练：%s 位于 uploads/ 下。\n"
            "uploads/ 里的视频是你提交分析用的素材，不能作为训练数据。\n"
            "请把训练视频放到 dataset/<动作名>/ 目录，或用 action_analysis.ingest 导入。" % root)

    if not os.path.isdir(root):
        raise SystemExit("数据集目录不存在: %s" % root)

    items = []
    for action in sorted(os.listdir(root)):
        action_dir = os.path.join(root, action)
        if not os.path.isdir(action_dir):
            continue
        for name in sorted(os.listdir(action_dir)):
            if not name.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                continue
            items.append((action, os.path.join(action_dir, name)))

    if not items:
        raise SystemExit("数据集为空：请把视频按 dataset/<动作名>/xxx.mp4 放置")

    cached = load_cache(cache) if cache else []
    known = {row.get("md5") for row in cached if row.get("md5")}

    todo, skipped = [], []
    for action, path in items:
        try:
            digest = _md5(path)
        except OSError as exc:
            print("  [跳过] 无法读取 %s：%s" % (path, exc))
            continue
        (skipped if digest in known else todo).append((action, path, digest))

    print("发现 %d 个视频：%d 个待提取，%d 个已在缓存中跳过（stride=%d, max_frames=%d）" % (
        len(items), len(todo), len(skipped), stride, max_frames))

    rows, failed = [], []
    if todo:
        extractor = PoseExtractor(model_complexity=1)
        try:
            for i, (action, path, digest) in enumerate(todo, 1):
                try:
                    seq = extractor.extract(path, stride=stride, max_frames=max_frames)
                    feat = features.extract(seq)
                    if not feat.get("ok"):
                        failed.append((path, feat.get("reason")))
                        print("  [%d/%d] 跳过 %s：%s" % (i, len(todo), os.path.basename(path), feat.get("reason")))
                        continue
                    row = dict(feat["metrics"])
                    row["label"] = action
                    row["file"] = path
                    row["md5"] = digest
                    rows.append(row)
                    print("  [%d/%d] %s -> %s 完成" % (i, len(todo), os.path.basename(path), action))
                except Exception as exc:
                    failed.append((path, str(exc)))
                    print("  [%d/%d] 失败 %s：%s" % (i, len(todo), os.path.basename(path), exc))
        finally:
            extractor.close()

    merged, added = merge_rows(cached, rows)
    if cache and merged:
        save_cache(merged, cache)
        print("新增 %d 条，特征缓存共 %d 条 -> %s" % (added, len(merged), cache))

    return merged, failed


def train_from_rows(rows, model_dir="ml_models", source="real"):
    from .features import METRIC_KEYS
    from .model import save_bundle, train_model

    if not rows:
        raise SystemExit("没有可用样本，训练中止")

    X = np.array([[float(r[k]) for k in METRIC_KEYS] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows])
    counts = {k: int((y == k).sum()) for k in sorted(set(y))}
    print("样本分布: %s" % counts)
    if len(set(y)) < 2:
        raise SystemExit("至少需要 2 个动作类别才能训练分类器")

    bundle, report = train_model(X, y)
    report["source"] = source
    report["class_counts"] = counts
    bundle["metadata"] = report
    path = save_bundle(bundle, model_dir)
    print("模型已保存: %s" % path)
    print("留出集准确率: %.2f%%   交叉验证: %.2f%% (±%.2f%%)" % (
        report["test_accuracy"] * 100, report["cv_mean"] * 100, report["cv_std"] * 100))
    return report


def bootstrap(model_dir="ml_models", per_class=400):
    """用参考模板合成数据集，训练开箱即用的基线模型。"""
    from .model import save_bundle, synthesize_dataset, train_model

    print("正在用专业参考模板合成训练集（每类 %d 条）..." % per_class)
    X, y = synthesize_dataset(samples_per_class=per_class)
    bundle, report = train_model(X, y)
    report["source"] = "reference-synthesis"
    report["note"] = "基线模型由专业动作参考模板合成训练，投入真实标注视频后可重新训练提升"
    bundle["metadata"] = report
    path = save_bundle(bundle, model_dir)
    print("基线模型已保存: %s" % path)
    print("交叉验证: %.2f%%" % (report["cv_mean"] * 100))
    return report


def rows_from_db(stride=4, max_frames=420, cache="dataset/features_db.csv", allow_user=False):
    """从数据库的标注记录 + uploads 视频构建数据集（按 md5 去重）。

    uploads/ 里是用户提交分析用的素材，默认**禁止**参与训练。
    只有显式传入 allow_user=True（CLI 参数 --allow-user-videos）才会读取。
    """
    import glob

    import mysql.connector

    from . import features
    from .pose import PoseExtractor

    if not allow_user:
        raise SystemExit(
            "已阻止：本命令会读取 uploads/ 里的用户分析视频。\n"
            "那些视频只用于分析，不作为训练数据。\n"
            "如需用自己新拍的训练素材，请放到 dataset/<动作名>/ 后运行 --dataset。")

    uri = os.environ.get("DATABASE_URL") or "mysql+mysqlconnector://root:sh134679@localhost/tabletennis"
    cred = uri.split("//", 1)[-1]
    userinfo, hostpart = cred.split("@", 1)
    user, password = userinfo.split(":", 1)
    hostport, database = hostpart.split("/", 1)
    host, port = (hostport.split(":", 1) + ["3306"])[:2]

    conn = mysql.connector.connect(host=host, port=int(port), user=user,
                                   password=password, database=database)
    cur = conn.cursor()
    cur.execute("SELECT 动作类型, 视频路径 FROM 动作分析结果 WHERE 视频路径 IS NOT NULL")
    records = cur.fetchall()
    conn.close()

    videos_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "uploads", "videos")
    by_name = {}
    for path in glob.glob(os.path.join(videos_root, "**", "*"), recursive=True):
        if os.path.isfile(path):
            by_name.setdefault(os.path.basename(path), path)

    seen, items = set(), []
    for action, path in records:
        path = path or ""
        real = path if os.path.exists(path) else by_name.get(os.path.basename(path))
        if not real or real in seen:
            continue
        seen.add(real)
        items.append((action, real))

    print("数据库去重后可用视频 %d 个" % len(items))
    if not items:
        raise SystemExit("数据库中没有可用的标注视频")

    extractor = PoseExtractor(model_complexity=1)
    rows = []
    try:
        for action, path in items:
            try:
                seq = extractor.extract(path, stride=stride, max_frames=max_frames)
                feat = features.extract(seq)
                if not feat.get("ok"):
                    print("  跳过 %s：%s" % (os.path.basename(path), feat.get("reason")))
                    continue
                row = dict(feat["metrics"])
                row.update({"label": action, "file": path, "md5": _md5(path)})
                rows.append(row)
                print("  %s -> %s 完成" % (os.path.basename(path), action))
            except Exception as exc:
                print("  失败 %s：%s" % (os.path.basename(path), exc))
    finally:
        extractor.close()

    if rows and cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        with open(cache, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("特征已缓存到 %s" % cache)
    return rows


def status(model_dir="ml_models"):
    from .model import META_FILE, load_bundle

    bundle = load_bundle(model_dir)
    if not bundle:
        print("未找到模型（%s/%s）" % (model_dir, "action_classifier.pkl"))
        print("可运行: python -m action_analysis --bootstrap")
        return
    meta = bundle.get("metadata", {})
    print("模型状态: 已加载")
    print("  训练来源: %s" % meta.get("source", "-"))
    print("  样本数  : %s" % meta.get("n_samples", "-"))
    print("  类别数  : %s" % meta.get("n_classes", "-"))
    print("  交叉验证: %s" % meta.get("cv_mean", "-"))
    print("  特征维度: %d" % len(bundle.get("feature_names", [])))
    path = os.path.join(model_dir, META_FILE)
    if os.path.exists(path):
        print("  元数据  : %s" % path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="乒乓球动作分类模型训练工具")
    parser.add_argument("--bootstrap", action="store_true", help="用参考模板生成基线模型")
    parser.add_argument("--dataset", metavar="DIR", help="真实标注视频目录")
    parser.add_argument("--from-db", action="store_true", help="从数据库标注视频建集训练")
    parser.add_argument("--allow-user-videos", action="store_true",
                        help="允许把 uploads/ 里的用户分析视频用于训练（默认禁止，通常不要加）")
    parser.add_argument("--status", action="store_true", help="查看模型状态")
    parser.add_argument("--evaluate", action="store_true", help="用缓存里的真实样本检验当前模型")
    parser.add_argument("--cache", default="dataset/features.csv", help="特征缓存路径")
    parser.add_argument("--model-dir", default="ml_models")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=420)
    parser.add_argument("--per-class", type=int, default=400)
    args = parser.parse_args(argv)

    if args.status:
        status(args.model_dir)
        return 0
    if args.evaluate:
        from .ingest import evaluate
        evaluate(args.cache, args.model_dir)
        return 0
    if args.dataset:
        rows, failed = extract_dataset(args.dataset, args.stride, args.max_frames, args.cache)
        if failed:
            print("失败 %d 个视频" % len(failed))
        train_from_rows(rows, args.model_dir, source="real-dataset")
        return 0
    if args.from_db:
        rows = rows_from_db(args.stride, args.max_frames, allow_user=args.allow_user_videos)
        train_from_rows(rows, args.model_dir, source="database-annotations")
        return 0
    if args.bootstrap:
        bootstrap(args.model_dir, args.per_class)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
