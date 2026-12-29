"""参考模板比对打分与技术反馈生成。"""

import numpy as np

from .features import METRIC_LABELS, METRIC_UNITS
from .geometry import robust_scale
from .reference import (ACTION_DRILLS, ACTION_FOCUS, METRIC_COACHING,
                        PRO_REFERENCE, RADAR_AXES, RANGES, WEIGHTS, standard_info)


def _defaults(action):
    if action in RANGES:
        return RANGES[action], WEIGHTS[action]
    # 未知动作：用全部动作的中位数区间兜底
    keys = RANGES["正手攻球"].keys()
    ranges, weights = {}, {}
    for key in keys:
        los = [RANGES[a][key][0] for a in RANGES]
        his = [RANGES[a][key][1] for a in RANGES]
        ranges[key] = (float(np.median(los)), float(np.median(his)))
        weights[key] = 1.0
    return ranges, weights


def score_metrics(metrics, action):
    """逐指标打分并加权得到总分。"""
    ranges, weights = _defaults(action)
    per_metric = {}
    total_w = 0.0
    total_s = 0.0

    for key, value in metrics.items():
        if key not in ranges:
            continue
        lo, hi = ranges[key]
        s = robust_scale(value, lo, hi)
        w = float(weights.get(key, 1.0))
        per_metric[key] = {
            "label": METRIC_LABELS.get(key, key),
            "value": round(float(value), 3),
            "unit": METRIC_UNITS.get(key, ""),
            "target": [round(float(lo), 3), round(float(hi), 3)],
            "score": round(float(s), 1),
            "weight": w,
            "status": "良好" if s >= 85 else ("一般" if s >= 70 else "待改进"),
            "note": PRO_REFERENCE.get(key, ""),
        }
        total_w += w
        total_s += w * s

    weighted_mean = (total_s / total_w) if total_w > 0 else 0.0
    # 技术动作有短板效应：13 项里 12 项满分、只有引拍塌到 60 分，
    # 简单加权平均仍会报 96 分"优秀"，这对指导毫无意义。
    # 这里用乘法折算（而非取最小值），既能惩罚短板，又不会被个别测量噪声直接归零：
    #   总分 = 加权均分 × (0.70 + 0.30 × 最弱项/100)
    worst = min((info["score"] for info in per_metric.values()), default=weighted_mean)
    overall = weighted_mean * (0.70 + 0.30 * worst / 100.0)
    return per_metric, overall


def radar_scores(per_metric):
    """把 13 个指标聚合成 6 维雷达数据。"""
    axes = []
    for name, keys in RADAR_AXES:
        vals = [per_metric[k]["score"] for k in keys if k in per_metric]
        axes.append({"name": name, "score": round(float(np.mean(vals)), 1) if vals else 0.0})
    return axes


def rating_label(score):
    """按短板折算后的总分给出评级。"""
    if score >= 90:
        return "优秀"
    elif score >= 80:
        return "良好"
    elif score >= 70:
        return "一般"
    return "待改进"


def build_feedback(per_metric, action):
    """按“权重 × 失分”排序，输出最值得改的问题与训练建议。"""
    focus = set(ACTION_FOCUS.get(action, []))
    items = []
    for key, info in per_metric.items():
        if info["score"] >= 88:
            continue
        lo, hi = info["target"]
        direction = "low" if info["value"] < lo else "high"
        coaching = METRIC_COACHING.get(key, {}).get(direction)
        if not coaching:
            continue
        problem, cue = coaching
        penalty = (100.0 - info["score"]) * info["weight"] * (1.25 if key in focus else 1.0)
        items.append({
            "metric": key,
            "label": info["label"],
            "value": info["value"],
            "unit": info["unit"],
            "target": info["target"],
            "score": info["score"],
            "problem": problem,
            "cue": cue,
            "severity": "高" if penalty >= 28 else ("中" if penalty >= 14 else "低"),
            "_penalty": penalty,
        })

    items.sort(key=lambda x: x["_penalty"], reverse=True)
    for item in items:
        item.pop("_penalty", None)

    if not items and per_metric:
        # 全部达标时不能只说"继续保持"——已经达标的爱好者更需要知道下一步往哪打磨。
        # 取达标度最低的一项，按它偏向哪一侧边界给出进阶提示。
        # 但如果最低项也接近满分（各指标都落在区间正中央），就不要再编建议了。
        key, info = min(per_metric.items(), key=lambda kv: kv[1]["score"])
        lo, hi = info["target"]
        direction = "low" if abs(info["value"] - lo) < abs(info["value"] - hi) else "high"
        coaching = METRIC_COACHING.get(key, {}).get(direction)
        if coaching and info["score"] < 98:
            items.append({
                "metric": key,
                "label": info["label"],
                "value": info["value"],
                "unit": info["unit"],
                "target": info["target"],
                "score": info["score"],
                "problem": "各项已达标，这一项最值得继续打磨",
                "cue": coaching[1],
                "severity": "进阶",
            })

    issues = items[:4]
    highlights = [
        {"label": info["label"], "value": info["value"], "unit": info["unit"]}
        for key, info in sorted(per_metric.items(), key=lambda kv: kv[1]["score"], reverse=True)[:3]
    ]
    drills = ACTION_DRILLS.get(action, [
        "多球练习巩固基本动作框架",
        "对镜空挥，检查动作完整性",
    ])
    return issues, highlights, list(drills)


def build_report(metrics, action):
    per_metric, overall = score_metrics(metrics, action)
    issues, highlights, drills = build_feedback(per_metric, action)
    weakest = None
    if per_metric:
        wkey, winfo = min(per_metric.items(), key=lambda kv: kv[1]["score"])
        weakest = {
            "metric": wkey,
            "label": winfo["label"],
            "value": winfo["value"],
            "unit": winfo["unit"],
            "target": winfo["target"],
            "score": winfo["score"],
        }
    return {
        "per_metric": per_metric,
        "overall": round(float(overall), 1),
        "rating": rating_label(overall),
        "weakest": weakest,
        "radar": radar_scores(per_metric),
        "issues": issues,
        "highlights": highlights,
        "drills": drills,
        # 这份报告拿什么当标准：实测参考视频，还是教学规范整理
        "standard": standard_info(action),
    }
