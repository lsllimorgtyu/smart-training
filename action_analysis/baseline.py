"""专业基准曲线对比。

指标评分只能告诉你"引拍幅度 66.8 分"，说不出"慢在哪、早了什么"。
这里把挥拍速度剖面按动作进度归一化（0% = 引拍起点，100% = 随挥结束），
与专业基准剖面逐点叠合，把偏差落到具体的时间点与幅度上：

    引拍比基准慢 0.12 秒 / 出手太急，加速只用了 0.06 秒 /
    击球后速度掉得太快，随挥没送出去

基准剖面不是从某段视频里量出来的，而是按技术教学规范中该动作的
峰值速度、挥拍时长、节奏比生成的标准速度变化过程，因此不存在
"拿某个人当尺子"的问题。曲线各动作共用一套形状骨架：
引拍段慢起、中段略提速、拍头回踩蓄力，触球瞬间冲到峰值；
随挥段靠余速自然衰减，不会立刻刹住。差异由每个动作的基准参数决定。
"""

import numpy as np

from .reference import RANGES

GRID = 41          # 归一化曲线采样点数

# 判定"爆发窗口"用的速度阈值（峰值比例）。
# 注意：这里刻意用「占整个挥拍的比例」而不是秒来描述。
# 分析管线按 stride=4 抽帧，60fps 下单帧间隔就有 67ms，
# 专业动作的爆发段本身只有 0.05~0.10 秒，用秒去讲会给出虚假精度。
RAMP_LEVEL = 0.50
RAMP_SHARE_GAP = 0.06


# 引拍段形状：起点已在移动 → 中段小幅提速 → 拍头回踩（蓄力）→ 触球爆发
PRE_SHAPE = np.array([
    [0.00, 0.18],
    [0.28, 0.30],
    [0.52, 0.34],
    [0.78, 0.19],
    [1.00, 1.00],
], dtype=float)

# 随挥段形状：触球后靠余速自然减速
POST_SHAPE = np.array([
    [0.00, 1.00],
    [0.14, 0.74],
    [0.34, 0.48],
    [0.60, 0.29],
    [1.00, 0.13],
], dtype=float)


def _median_params():
    """未知动作的兜底基准：取全部动作的中位数区间。"""
    keys = RANGES["正手攻球"].keys()
    merged = {}
    for key in keys:
        los = [RANGES[a][key][0] for a in RANGES]
        his = [RANGES[a][key][1] for a in RANGES]
        merged[key] = (float(np.median(los)), float(np.median(his)))
    return merged


def _params(action):
    """由参考区间推导基准曲线的关键参数（全部带量纲，便于直接比较）。"""
    ranges = RANGES.get(action) or _median_params()

    swing = float(np.mean(ranges["swing_time"]))
    tempo = float(np.mean(ranges["tempo_ratio"]))
    tempo = max(tempo, 0.2)
    back_time = swing * tempo / (1.0 + tempo)
    forward_time = swing / (1.0 + tempo)

    return {
        "peak": float(np.mean(ranges["peak_wrist_speed"])),
        "swing_time": swing,
        "tempo": tempo,
        "back_time": back_time,
        "forward_time": forward_time,
        "u_contact": tempo / (1.0 + tempo),
        "contact_height": float(np.mean(ranges["wrist_height_contact"])),
        "follow_amplitude": float(np.mean(ranges["follow_through"])),
    }


def _smooth(y, k=5):
    if y.size < k:
        return y
    pad = k // 2
    padded = np.pad(y, pad, mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def template_curve(action, n=GRID, u_contact=None):
    """生成专业基准速度剖面（身宽/秒），并返回击球点在归一化进度上的位置。

    u_contact 留空时按该动作的节奏比推导；传入 0-1 的值可生成
    "节奏不同但形状相同"的对照曲线（自检与将来的个性化基准会用到）。
    """
    p = _params(action)
    u = np.linspace(0.0, 1.0, n)
    uc = float(p["u_contact"] if u_contact is None else u_contact)
    uc = min(max(uc, 0.05), 0.95)

    pre = u <= uc
    post = ~pre

    out = np.empty(n, dtype=float)
    out[pre] = np.interp(u[pre] / max(uc, 1e-6), PRE_SHAPE[:, 0], PRE_SHAPE[:, 1])
    out[post] = np.interp((u[post] - uc) / max(1.0 - uc, 1e-6),
                          POST_SHAPE[:, 0], POST_SHAPE[:, 1])

    out = _smooth(out, 5)
    peak = float(np.max(out))
    if peak > 1e-6:
        out = out / peak
    out = out * p["peak"]
    return u, out, uc


def _resample(t, y, tq):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 2:
        return np.zeros_like(tq)
    t, y = t[ok], y[ok]
    order = np.argsort(t)
    return np.interp(tq, t[order], y[order], left=y[order][0], right=y[order][-1])


def _ramp_share(u, curve):
    """从半速到峰值的加速过程，占整个挥拍的比例（0-1）。"""
    peak = float(np.max(curve))
    if peak <= 1e-6:
        return None
    i_peak = int(np.argmax(curve))
    prev = np.where(curve[:i_peak + 1] < RAMP_LEVEL * peak)[0]
    if prev.size == 0:
        return 0.0
    i_half = int(prev[-1])
    return max(0.0, float(u[i_peak] - u[i_half]))


def _residual(u, curve, u_contact):
    """随挥中段的速度残留（相对峰值）。收拍越早，这个数越小。"""
    peak = float(np.max(curve))
    if peak <= 1e-6:
        return 0.0
    probe = u_contact + 0.5 * (1.0 - u_contact)
    idx = int(np.argmin(np.abs(u - probe)))
    return float(curve[idx] / peak)


def _dev(phase, title, detail, penalty):
    return {
        "phase": phase,
        "title": title,
        "detail": detail,
        "penalty": float(penalty),
    }


def _build_deviations(p, back_t, forward_t, actual, base, u, peak_a, peak_b, metrics):
    """把曲线差异拆成几条能直接执行的偏差说明。

    时间类偏差的门槛设为 0.06 秒（约 30fps 下两帧）：再小的差异
    落在抽帧抖动范围内，说出来就是噪声。
    """
    items = []
    min_dt = 0.06

    # 1) 引拍用时
    d_back = back_t - p["back_time"]
    if abs(d_back) >= min_dt:
        if d_back > 0:
            items.append(_dev(
                "引拍",
                "引拍比专业基准慢 %.2f 秒" % abs(d_back),
                "你用了 %.2f 秒，基准是 %.2f 秒。引拍拖长会压缩后面的加速段，"
                "来球快时容易被顶住——对方触球的那一刻就该开始引拍了。"
                % (back_t, p["back_time"]),
                abs(d_back) / 0.10 * 16,
            ))
        else:
            items.append(_dev(
                "引拍",
                "引拍比专业基准快 %.2f 秒" % abs(d_back),
                "你只用了 %.2f 秒（基准 %.2f 秒）。蓄力时间被压缩，"
                "力量多半只能靠手臂硬甩，转体的力没用上。"
                % (back_t, p["back_time"]),
                abs(d_back) / 0.10 * 14,
            ))

    # 2) 随挥用时（与下面的"残留速度"是两件事：一个看时长，一个看有没有送出去）
    d_fwd = forward_t - p["forward_time"]
    if abs(d_fwd) >= min_dt:
        if d_fwd < 0:
            items.append(_dev(
                "随挥",
                "随挥比专业基准短 %.2f 秒" % abs(d_fwd),
                "你的随挥只用了 %.2f 秒（基准 %.2f 秒）。击球后过早收拍，"
                "动作没有走完，出球的稳定性与弧线都会打折。"
                % (forward_t, p["forward_time"]),
                abs(d_fwd) / 0.12 * 20,
            ))
        else:
            items.append(_dev(
                "随挥",
                "随挥比专业基准长 %.2f 秒" % abs(d_fwd),
                "你的随挥用了 %.2f 秒（基准 %.2f 秒）。收不住会让还原变慢，"
                "下一板来不及准备。" % (forward_t, p["forward_time"]),
                abs(d_fwd) / 0.12 * 14,
            ))

    # 3) 爆发加速窗口（用占全程的比例，避免抽帧精度撑不起的"秒"）
    ramp_a = _ramp_share(u, actual)
    ramp_b = _ramp_share(u, base)
    if ramp_a is not None and ramp_b is not None:
        if ramp_a < ramp_b - RAMP_SHARE_GAP:
            items.append(_dev(
                "击球",
                "出手太急：从半速到触球只占全程 %.0f%%" % (ramp_a * 100),
                "专业基准是 %.0f%%。加速被压缩到最后一下猛甩，摩擦不充分，"
                "容易打薄——先在引拍末端让拍头真正慢下来，再果断加速。"
                % (ramp_b * 100),
                (ramp_b - ramp_a) * 130,
            ))
        elif ramp_a > ramp_b + RAMP_SHARE_GAP * 1.7:
            items.append(_dev(
                "击球",
                "加速段拖得太长：占全程 %.0f%%" % (ramp_a * 100),
                "专业基准是 %.0f%%。从引拍结束到触球应该是一次短促、连贯的爆发，"
                "中间一停顿，速度就上不去了。" % (ramp_b * 100),
                (ramp_a - ramp_b) * 90,
            ))

    # 4) 随挥残留速度。注意两边各用自己的击球点：拿基准的击球点去量用户曲线，
    # 节奏偏慢的人会被误判成"触球后仍在发力"。
    uc_actual = back_t / (back_t + forward_t)
    res_a = _residual(u, actual, uc_actual)
    res_b = _residual(u, base, p["u_contact"])
    if res_b > 1e-6:
        if res_a < res_b * 0.75:
            items.append(_dev(
                "随挥",
                "击球后速度掉得太快，随挥没送出去",
                "触球后走完一半随挥时，你只剩峰值的 %.0f%%，专业基准还有 %.0f%%。"
                "说明球一碰就想收手——击球后顺着方向再送出去，动作才完整。"
                % (res_a * 100, res_b * 100),
                (1.0 - res_a / res_b) * 30,
            ))
        elif res_a > res_b * 1.45:
            items.append(_dev(
                "随挥",
                "触球后仍在发力，随挥偏长",
                "同样位置你的速度还有峰值的 %.0f%%（基准 %.0f%%）。"
                "随挥是方向的结果，不是再使一次劲，收在眉心或对侧肩附近就够了。"
                % (res_a * 100, res_b * 100),
                (res_a / res_b - 1.0) * 20,
            ))

    # 5) 峰值速度
    ratio = peak_a / max(peak_b, 1e-6)
    if ratio < 0.82:
        items.append(_dev(
            "力量",
            "挥拍峰值只有基准的 %.0f%%" % (ratio * 100),
            "%.1f 对 %.1f 身宽/秒。差距通常不在力气，而在发力链："
            "蹬地 → 转髋 → 送肩 → 收前臂，四段叠加才有这个峰值。"
            % (peak_a, peak_b),
            (1.0 - ratio) * 40,
        ))
    elif ratio > 1.30:
        items.append(_dev(
            "力量",
            "峰值速度超出基准 %.0f%%" % ((ratio - 1.0) * 100),
            "%.1f 对 %.1f 身宽/秒。速度有余但往往伴随失控，"
            "先把命中率稳定下来，再往上加速度。" % (peak_a, peak_b),
            (ratio - 1.0) * 16,
        ))

    # 6) 击球点高度（沿垂直方向的空间偏差）
    height = float(metrics.get("wrist_height_contact") or 0.0)
    d_h = height - p["contact_height"]
    if abs(d_h) >= 0.08:
        items.append(_dev(
            "击球点",
            "击球点比基准%s %.2f 身宽" % ("低" if d_h < 0 else "高", abs(d_h)),
            "你的击球点在肩下 %.2f 身宽，基准是 %.2f 身宽。%s"
            % (height, p["contact_height"],
               "击球点偏低容易被顶住，试着迎前、在腰以上触球。" if d_h < 0
               else "击球点偏高压不住球，把触球位置放回身体侧前方。"),
            abs(d_h) / 0.25 * 18,
        ))

    items.sort(key=lambda x: x["penalty"], reverse=True)

    # 同一阶段只留最严重的一条：随挥"太短"和随挥"掉得太快"说的其实是同一件事，
    # 两条一起抛给用户只会让人觉得系统自相矛盾。
    picked, seen = [], set()
    for item in items:
        if item["phase"] in seen:
            continue
        seen.add(item["phase"])
        picked.append(item)

    result = []
    for item in picked[:4]:
        score = item.pop("penalty")
        item["severity"] = "高" if score >= 26 else ("中" if score >= 12 else "低")
        result.append(item)
    return result


def compare(feat, action):
    """生成与专业基准曲线的对比结果；数据不足时返回 None。"""
    series = (feat or {}).get("series") or {}
    metrics = (feat or {}).get("metrics") or {}
    t = series.get("t")
    speed = series.get("speed")
    if not t or not speed:
        return None

    swing = float(metrics.get("swing_time") or 0.0)
    tempo = float(metrics.get("tempo_ratio") or 0.0)
    if swing <= 0 or tempo <= 0:
        return None

    back_t = swing * tempo / (1.0 + tempo)
    forward_t = swing / (1.0 + tempo)
    t_contact = float(series.get("contact_t") or 0.0)
    t0 = t_contact - back_t
    t1 = t_contact + forward_t
    span = t1 - t0
    if span < 0.08:
        return None

    p = _params(action)
    u, base, u_contact = template_curve(action, GRID)
    actual = np.clip(_resample(t, speed, t0 + u * span), 0.0, None)

    peak_a = float(np.max(actual))
    peak_b = float(np.max(base))
    if peak_a <= 1e-6:
        return None

    # 吻合度只看形状与节奏：两条曲线各自按峰值归一化，
    # 否则"整体偏慢"会连带把形状上的差异一起放大。
    norm_a = actual / peak_a
    norm_b = base / max(peak_b, 1e-6)
    rmse = float(np.sqrt(np.mean((norm_a - norm_b) ** 2)))
    match = float(np.clip(100.0 * np.exp(-2.4 * rmse), 0.0, 100.0))

    deviations = _build_deviations(
        p, back_t, forward_t, actual, base, u, peak_a, peak_b, metrics
    )

    if match >= 85:
        verdict = "节奏与专业基准高度接近"
    elif match >= 70:
        verdict = "整体框架接近，细节有差距"
    elif match >= 55:
        verdict = "节奏与基准差异明显"
    else:
        verdict = "动作结构与专业基准差距较大"

    return {
        "action": action,
        "matched_action": action if action in RANGES else "通用基准",
        "u": [round(float(v) * 100, 1) for v in u],
        "actual": [round(float(v), 2) for v in actual],
        "baseline": [round(float(v), 2) for v in base],
        "u_contact": round(float(u_contact) * 100, 1),
        "u_contact_actual": round(back_t / (back_t + forward_t) * 100, 1),
        "peak": round(peak_a, 2),
        "peak_baseline": round(peak_b, 2),
        "back_time": round(back_t, 3),
        "back_time_baseline": round(p["back_time"], 3),
        "follow_time": round(forward_t, 3),
        "follow_time_baseline": round(p["forward_time"], 3),
        "match": round(match, 1),
        "verdict": verdict,
        "deviations": deviations,
    }
