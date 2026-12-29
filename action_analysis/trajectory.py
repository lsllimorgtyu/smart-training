"""手腕轨迹的空间对比：回答"这一板球拍走的是哪条线、在哪儿碰到球"。

指标说"击球点高度偏低"，速度剖面说"引拍慢了 0.1 秒"，
但教练上手比划的其实是空间：拍子从哪儿起、在哪儿触球、走到哪儿收住。
这一层就是把这条线叠到专业参考轨迹上。

三段式做法：

1. **换算到身体坐标系**。`features.build_series` 已经把持拍手腕换算成
   身体相对的三维分量——原点在肩中点，三个轴分别是
   左右（+ 持拍手一侧）、前后（+ 面朝方向）、上下（+ 肩以上），
   并按窗口肩宽归一化。站位、朝向、镜头远近、身高因此全被消掉，
   不同机位拍出来的动作才能放进同一个坐标系里比较。

2. **参考轨迹**。由教学规范里该动作的三个空间锚点（引拍终点 / 击球点 /
   随挥终点）构造，中间用 Catmull-Rom 平滑连接再按弧长重采样。
   和参考区间是同一套标准，**不来自任何个人视频**。

3. **按弧长而不是时间对齐**。比的是"路线"；快慢的差异交给
   `baseline` 那条速度曲线去说，两条链路各管一件事，不会互相打架。

前后方向（身体面朝方向）在正面机位下几乎只能靠 MediaPipe 的 z 通道推出来，
而 z 的噪声明显大于 x/y。左右方向反过来：球员侧对镜头时肩线压进纵深，
二维投影只剩十几像素，「左右」就不再是测量而是噪声。
所以两个横向轴各自带一个可观测标记（`features` 里算好，写进 trajectory["axes"]），
不可观测的那一维既不参与吻合度，也不会在报告里给出偏差——机位给不出的信息，
不能靠猜补上。
"""

import numpy as np

from .reference import ANCHOR_OVERRIDES, RANGES

GRID = 41          # 轨迹重采样点数
MIN_PATH = 0.18    # 弧长小于这个值（单位：肩宽）就不足以判断路线

# 各动作的三个空间锚点（身体坐标系，单位：肩宽）
#   contact : 击球点的（左右, 前后）位置；竖直高度直接取自参考区间
#             wrist_height_contact（向上为正）
#   back    : 由击球点指向**引拍终点**的方向分量（左右, 前后, 上下）
#   follow  : 由击球点指向**随挥终点**的方向分量
# 左右方向统一为「+ 持拍手一侧」，左手选手不必单独写一套。
ANCHORS = {
    "正手弧圈": {
        "contact": (0.22, 0.55),
        "back": (0.25, -0.79, -0.55),     # 沉到腰以下、向后让出空间
        "follow": (-0.32, 0.55, 0.75),    # 向前上方收，收过身体中线
    },
    "正手攻球": {
        "contact": (0.20, 0.50),
        "back": (0.15, -0.85, -0.42),
        "follow": (-0.30, 0.85, 0.40),
    },
    "反手推挡": {
        "contact": (0.06, 0.55),
        "back": (0.05, -0.92, -0.28),     # 贴近身前直线后引
        "follow": (0.02, 0.94, 0.25),
    },
    "反手弧圈": {
        "contact": (0.05, 0.42),
        "back": (0.03, -0.55, -0.72),
        "follow": (0.12, 0.62, 0.78),
    },
    "发球": {
        "contact": (0.10, 0.42),
        "back": (0.04, -0.35, -0.92),     # 抛球后下沉蓄力
        "follow": (0.04, 0.72, -0.62),    # 下旋：向前下方送出
    },
    "搓球": {
        "contact": (0.06, 0.46),
        "back": (0.03, -0.62, -0.62),
        "follow": (0.02, 0.82, -0.48),    # 向下切送，收得短
    },
    "削球": {
        "contact": (0.05, 0.42),
        "back": (0.06, -0.42, -0.90),
        "follow": (-0.04, 0.58, -0.80),   # 中远台自上而下削
    },
}


def _norm(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])


def _params(action):
    """三个锚点的绝对坐标（身体坐标系，单位：肩宽）。

    有实测标准时直接用实测锚点：三个点都是量出来的，"绕过身体中线多少""随挥收到哪"
    这些位置问题就不再是推断。没有实测标准时，退回人工定义的方向 + 区间均值。
    """
    measured = ANCHOR_OVERRIDES.get(action)
    if measured and all(k in measured for k in ("contact", "back", "follow")):
        return (np.asarray(measured["contact"], dtype=float),
                np.asarray(measured["back"], dtype=float),
                np.asarray(measured["follow"], dtype=float))

    ranges = RANGES.get(action) or RANGES["正手攻球"]
    anchor = ANCHORS.get(action) or ANCHORS["正手攻球"]

    height = float(np.mean(ranges["wrist_height_contact"]))
    contact = np.array([anchor["contact"][0], anchor["contact"][1], height])

    back = contact + _norm(anchor["back"]) * float(np.mean(ranges["backswing_amplitude"]))
    follow = contact + _norm(anchor["follow"]) * float(np.mean(ranges["follow_through"]))
    return contact, back, follow


def _arc_resample(points, n, dims=None):
    """按弧长等距重采样，保持形状、去掉速度差异。

    dims 指定用哪几维计算弧长。机位看不全的方向不能参与弧长，
    否则那一维上的噪声会把整条曲线的弧长撑大，把击球点推到错误的位置上——
    表现出来就是"击球点高度"和轨迹锚点互相矛盾。
    """
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0:
        return np.zeros((n, 3))
    if p.shape[0] == 1:
        return np.repeat(p[:1], n, axis=0)
    use = list(range(p.shape[1])) if dims is None else list(dims)
    seg = np.linalg.norm(np.diff(p[:, use], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 1e-9:
        return np.repeat(p[:1], n, axis=0)
    target = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(target, cum, p[:, axis]) for axis in range(p.shape[1])], axis=1)


def _catmull(points, n):
    """经过三个锚点的 Catmull-Rom 平滑曲线（端点用镜像延长）。"""
    p = np.asarray(points, dtype=float)
    if p.shape[0] < 3:
        return _arc_resample(p, n)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    samples = []
    per = max(2, int(np.ceil(n / float(p.shape[0] - 1))))
    for i in range(p.shape[0] - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        last = (i == p.shape[0] - 2)
        for t in np.linspace(0.0, 1.0, per, endpoint=last):
            t2, t3 = t * t, t * t * t
            samples.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.asarray(samples, dtype=float)


def reference_track(action, n=GRID):
    """专业参考轨迹（按弧长重采样），带击球点在弧长上的位置。"""
    contact, back, follow = _params(action)
    curve = _catmull([back, contact, follow], max(n * 3, 120))
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    idx = int(np.argmin(np.linalg.norm(curve - contact, axis=1)))
    frac = float(cum[idx] / max(cum[-1], 1e-9))
    grid = _arc_resample(curve, n)
    return {
        "points": grid,
        "contact_frac": frac,
        "gi": int(round(frac * (n - 1))),
        "anchors": {"back": back, "contact": contact, "follow": follow},
    }


def _dev(phase, title, detail, penalty, axis=None):
    return {
        "phase": phase,
        "title": title,
        "detail": detail,
        "penalty": float(penalty),
        "axis": axis,
    }


def _svg(a, b, ca, cb, w=214, h=168, pad=18):
    """把两条二维轨迹投到等比例的 SVG 坐标上（x/y 同一把尺子，形状才不走样）。"""
    stack = np.vstack([a, b, [[0.0, 0.0]]])
    xmin, ymin = stack.min(axis=0)
    xmax, ymax = stack.max(axis=0)
    spanx = max(float(xmax - xmin), 0.35)
    spany = max(float(ymax - ymin), 0.35)
    scale = min((w - 2.0 * pad) / spanx, (h - 2.0 * pad) / spany)
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0

    def px(x):
        return w / 2.0 + (x - cx) * scale

    def py(y):
        return h / 2.0 - (y - cy) * scale

    def enc(pts):
        return " ".join("%.1f,%.1f" % (px(p[0]), py(p[1])) for p in pts)

    return {
        "w": w, "h": h,
        "actual": enc(a),
        "baseline": enc(b),
        "origin_x": round(px(0.0), 1),
        "origin_y": round(py(0.0), 1),
        "contact_actual": [round(px(ca[0]), 1), round(py(ca[1]), 1)],
        "contact_baseline": [round(px(cb[0]), 1), round(py(cb[1]), 1)],
    }


def _build_deviations(user, ref, obs, weak_forward):
    """把空间差异拆成几条教练能直接说出口的话。

    obs          哪几个方向是这段机位真的看得见的（"lateral"/"forward"/"vertical"）。
                 看不见的方向一律不给结论——侧视机位下"击球点偏持拍侧多少"
                 根本不是测量，是噪声。
    weak_forward 前后方向虽然可测，但依赖深度通道，结论要加限定语。
    """
    items = []
    u_back, u_contact, u_follow = user["back"], user["contact"], user["follow"]
    r_back, r_contact, r_follow = ref["back"], ref["contact"], ref["follow"]
    has_lat = "lateral" in obs
    has_fwd = "forward" in obs

    # 1) 击球点：高低 / 前后 / 左右
    dh = float(r_contact[2] - u_contact[2])          # > 0 表示你更低
    if abs(dh) >= 0.16:
        if dh > 0:
            items.append(_dev(
                "击球点",
                "击球点比基准低 %.2f 身宽" % dh,
                "你在肩下 %.2f 身宽触球，基准是 %.2f。击球点偏低容易被球顶住、借不上力，"
                "弧线只能靠手腕硬提——迎前一点，把触球位置提到腰与胸口之间。"
                % (-u_contact[2], -r_contact[2]),
                abs(dh) / 0.30 * 22, "vertical",
            ))
        else:
            items.append(_dev(
                "击球点",
                "击球点比基准高 %.2f 身宽" % (-dh),
                "你在肩下 %.2f 身宽触球，基准是 %.2f。击球点偏高压不住弧线，球容易出台——"
                "把拍子放低，在身体侧前方触球，让重心带着手往下走。"
                % (-u_contact[2], -r_contact[2]),
                abs(dh) / 0.30 * 18, "vertical",
            ))

    if has_fwd:
        df = float(u_contact[1] - r_contact[1])      # > 0 表示你更靠前
        if abs(df) >= 0.20:
            if df < 0:
                title = "击球点离身体比基准近 %.2f 身宽" % (-df)
                detail = ("球拍离身体中线只有 %.2f 身宽，基准是 %.2f。贴着身体打球，前臂展不开，"
                          "只能靠手腕甩——把击球点往前让出半个身位，用转体把人送出去。"
                          % (u_contact[1], r_contact[1]))
            else:
                title = "击球点比基准远 %.2f 身宽" % df
                detail = ("球拍伸到身体前 %.2f 身宽，基准是 %.2f。够得太远重心会跟着出去，"
                          "击完回不来——收一点距离，靠转体而不是伸手去够。"
                          % (u_contact[1], r_contact[1]))
            if weak_forward:
                detail += "（前后方向在当前机位看不全，这一条仅供参考）"
            items.append(_dev("击球点", title, detail, abs(df) / 0.36 * 16, "forward"))

    if has_lat:
        dl = float(u_contact[0] - r_contact[0])      # > 0 表示更偏持拍侧
        if abs(dl) >= 0.20:
            if dl > 0:
                items.append(_dev(
                    "击球点",
                    "击球点比基准更靠持拍侧 %.2f 身宽" % dl,
                    "你在身体中线外 %.2f 身宽处触球，基准 %.2f。击球点跑得太靠外，"
                    "身体转动的作用就被甩到外侧了——收回来，让击球点靠近身体中线。"
                    % (u_contact[0], r_contact[0]),
                    abs(dl) / 0.36 * 15, "lateral",
                ))
            else:
                items.append(_dev(
                    "击球点",
                    "击球点比基准更靠身体中线 %.2f 身宽" % (-dl),
                    "你在身体中线外只有 %.2f 身宽，基准 %.2f。击球点挤在身前正中，"
                    "前臂没有展开的空间，吃球薄——让出一点距离再触球。"
                    % (u_contact[0], r_contact[0]),
                    abs(dl) / 0.36 * 15, "lateral",
                ))

    # 2) 引拍终点：先看沉没沉下去，再看让出的空间够不够
    db = u_back - r_back
    if abs(db[2]) >= 0.18:
        if db[2] > 0:
            items.append(_dev(
                "引拍",
                "引拍终点比基准高 %.2f 身宽" % db[2],
                "球拍只落到肩下 %.2f 身宽，基准是 %.2f。引拍没沉下去，就没有由下往上摩擦的空间，"
                "弧圈容易打成“碰”——先让拍头掉到腰以下，再起手。"
                % (-u_back[2], -r_back[2]),
                abs(db[2]) / 0.32 * 24, "vertical",
            ))
        else:
            items.append(_dev(
                "引拍",
                "引拍终点比基准低 %.2f 身宽" % (-db[2]),
                "球拍沉到肩下 %.2f 身宽，基准是 %.2f。沉得过低，起拍要多走一段路，"
                "来球一快就赶不上——把引拍高度提到腰附近，宁短勿低。"
                % (-u_back[2], -r_back[2]),
                abs(db[2]) / 0.32 * 14, "vertical",
            ))
    elif has_fwd:
        dspace = float(r_back[1] - u_back[1])        # > 0 表示你的引拍位置更靠前（让得少）
        if abs(dspace) >= 0.22:
            if dspace > 0:
                title = "引拍没有让出空间（比基准靠前 %.2f 身宽）" % dspace
                detail = ("引拍结束时球拍在身体前 %.2f 身宽，基准是身前 %.2f。空间不够，"
                          "只能靠手臂快速回拉补，挥拍轨迹就短了——向后多让出半个身位。"
                          % (u_back[1], r_back[1]))
            else:
                title = "引拍幅度比基准大 %.2f 身宽" % (-dspace)
                detail = ("引拍结束时球拍落到身后 %.2f 身宽，基准是身前 %.2f。拉得太大，"
                          "动作变长、还原变慢——缩小引拍半径，用转体让空间而不是甩手臂。"
                          % (-u_back[1], r_back[1]))
            if weak_forward:
                detail += "（前后方向在当前机位看不全，这一条仅供参考）"
            items.append(_dev("引拍", title, detail, abs(dspace) / 0.40 * 15, "forward"))

    # 3) 随挥终点
    dfw = u_follow - r_follow
    if abs(dfw[2]) >= 0.20:
        if dfw[2] < 0:
            items.append(_dev(
                "随挥",
                "随挥终点比基准低 %.2f 身宽" % (-dfw[2]),
                "你的球拍只收到肩下 %.2f 身宽，基准收到肩%s %.2f。说明球一出手就收拍了，"
                "动作没走完，出球的稳定性和弧线都会打折——顺着击球方向再送出去。"
                % (-u_follow[2], "上" if r_follow[2] >= 0 else "下", abs(r_follow[2])),
                abs(dfw[2]) / 0.34 * 22, "vertical",
            ))
        else:
            items.append(_dev(
                "随挥",
                "随挥终点比基准高 %.2f 身宽" % dfw[2],
                "球拍收到肩%s %.2f，基准收到肩下 %.2f。收得过高，多半是手臂还在往上拔，"
                "力量没有落在球上，而且还原会慢——收到眉心或对侧肩附近就停。"
                % ("上" if u_follow[2] >= 0 else "下", abs(u_follow[2]), -r_follow[2]),
                abs(dfw[2]) / 0.34 * 14, "vertical",
            ))

    if has_lat and abs(dfw[0]) >= 0.24:
        if dfw[0] > 0:
            items.append(_dev(
                "随挥",
                "随挥没有走到身体另一侧（差 %.2f 身宽）" % dfw[0],
                "正手动作的随挥要收过身体中线，你现在停在持拍侧 %.2f 身宽处，基准是 %.2f。"
                "没收过去，说明转体在中途就停了，力量断在击球瞬间。"
                % (u_follow[0], r_follow[0]),
                abs(dfw[0]) / 0.36 * 18, "lateral",
            ))
        else:
            items.append(_dev(
                "随挥",
                "随挥收得过远（比基准多 %.2f 身宽）" % (-dfw[0]),
                "球拍收到 %.2f 身宽处，基准是 %.2f。收得太远会让身体散开、还原变慢，"
                "下一板来不及衔接。" % (u_follow[0], r_follow[0]),
                abs(dfw[0]) / 0.36 * 12, "lateral",
            ))

    # 4) 挥拍方向的倾角：同样是从引拍到击球，路线是"平推"还是"由下往上提"
    #    只算看得见的分量，否则侧视机位下左右那一维的噪声会把角度整体带偏。
    dims = [i for i, name in enumerate(("lateral", "forward", "vertical")) if name in obs]
    v_user = (u_contact - u_back)[dims]
    v_ref = (r_contact - r_back)[dims]
    nu, nr = np.linalg.norm(v_user), np.linalg.norm(v_ref)
    if nu > 1e-6 and nr > 1e-6:
        ang = float(np.degrees(np.arccos(np.clip(float(np.dot(v_user, v_ref)) / (nu * nr), -1.0, 1.0))))
        if ang >= 18.0:
            tilt_user = np.degrees(np.arctan2(float(v_user[-1]), max(abs(float(v_user[0])), 1e-6)))
            tilt_ref = np.degrees(np.arctan2(float(v_ref[-1]), max(abs(float(v_ref[0])), 1e-6)))
            flatter = tilt_user < tilt_ref
            items.append(_dev(
                "挥拍路线",
                "从引拍到击球的方向与基准差 %.0f°" % ang,
                "你这一段上升 %.2f、前送 %.2f 身宽，基准是 %.2f / %.2f。%s"
                % (float(u_contact[2] - u_back[2]), float(u_contact[1] - u_back[1]),
                   float(r_contact[2] - r_back[2]), float(r_contact[1] - r_back[1]),
                   "走向偏平，球是被“推”过去的，摩擦不足——多沉一点引拍，让拍子由下往上走。"
                   if flatter else
                   "走向偏陡，向上的成分太多，容易打薄——前送要够，让拍子更多地走向球的前方。"),
                ang / 40.0 * 20, "plane",
            ))

    items.sort(key=lambda x: x["penalty"], reverse=True)

    # 同一阶段只留最严重的一条：避免"随挥太短"和"随挥掉得太快"这种
    # 其实在说同一件事的重复项。击球点是例外——"偏低"和"离身体太近"
    # 是两个独立的纠正动作，可以同时出现。
    picked, seen = [], set()
    for item in items:
        key = item["phase"]
        if key == "击球点":
            key += "|v" if item.get("axis") == "vertical" else "|x"
        if key in seen:
            continue
        seen.add(key)
        picked.append(item)
        if len(picked) >= 4:
            break

    result = []
    for item in picked:
        score = item.pop("penalty")
        item["severity"] = "高" if score >= 26 else ("中" if score >= 12 else "低")
        result.append(item)
    return result


def compare(feat, action):
    """生成轨迹对比结果；数据不足时返回 None。

    只比对这段机位真正看得见的方向：侧视时左右落在镜头纵深上，
    正面时前后只能靠深度推。把看不见的那一维拉进吻合度计算，
    得到的百分比没有意义，还会把弧长对齐推偏。
    """
    series = (feat or {}).get("series") or {}
    traj = series.get("trajectory") or {}
    pts = np.asarray(traj.get("points") or [], dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] != 3:
        return None

    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 4:
        return None

    all_axes = ("lateral", "forward", "vertical")
    flags = traj.get("axes") or {}
    obs = [name for name in all_axes if flags.get(name, True)]
    if not obs:
        obs = ["vertical"]
    dims = [all_axes.index(name) for name in obs]

    seg = np.linalg.norm(np.diff(pts[:, dims], axis=0), axis=1)
    total = float(np.sum(seg))
    if total < MIN_PATH:
        return None

    action = action if action in ANCHORS else "正手攻球"
    ref = reference_track(action)
    depth = float(traj.get("depth") or 0.0)
    planar = float(traj.get("planar") or 0.0)

    contact_u = float(np.clip(traj.get("contact_u") or 0.5, 0.05, 0.95))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    ci = int(round(contact_u * (pts.shape[0] - 1)))
    frac = float(cum[min(ci, cum.size - 1)] / max(total, 1e-9))

    grid = _arc_resample(pts, GRID, dims=dims)
    gi = int(round(frac * (GRID - 1)))

    user = {"back": grid[0], "contact": grid[gi], "follow": grid[-1]}
    ref_pts = ref["points"]
    ref_anchor = {"back": ref_pts[0], "contact": ref_pts[ref["gi"]], "follow": ref_pts[-1]}

    # 路线吻合度：同一弧长位置上的距离（单位：肩宽），只算可观测的方向
    diff = (grid - ref_pts)[:, dims]
    rms = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    match = float(np.clip(100.0 * np.exp(-2.3 * rms), 0.0, 100.0))

    weak_forward = ("forward" in obs) and bool(depth < 0.55 and planar < 0.75)
    deviations = _build_deviations(user, ref_anchor, obs, weak_forward)

    # 这一板的起止边界没判干净时，三个锚点量的其实是错的时间点：
    # 引拍起点可能落在上一板的随挥上，于是"引拍终点比基准高 2.5 身宽"这种
    # 结论看着像技术问题，实际是切分问题。这种时候只报整体吻合度，
    # 不再逐条给纠正建议——宁可少说，不能说错。
    window_seconds = float((feat.get("quality") or {}).get("window_seconds") or 0.0)
    reliable = bool(feat.get("quality_ok", True))

    if match >= 86:
        verdict = "球拍走线与专业基准高度贴合"
    elif match >= 72:
        verdict = "大方向一致，个别位置有偏差"
    elif match >= 55:
        verdict = "路线与基准差别明显"
    else:
        verdict = "球拍走线与专业基准差距较大"

    view = traj.get("view") or "当前机位"
    if "lateral" not in obs:
        view_note = ("当前是%s，身体基本侧对镜头，左右方向落在镜头纵深上、二维看不出来，"
                     "本次只对比前后与上下两个方向。" % view)
    elif weak_forward:
        view_note = "当前是%s，前后方向只能靠深度通道推断，前后轴上的结论仅供参考。" % view
    else:
        view_note = "当前是%s，三个方向都可用于判断。" % view

    if not reliable:
        view_note += ("这一板的起止边界判得不干净（窗口 %.2f 秒），三个锚点量的时机不一定对，"
                      "本次不给轨迹吻合度和逐条偏差；重新拍一段单次挥拍、"
                      "起始有明确停顿的素材会更准。" % window_seconds)
        deviations = []

    hidden = [name for name in all_axes if name not in obs]

    def _anchor(name, u, r):
        def pack(values):
            return {key: (None if key in hidden else round(float(values[i]), 3))
                    for i, key in enumerate(all_axes)}

        return {
            "name": name,
            "user": pack(u),
            "baseline": pack(r),
            "delta": pack(np.asarray(u) - np.asarray(r)),
        }

    views = {
        # 侧视：横轴前后、纵轴上下 —— 最能说明"引拍沉没沉、随挥送没送"
        "profile": _svg(grid[:, [1, 2]], ref_pts[:, [1, 2]],
                        user["contact"][[1, 2]], ref_anchor["contact"][[1, 2]])
        if "forward" in obs else None,
        # 正视：横轴左右、纵轴上下 —— 看击球点离身体中线的距离与随挥是否收过中线
        "frontal": _svg(grid[:, [0, 2]], ref_pts[:, [0, 2]],
                        user["contact"][[0, 2]], ref_anchor["contact"][[0, 2]])
        if "lateral" in obs else None,
    }

    anchors = [
        _anchor("引拍终点", user["back"], ref_anchor["back"]),
        _anchor("击球点", user["contact"], ref_anchor["contact"]),
        _anchor("随挥终点", user["follow"], ref_anchor["follow"]),
    ] if reliable else []

    return {
        "action": action,
        # 切分不可靠时不给分数：一个精确到小数的 1.0% 会被当成测量结果读，
        # 但它量的是"两板拼在一起"的轨迹，不是这一板。
        "match": round(match, 1) if reliable else None,
        "verdict": verdict if reliable else "挥拍起止判不清，本次不做轨迹评分",
        "rms": round(rms, 3) if reliable else None,
        "reliable": reliable,
        "depth_reliability": round(depth, 2),
        "axes": {name: (name in obs) for name in all_axes},
        "view": traj.get("view") or "",
        "view_note": view_note,
        "anchors": anchors,
        "views": views,
        "deviations": deviations,
    }
