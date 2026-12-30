"""运动学特征工程：从姿态序列中切出挥拍动作，并计算可解释的技术指标。

所有长度类指标都以“窗口内的肩宽中位数”归一化，速度则以“肩宽/秒”表示，
因此不同分辨率、不同机位、不同身高的视频可以直接横向比较。
"""

import numpy as np

from .geometry import (angle, angle_diff, derivative, fill_nan, line_angle,
                       smooth)
from .pose import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE,
                   R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

# 指标顺序即模型特征向量顺序，改动需重新训练模型
METRIC_KEYS = [
    "peak_wrist_speed",
    "swing_time",
    "tempo_ratio",
    "backswing_amplitude",
    "follow_through",
    "torso_twist_range",
    "hip_shoulder_separation",
    "knee_bend",
    "stance_width",
    "com_shift",
    "wrist_height_contact",
    "torso_lean",
    "path_efficiency",
]

METRIC_LABELS = {
    "peak_wrist_speed": "挥拍峰值速度",
    "swing_time": "挥拍时长",
    "tempo_ratio": "引拍挥拍节奏比",
    "backswing_amplitude": "引拍幅度",
    "follow_through": "随挥幅度",
    "torso_twist_range": "转体幅度",
    "hip_shoulder_separation": "髋肩分离角",
    "knee_bend": "屈膝角度",
    "stance_width": "站位宽度",
    "com_shift": "重心转移",
    "wrist_height_contact": "击球点高度",
    "torso_lean": "躯干前倾",
    "path_efficiency": "挥拍轨迹效率",
}

METRIC_UNITS = {
    "peak_wrist_speed": "身宽/秒",
    "swing_time": "秒",
    "tempo_ratio": "",
    "backswing_amplitude": "身宽",
    "follow_through": "身宽",
    "torso_twist_range": "°",
    "hip_shoulder_separation": "°",
    "knee_bend": "°",
    "stance_width": "身宽",
    "com_shift": "身宽",
    "wrist_height_contact": "身宽",
    "torso_lean": "°",
    "path_efficiency": "",
}

# 窗口时长上限，防止把整段对拉当成一次挥拍
MAX_BACKSWING = 0.65
MAX_FOLLOW = 0.55

# —— 用「速度谷底」而不是「速度阈值」定窗口边界 ——
# 一次挥拍在速度曲线上是「减速到接近静止 → 反向加速 → 减速到接近静止」，
# 引拍顶点与随挥终点就落在两侧的谷底上。旧做法是"低于峰值 18% 就停"，
# 连续对拉时前一段的随挥、下一段的引拍速度都在阈值之上，于是一路走到
# 时长上限，窗口跨了两板：实测 43% 的片段窗口 >0.8s，重心转移、引拍幅度、
# 随挥幅度全部被放大一倍。
MIN_PHASE = 0.06          # 谷点到击球点的最短距离，防止谷底贴着击球点
VALLEY_MAX_RATIO = 0.62   # 谷底要低于峰值的这个比例才算"真的停下来过"
VALLEY_RISE = 1.25        # 从谷底回升到这个倍数即认为已经离开谷底
# 回升要持续多久才确认。按时间而不是帧数定义：抽帧间隔在 stride=1 与
# stride=3 之间差三倍，用帧数会让同一段视频在两种设置下切出不同的窗口。
VALLEY_RISE_SECONDS = 0.06

# 解剖学尺度：两肩点距离约为「髋中点→肩中点」长度的 0.72 倍。
# 二维投影下的肩宽 = 真肩宽 × cos(偏航)，球员侧身时只剩三成，
# 拿它当尺子会把所有「身宽」单位的量按 1/cos 放大。
ANAT_SW_RATIO = 0.72

# 两遍分析里，第二遍只认距粗扫击球点这么近的候选（秒）
CONTACT_HINT_TOL = 0.35

# 肩线在画面里的长度至少要占躯干长度的这个比例，「左右」轴才算可观测。
# 人正面朝镜头时肩宽约为躯干长的 0.8；侧身到 70° 时只剩 0.27，
# 二维投影几乎全压在镜头纵深上，方向由噪声决定。
LATERAL_MIN_RATIO = 0.30
# 绝对下限（归一化到画面宽度），防止极小人像下比例判据被放大成假阳性
LATERAL_MIN_ABS = 0.012
# 窗口内可观测帧低于这个比例，就认为整个窗口的左右方向不可信。
# 取 0.80 而不是过半：击球那一两帧恰好侧身时，窗口其余帧再"看得见"也没用，
# 真正要读的击球点就在那一两帧上。
LATERAL_MIN_FRACTION = 0.80
# 手腕相对肩中点的左右距离不可能超过一条手臂（约 1.6 肩宽）。
# 超了说明这条轴已经不是在看左右，而是在读噪声，直接判为不可测。
LATERAL_MAX_ABS = 1.6


def _pts(frames, valid, index):
    """取某个关键点的 (x, y) 序列，无效帧插值补齐并平滑。"""
    p = frames[:, index, :2].astype(float).copy()
    p[~valid] = np.nan
    x = fill_nan(smooth(fill_nan(p[:, 0], 0.5), 5), 0.5)
    y = fill_nan(smooth(fill_nan(p[:, 1], 0.5), 5), 0.5)
    return np.stack([x, y], axis=1)


def _isotropic(seq):
    """把 x/y 换算到同一把尺子上（都以画面宽度为单位）。

    MediaPipe 的 x 按画面宽度归一化、y 按高度归一化。16:9 的画幅下，
    同样一段像素位移在 y 上算出来的数只有 x 的 0.56 倍——直接拿来做
    夹角和高度差会系统性失真：一个 90° 的直角会被算成约 135°，
    击球点高度会被放大 1.78 倍。后面所有几何量（角度、身宽、
    轨迹坐标）都建立在同一坐标系上，所以先在这一步抹平。
    """
    frames = np.asarray(seq["frames"], dtype=float).copy()
    width = float(seq.get("width") or 0.0)
    height = float(seq.get("height") or 0.0)
    if width > 1.0 and height > 1.0:
        frames[..., 1] *= float(np.clip(height / width, 0.2, 5.0))
    return frames


def _pts3(frames, valid, index):
    """取某个关键点的 (x, y, z) 序列（坐标已换算为等比例），缺失帧插值补齐。"""
    p = frames[:, index, :3].astype(float).copy()
    p[~valid] = np.nan
    out = np.empty_like(p)
    for axis in range(3):
        out[:, axis] = fill_nan(smooth(fill_nan(p[:, axis], 0.5), 5), 0.5)
    return out


def _unit(v, fallback):
    """逐行单位化；长度过短的行走兜底方向。"""
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    ok = norm[:, 0] > 1e-6
    safe = np.where(ok[:, None], v / np.maximum(norm, 1e-9),
                    np.asarray(fallback, dtype=float)[None, :])
    return safe, ok


def body_frame(sh_center, hip_center, l_sh, r_sh, nose, nose_ok):
    """逐帧构造「以身体为原点」的正交坐标系。

    三个轴：
        u（左右）  指向持拍手一侧（右肩方向）
        f（前后）  取鼻尖相对肩中点的方向在体轴垂直面内的投影，即"面朝方向"
        v（上下）  髋中点 → 肩中点，即躯干纵轴

    这样一来，站位在哪、身体朝哪、离镜头多远、个子多高，全部被消掉，
    剩下的就是"手腕相对身体走了怎样一条路线"。这是不同机位之间
    还能比较的前提。

    返回 (u, f, v, lateral_ok)。lateral_ok 是逐帧的布尔量，表示这一帧的
    左右轴在画面上到底看不看得见——球员侧身击球时肩线缩到十几像素，
    再拿它单位化出来的方向就是噪声，这时候左右分量必须标成不可测，
    而不是照常输出一个数。
    """
    v_raw = sh_center - hip_center
    # 「上下」只能是画面里的竖直方向：z 通道的尺度在肩髋之间并不一致
    # （实测同一帧肩中点 z=-0.077、髋中点 z=0，躯干长才 0.159），
    # 让它参与体轴，竖直分量会被深度项抵消掉一大截，
    # 于是同一帧的"击球点高度"指标说在肩下、轨迹锚点却说在肩上。
    v_raw = v_raw.copy()
    v_raw[:, 2] = 0.0
    torso = np.linalg.norm(v_raw, axis=1)
    v, _ = _unit(v_raw, (0.0, -1.0, 0.0))

    # 左右轴能不能用，看肩线在**画面里**还剩多长。这里必须用原始二维差，
    # 不能用去掉 v 分量之后的长度：v 一旦带 z，正交化会把深度差异搬进画面，
    # 把一个明明侧身 70° 的球员判成可测。
    u_image = np.linalg.norm((r_sh - l_sh)[:, :2], axis=1)
    lateral_ok = u_image >= np.maximum(LATERAL_MIN_ABS, LATERAL_MIN_RATIO * torso)

    u_raw = r_sh - l_sh
    u_raw = u_raw - np.sum(u_raw * v, axis=1, keepdims=True) * v
    horiz = np.tile(np.array([1.0, 0.0, 0.0]), (u_raw.shape[0], 1))
    horiz = horiz - np.sum(horiz * v, axis=1, keepdims=True) * v
    degenerate = np.linalg.norm(u_raw, axis=1) < 1e-6
    if degenerate.any():
        u_raw[degenerate] = horiz[degenerate]
    u, _ = _unit(u_raw, (1.0, 0.0, 0.0))

    f_raw = nose - sh_center
    f_raw = f_raw - np.sum(f_raw * v, axis=1, keepdims=True) * v
    f_raw = f_raw - np.sum(f_raw * u, axis=1, keepdims=True) * u
    fallback = np.cross(v, u)
    weak = (np.linalg.norm(f_raw, axis=1) < 1e-6) | (~np.asarray(nose_ok, dtype=bool))
    if weak.any():
        f_raw[weak] = fallback[weak]
    f, _ = _unit(f_raw, (0.0, 0.0, 1.0))
    return u, f, v, lateral_ok


def build_series(seq):
    """把姿态序列转换成逐帧运动学时间序列（长度单位：等比例归一化坐标）。"""
    frames = _isotropic(seq)
    valid = np.asarray(seq["valid"], dtype=bool)
    times = np.asarray(seq["times"], dtype=float)
    dt = float(np.median(np.diff(times))) if times.size > 1 else 1.0 / max(seq["fps"], 1.0)
    dt = max(dt, 1e-3)

    def pt(idx):
        return _pts(frames, valid, idx)

    l_sh, r_sh = pt(L_SHOULDER), pt(R_SHOULDER)
    l_hip, r_hip = pt(L_HIP), pt(R_HIP)
    l_el, r_el = pt(L_ELBOW), pt(R_ELBOW)
    l_wr, r_wr = pt(L_WRIST), pt(R_WRIST)
    l_kn, r_kn = pt(L_KNEE), pt(R_KNEE)
    l_an, r_an = pt(L_ANKLE), pt(R_ANKLE)

    shoulder_width = np.linalg.norm(r_sh - l_sh, axis=1)
    positive = shoulder_width[shoulder_width > 1e-4]
    base_sw = float(np.median(positive)) if positive.size else 0.12
    base_sw = max(base_sw, 1e-3)

    # 持拍手 = 平均速度更大的一侧
    v_l = np.linalg.norm(derivative(l_wr, dt), axis=1)
    v_r = np.linalg.norm(derivative(r_wr, dt), axis=1)
    dominant = "right" if np.nanmean(v_r) >= np.nanmean(v_l) else "left"
    wrist = r_wr if dominant == "right" else l_wr
    elbow = r_el if dominant == "right" else l_el
    shoulder = r_sh if dominant == "right" else l_sh

    wrist_speed = smooth(np.linalg.norm(derivative(wrist, dt), axis=1), 5)
    # 被主体筛选掉的帧不允许参与挥拍检测（插值会伪造出速度峰）
    wrist_speed = np.where(valid, wrist_speed, 0.0)

    sh_angle = np.array([line_angle(a, b) for a, b in zip(l_sh, r_sh)])
    hip_angle = np.array([line_angle(a, b) for a, b in zip(l_hip, r_hip)])
    torsion = smooth(np.array([angle_diff(a, b) for a, b in zip(sh_angle, hip_angle)]), 7)

    sh_c = (l_sh + r_sh) / 2.0
    hip_c = (l_hip + r_hip) / 2.0
    com = (l_sh + r_sh + l_hip + r_hip) / 4.0

    knee = smooth(np.array([(angle(h1, k1, a1) + angle(h2, k2, a2)) / 2.0
                            for h1, k1, a1, h2, k2, a2
                            in zip(l_hip, l_kn, l_an, r_hip, r_kn, r_an)]), 7)
    elbow_angle = smooth(np.array([angle(s, e, w) for s, e, w in zip(shoulder, elbow, wrist)]), 5)

    stance = smooth(np.linalg.norm(l_an - r_an, axis=1), 9)
    torso_vec = sh_c - hip_c
    lean = smooth(np.abs(90.0 - np.array([line_angle((0, 0), v) for v in torso_vec])), 9)

    # —— 身体坐标系下的持拍手腕轨迹 ——
    # 这一步是「轨迹空间对比」的基础：把手腕位置换算成
    # （左右、前后、上下）三个身体相对分量，并用肩宽归一化。
    l_sh3, r_sh3 = _pts3(frames, valid, L_SHOULDER), _pts3(frames, valid, R_SHOULDER)
    l_hip3, r_hip3 = _pts3(frames, valid, L_HIP), _pts3(frames, valid, R_HIP)
    nose3 = _pts3(frames, valid, NOSE)
    wrist3 = _pts3(frames, valid, R_WRIST if dominant == "right" else L_WRIST)
    nose_ok = (frames[:, NOSE, 3] > 0.3) & valid
    sh_c3 = (l_sh3 + r_sh3) / 2.0
    hip_c3 = (l_hip3 + r_hip3) / 2.0

    u_ax, f_ax, v_ax, lateral_ok = body_frame(sh_c3, hip_c3, l_sh3, r_sh3, nose3, nose_ok)
    if dominant == "left":
        # 统一成"持拍手一侧为正"，左手选手与右手选手的轨迹才能放在一起比
        u_ax = -u_ax
    rel = wrist3 - sh_c3
    wrist_local = np.stack([
        np.sum(rel * u_ax, axis=1) / base_sw,   # 左右：+ 为持拍手一侧
        np.sum(rel * f_ax, axis=1) / base_sw,   # 前后：+ 为身体面朝方向
        np.sum(rel * v_ax, axis=1) / base_sw,   # 上下：+ 为肩以上
    ], axis=1)
    wrist_local = smooth(wrist_local, 3)

    # z 通道是否真的带信息：手机竖拍/正面机位时，前后方向几乎只靠 z 表达
    z_rel = wrist3[:, 2] - sh_c3[:, 2]

    occ = seq.get("occlusion")
    occ_series = None
    if occ is not None:
        # 各部位逐帧可信度随序列一起携带，aggregate 里按动作窗口统计覆盖率
        occ_series = {
            "legs": np.asarray(occ["legs_ok"], dtype=bool),
            "torso": np.asarray(occ["torso_ok"], dtype=bool),
            "wrist": np.asarray(occ["arm_ok"][dominant], dtype=bool),
        }

    return {
        "times": times,
        "dt": dt,
        "fps": seq["fps"],
        "base_sw": base_sw,
        "shoulder_width": shoulder_width,
        "dominant": dominant,
        "valid": valid,
        "occlusion": occ_series,
        "wrist": wrist,
        "wrist_speed": wrist_speed,
        "sh_center": sh_c,
        "hip_center": hip_c,
        # 躯干长：偏航几乎不影响它，是身宽尺度的保底参照（见 _window_scale）
        "torso": np.linalg.norm(torso_vec, axis=1),
        "torsion": torsion,
        "com": com,
        "elbow_angle": elbow_angle,
        "knee": knee,
        "stance": stance,
        "lean": lean,
        "wrist_local": wrist_local,
        "forward_axis": f_ax,
        "lateral_ok": lateral_ok,
        "nose_ok": nose_ok,
        "z_rel": z_rel,
    }


def detect_swings(series, min_gap=0.40, max_candidates=8):
    """基于持拍手腕速度检测挥拍，返回按峰值速度降序的候选索引。"""
    speed = fill_nan(np.asarray(series["wrist_speed"], dtype=float), 0.0)
    times = np.asarray(series["times"], dtype=float)
    if speed.size < 5:
        return []

    peak = float(np.max(speed))
    if peak <= 1e-6:
        return []

    valid = np.asarray(series["valid"], dtype=bool)
    reference = speed[valid] if valid.any() else speed
    thr = max(float(np.mean(reference) + 0.55 * np.std(reference)), 0.40 * peak)
    candidates = [i for i in range(1, speed.size - 1)
                  if speed[i] >= thr and speed[i] >= speed[i - 1] and speed[i] >= speed[i + 1]]
    candidates.sort(key=lambda i: speed[i], reverse=True)

    picked = []
    for idx in candidates:
        if all(abs(times[idx] - times[j]) >= min_gap for j in picked):
            picked.append(idx)
        if len(picked) >= max_candidates:
            break
    return picked


def _walk_threshold(speed, start, step, max_len, ratio):
    """旧判据：沿 step 方向走到速度低于峰值的 ratio 倍为止（带上限）。"""
    peak = max(float(speed[start]), 1e-6)
    i = start
    limit = start + step * max_len
    while i != limit and 0 <= i + step < speed.size:
        i += step
        if speed[i] <= ratio * peak:
            break
    return i


def _walk_valley(speed, start, step, max_len, min_len, rise_frames=2):
    """从 start 沿 step 方向走到速度曲线上第一个真正的谷底。

    边走边记最低点；一旦离开谷底且连续几帧回升，就说明谷底已经在身后，
    回退到记录到的最低点。比起阈值判据，它不会被"前一段随挥也很快"
    带跑——谷底是速度曲线的形状，不是绝对数值。

    第三个返回值 confirmed 表示**确实观察到了回升**。速度在搜索范围内
    一路单调下降时，返回的最低点只是"最老的那一帧"，不是谷底；
    这种结果必须作废，否则窗口反而被拉到上限（实测有片段从 0.20s 变成 0.68s）。
    """
    i = start
    best_i, best_v = start, float(speed[start])
    floor = 0.01 * max(float(speed[start]), 1e-6)
    rising = 0
    limit = start + step * max_len
    while i != limit:
        i += step
        if i < 0 or i >= speed.size:
            break
        v = float(speed[i])
        if v < best_v - 1e-9:
            best_v, best_i, rising = v, i, 0
            continue
        if abs(i - best_i) >= min_len and v > best_v * VALLEY_RISE + floor:
            rising += 1
            if rising >= rise_frames:
                return best_i, best_v, True
    return best_i, best_v, False


def _phase_bounds(series, contact):
    """以速度峰值为击球点，两侧各回溯到一个速度谷底（带时长上限兜底）。"""
    speed = fill_nan(np.asarray(series["wrist_speed"], dtype=float), 0.0)
    dt = series["dt"]
    peak = max(float(speed[contact]), 1e-6)

    max_back = max(1, min(int(round(MAX_BACKSWING / dt)), int(round(0.9 / dt))))
    max_fwd = max(1, min(int(round(MAX_FOLLOW / dt)), int(round(0.9 / dt))))
    min_len = max(1, int(round(MIN_PHASE / dt)))
    rise_frames = max(1, int(round(VALLEY_RISE_SECONDS / dt)))

    back, back_v, back_ok = _walk_valley(speed, contact, -1, max_back, min_len, rise_frames)
    follow, follow_v, follow_ok = _walk_valley(speed, contact, +1, max_fwd, min_len, rise_frames)

    # 找不到谷底（一路单调下降 / 谷底不够低：这段是连贯挥动、中途没有停顿）
    # 说明谷底位置不可信，退回阈值法。
    if not back_ok or back_v > VALLEY_MAX_RATIO * peak:
        back = _walk_threshold(speed, contact, -1, max_back, 0.18)
    if not follow_ok or follow_v > VALLEY_MAX_RATIO * peak:
        follow = _walk_threshold(speed, contact, +1, max_fwd, 0.22)

    if contact - back < 2:
        back = max(0, contact - 3)
    if follow - contact < 2:
        follow = min(speed.size - 1, contact + 3)
    return int(back), int(contact), int(follow)


def _window_scale(series, sl):
    """窗口内的身体尺度：一「身宽」在这段画面里究竟是多少。

    二维投影下的肩宽 = 真肩宽 × cos(偏航)。球员侧身击球时投影只剩三成，
    若直接拿它归一化，所有长度类指标会按 1/cos 放大——实测同一段视频里
    肩宽/躯干是 0.43，解剖比例是 0.72，差 1.7 倍。两个下界取大者：

    1) 窗口内肩宽的 p90 —— 球员转到最正面那一刻的投影，最接近真值；
    2) 0.72 × 窗口内躯干长 —— 躯干近似竖直，几乎不受偏航影响，保底。

    同时返回尺度稳定性（p90/p10），供质量门判断这一板是不是遇到了跟拍变焦。
    """
    sw = np.asarray(series["shoulder_width"], dtype=float)[sl]
    sw = sw[np.isfinite(sw) & (sw > 1e-4)]
    torso = np.asarray(series["torso"], dtype=float)[sl]
    torso = torso[np.isfinite(torso) & (torso > 1e-4)]
    if sw.size < 3:
        return series["base_sw"], 1.0

    p90 = float(np.percentile(sw, 90))
    anatomical = ANAT_SW_RATIO * float(np.median(torso)) if torso.size >= 3 else 0.0
    unit = max(p90, anatomical, 1e-3)

    # 尺度稳定性用来识别跟拍变焦/切镜，必须用**不随转体变化**的量。
    # 早先拿肩宽比（p90/p10），可挥拍本来就在转体：59 段实测中位数 1.95、
    # 68% 超过门槛，等于把"正常挥拍"全判成"镜头跳变"，轨迹层因此大面积降级。
    # 躯干长几乎只受景别影响，同一批数据中位数 1.18，才是这里该看的量。
    if torso.size >= 3:
        spread = float(np.percentile(torso, 90) / max(float(np.percentile(torso, 10)), 1e-6))
    else:
        spread = p90 / max(float(np.percentile(sw, 10)), 1e-6)
    return unit, spread


def aggregate(series, window):
    """在挥拍窗口内计算全部技术指标（长度以窗口肩宽归一）。"""
    back, contact, follow = window["back"], window["contact"], window["follow"]
    sl = slice(back, follow + 1)

    sw, spread = _window_scale(series, sl)
    times = np.asarray(series["times"], dtype=float)[sl]
    speed_unit = np.asarray(series["wrist_speed"], dtype=float)[sl] / sw

    torsion = np.asarray(series["torsion"], dtype=float)[sl]
    knee = np.asarray(series["knee"], dtype=float)[sl]
    lean = np.asarray(series["lean"], dtype=float)[sl]
    com = np.asarray(series["com"], dtype=float)[sl]
    stance = np.asarray(series["stance"], dtype=float)[sl] / sw
    wrist = np.asarray(series["wrist"], dtype=float)[sl]
    sh_c = np.asarray(series["sh_center"], dtype=float)[sl]

    # 尺度跳变帧（跟拍切换/遮挡）在统计时剔除。判据必须用**躯干长**：
    # 肩宽在挥拍中会随转体成倍变化，那是动作本身，不是镜头问题——
    # 早先按肩宽判，一板球里只有 23% 的帧被当成"正常"，速度分位数全被污染。
    # 参照取窗口内中位数、不是归一化单位：单位是 p90，拿它当参照会把
    # "最正面"的几帧当成唯一正常帧（恰好也是手腕最慢的时刻）。
    torso_series = np.asarray(series["torso"], dtype=float)[sl]
    finite = torso_series[np.isfinite(torso_series) & (torso_series > 1e-4)]
    ref_scale = float(np.median(finite)) if finite.size else sw
    keep = np.ones_like(speed_unit, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = torso_series / max(ref_scale, 1e-6)
    keep = np.isfinite(ratio) & (np.abs(ratio - 1.0) <= 0.30)
    if keep.sum() < 4:
        keep = np.ones_like(speed_unit, dtype=bool)

    i_back = 0
    i_contact = max(0, min(contact - back, times.size - 1))
    i_follow = times.size - 1

    wrist_rel = (wrist - sh_c) / sw
    pull = wrist_rel[i_back] - wrist_rel[i_contact]
    push = wrist_rel[i_follow] - wrist_rel[i_contact]

    path = wrist_rel
    if path.shape[0] >= 3:
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        straight = float(np.linalg.norm(path[-1] - path[0]))
        eff = float(np.clip(straight / seg, 0.0, 1.0)) if seg > 1e-6 else 0.0
    else:
        eff = 0.0

    back_time = max(float(times[i_contact] - times[i_back]), 1e-3)
    forward_time = max(float(times[i_follow] - times[i_contact]), 1e-3)

    metrics = {
        "peak_wrist_speed": float(np.percentile(speed_unit[keep], 95)),
        "swing_time": float(times[i_follow] - times[i_back]),
        "tempo_ratio": float(back_time / forward_time),
        "backswing_amplitude": float(np.clip(np.linalg.norm(pull), 0.0, 3.0)),
        "follow_through": float(np.clip(np.linalg.norm(push), 0.0, 3.0)),
        "torso_twist_range": float(np.max(torsion) - np.min(torsion)),
        "hip_shoulder_separation": float(np.max(np.abs(torsion))),
        "knee_bend": float(np.mean(knee)),
        "stance_width": float(np.median(stance)),
        "com_shift": float((np.percentile(com[:, 0], 95) - np.percentile(com[:, 0], 5)) / sw),
        "wrist_height_contact": float(-wrist_rel[i_contact][1]),
        "torso_lean": float(np.mean(lean)),
        "path_efficiency": eff,
    }

    quality = {
        "scale_stability": round(float(spread), 3),
        "valid_ratio": round(float(np.mean(np.asarray(series["valid"])[sl])), 3),
        "speed_prominence": round(float(np.percentile(speed_unit[keep], 95)
                                        / max(float(np.median(speed_unit[keep])), 1e-6)), 3),
        "kept_ratio": round(float(keep.mean()), 3),
        "window_seconds": round(float(times[-1] - times[0]), 3),
    }
    occ_series = series.get("occlusion")
    if occ_series:
        v = np.asarray(series["valid"], dtype=bool)[sl]
        denom = max(int(v.sum()), 1)
        coverage = {}
        for part in ("legs", "torso", "wrist"):
            arr = np.asarray(occ_series[part], dtype=bool)[sl]
            coverage[part] = round(float((arr & v).sum()) / denom, 3)
        quality["coverage"] = coverage
    return metrics, quality


def summarize_phases(series, window):
    """把一次挥拍拆成 准备 / 引拍 / 挥拍击球 / 随挥。

    「击球」段的长度取随挥段的 1/3（上限 0.16s）：窗口改按速度谷底切之后，
    随挥段可能只有 0.1s，固定 0.16s 会把整段随挥吃掉，四段变三段。
    """
    times = np.asarray(series["times"], dtype=float)
    back, contact, follow = window["back"], window["contact"], window["follow"]
    dt = series["dt"]
    ready = max(0, back - int(round(0.35 / dt)))
    forward = max(follow - contact, 1)
    strike = int(round(min(forward / 3.0, 0.16 / dt)))
    strike_end = min(follow, contact + max(1, strike))
    phases = [
        {"name": "准备", "start": float(times[ready]), "end": float(times[back])},
        {"name": "引拍", "start": float(times[back]), "end": float(times[contact])},
        {"name": "击球", "start": float(times[contact]), "end": float(times[strike_end])},
        {"name": "随挥", "start": float(times[strike_end]), "end": float(times[follow])},
    ]
    return [p for p in phases if p["end"] > p["start"]]


def downsample(y, max_points=140):
    y = np.asarray(y, dtype=float)
    if y.size <= max_points:
        return [round(float(v), 4) for v in y]
    idx = np.linspace(0, y.size - 1, max_points).astype(int)
    return [round(float(v), 4) for v in y[idx]]


def _passes_quality(quality):
    """挑窗口时的质量门槛：尺度稳定、速度峰明显、窗口不过长。"""
    return (quality["scale_stability"] <= 1.45
            and quality["speed_prominence"] >= 1.6
            and quality.get("valid_ratio", 1.0) >= 0.45
            and 0.18 <= quality["window_seconds"] <= 1.10)


def extract(seq, contact_hint=None):
    """完整特征提取：分段 + 指标 + 图表数据。

    contact_hint 给定时（单位秒），只在它附近挑候选挥拍。两遍分析的第二遍
    只重取击球点前后一两秒，那一段里可能还含着相邻的板，靠它把窗口钉在
    粗扫时选中的那一板上，避免第二遍"换了另一板"来报。
    """
    series = build_series(seq)
    candidates = detect_swings(series)
    valid = np.asarray(seq["valid"], dtype=bool)
    detection_rate = float(valid.sum()) / max(valid.size, 1)

    if candidates and contact_hint is not None:
        times = np.asarray(series["times"], dtype=float)
        near = [i for i in candidates
                if abs(float(times[i]) - float(contact_hint)) <= CONTACT_HINT_TOL]
        candidates = near or [min(candidates,
                                  key=lambda i: abs(float(times[i]) - float(contact_hint)))]

    if not candidates:
        return {
            "ok": False,
            "reason": "未检测到明显的挥拍动作。请拍摄包含完整挥拍过程的短视频（3-10 秒、全身入镜、机位固定）",
            "detection_rate": detection_rate,
            "dominant": series["dominant"],
            "series": None,
            "metrics": {},
            "phases": [],
            "window": None,
        }

    best = None
    for idx in candidates:
        window = dict(zip(("back", "contact", "follow"), _phase_bounds(series, idx)))
        metrics, quality = aggregate(series, window)
        cand = {"window": window, "metrics": metrics, "quality": quality,
                "contact": idx, "ok": _passes_quality(quality)}
        if best is None:
            best = cand
        if cand["ok"]:
            best = cand
            break

    return _swing_payload(seq, series, best["window"], best["metrics"],
                          best["quality"], detection_rate, len(candidates),
                          bool(best["ok"]))


def _swing_payload(seq, series, window, metrics, quality, detection_rate,
                   swings_detected, quality_ok):
    """由单个挥拍窗口组装一份完整特征字典（extract 与 extract_swings 共用）。"""
    back, contact, follow = window["back"], window["contact"], window["follow"]
    t = np.asarray(series["times"], dtype=float)
    lo = max(0, back - int(round(0.35 / series["dt"])))
    hi = min(t.size - 1, follow + int(round(0.30 / series["dt"])))
    seg = slice(lo, hi + 1)
    sw, _ = _window_scale(series, slice(back, follow + 1))

    wrist = np.asarray(series["wrist"], dtype=float)
    frame_indices = seq.get("frame_indices")

    # 轨迹坐标系的数据质量：前后方向是"看得见"还是"只能靠 z 推"，
    # 直接决定前后轴上的偏差能不能信。
    sl = slice(back, follow + 1)
    track = np.asarray(series["wrist_local"], dtype=float)[sl] * (series["base_sw"] / sw)
    f_axis = np.asarray(series["forward_axis"], dtype=float)[sl]
    planar = float(np.mean(np.linalg.norm(f_axis[:, :2], axis=1)))
    z_span = float(np.std(np.asarray(series["z_rel"], dtype=float)[sl])) / max(sw, 1e-6)
    z_score = float(np.clip(z_span / 0.30, 0.0, 1.0))
    nose_frac = float(np.mean(np.asarray(series["nose_ok"], dtype=bool)[sl]))
    depth = float(np.clip(0.95 * (planar + (1.0 - planar) * z_score)
                          * (0.55 + 0.45 * nose_frac), 0.0, 1.0))

    # 三个方向各自能不能从这段画面上读出来。
    # 机位决定了哪一维是"看不见"的：侧视时左右落在镜头纵深上，
    # 正面时前后才是靠 z 推出来的。看不见的那一维不能参与吻合度，
    # 也不该在报告里给出一条像模像样的偏差。
    lateral_frac = float(np.mean(
        np.asarray(series.get("lateral_ok", np.ones(track.shape[0], bool)), dtype=bool)[sl]))
    lateral_span = float(np.max(np.abs(track[:, 0]))) if track.size else 0.0
    axes = {
        "lateral": bool(lateral_frac >= LATERAL_MIN_FRACTION and lateral_span <= LATERAL_MAX_ABS),
        "forward": bool(planar >= 0.45 or z_score >= 0.55),
        "vertical": True,
    }

    trajectory = {
        "points": [[round(float(v), 3) for v in p] for p in track],
        "contact_u": round(float(contact - back) / max(follow - back, 1), 3),
        "depth": round(depth, 3),
        "planar": round(planar, 3),
        "view": ("侧视机位" if planar >= 0.78 else
                 ("正面机位" if planar <= 0.35 else "斜侧机位")),
        "axes": axes,
        "lateral_fraction": round(lateral_frac, 2),
        "frames": int(track.shape[0]),
    }

    return {
        "ok": True,
        "quality_ok": bool(quality_ok),
        "detection_rate": detection_rate,
        "dominant": series["dominant"],
        "metrics": metrics,
        "quality": quality,
        "phases": summarize_phases(series, window),
        "window": {
            "back": int(back), "contact": int(contact), "follow": int(follow),
            "t_back": float(t[back]), "t_contact": float(t[contact]), "t_follow": float(t[follow]),
        },
        "swings_detected": int(swings_detected),
        "series": {
            "t": downsample(t[seg] - t[lo]),
            "speed": downsample(np.asarray(series["wrist_speed"])[seg] / sw),
            "torsion": downsample(np.asarray(series["torsion"])[seg]),
            "com_x": downsample((np.asarray(series["com"])[seg][:, 0]
                                 - np.mean(np.asarray(series["com"])[seg][:, 0])) * 100),
            "knee": downsample(np.asarray(series["knee"])[seg]),
            "contact_t": round(float(t[contact] - t[lo]), 3),
            "trajectory": trajectory,
            "wrist_track": [
                [round(float(p[0]), 4), round(float(p[1]), 4)]
                for p in wrist[seg][:: max(1, (hi - lo) // 90 or 1)]
            ],
        },
        "frame_window": {
            "back": int(frame_indices[back]) if frame_indices is not None else back,
            "contact": int(frame_indices[contact]) if frame_indices is not None else contact,
            "follow": int(frame_indices[follow]) if frame_indices is not None else follow,
        },
    }


def extract_swings(seq, max_swings=8, min_gap=0.40, max_overlap=0.35):
    """按动作切分整段视频：每个挥拍峰生成一份与 extract 同构的特征字典。

    与 extract 的差别只有两点：不再只留最强的一板，而是把整段视频里每个
    质量合格的挥拍都单独算一遍（时间升序）；相邻两板若窗口重叠过半，
    只保留峰值更强的那一板，避免同一板球被拆成两次。

    返回 (swings, detection_rate)。swings 里每条都带有 quality_ok 标记，
    没有合格动作时调用方可以决定是否降级使用。
    """
    series = build_series(seq)
    candidates = detect_swings(series, min_gap=min_gap,
                               max_candidates=max(int(max_swings) * 2, 8))
    valid = np.asarray(seq["valid"], dtype=bool)
    detection_rate = float(valid.sum()) / max(valid.size, 1)
    if not candidates:
        return [], detection_rate

    times = np.asarray(series["times"], dtype=float)
    speed = np.asarray(series["wrist_speed"], dtype=float)
    picked = []
    for idx in candidates:
        window = dict(zip(("back", "contact", "follow"), _phase_bounds(series, idx)))
        back, contact, follow = window["back"], window["contact"], window["follow"]
        if follow - back < 4:
            continue
        overlap = False
        for (b2, f2, _idx2) in picked:
            inter = max(0, min(follow, f2) - max(back, b2))
            denom = max(1, min(follow - back, f2 - b2))
            if inter / float(denom) > max_overlap:
                overlap = True
                break
        if overlap:
            continue
        picked.append((back, follow, idx))

    if not picked:
        return [], detection_rate

    # 取峰值最强的若干板，再按时间排序
    picked.sort(key=lambda it: float(speed[it[2]]), reverse=True)
    picked = picked[:max(1, int(max_swings))]
    picked.sort(key=lambda it: float(times[it[2]]))

    swings = []
    for (back, follow, idx) in picked:
        window = dict(zip(("back", "contact", "follow"), (back, idx, follow)))
        metrics, quality = aggregate(series, window)
        out = _swing_payload(seq, series, window, metrics, quality,
                             detection_rate, len(picked), bool(_passes_quality(quality)))
        out["peak"] = float(speed[idx])
        swings.append(out)
    return swings, detection_rate


def extract_samples(seq, max_overlap=0.55, max_swings=24):
    """逐板提取样本：一段视频里的每一板都算一个独立观测。

    `extract()` 只留最强的一板，那是给用户出报告用的。
    但校准标准时，"同一动作连着打 10 板"的离散程度本身就是信息——
    散得开说明这个人还没定型，散得紧说明动作已稳定。所以这里把每个
    候选峰都算一遍，只丢掉质量不合格的、以及与已收窗口重叠过半的重复触发。

    返回 (samples, detection_rate)。
    """
    series = build_series(seq)
    candidates = detect_swings(series, max_candidates=max_swings)
    valid = np.asarray(seq["valid"], dtype=bool)
    detection_rate = float(valid.sum()) / max(valid.size, 1)
    if not candidates:
        return [], detection_rate

    times = np.asarray(series["times"], dtype=float)
    speed = np.asarray(series["wrist_speed"], dtype=float)
    local = np.asarray(series["wrist_local"], dtype=float)

    samples, taken = [], []
    for idx in candidates:
        window = dict(zip(("back", "contact", "follow"), _phase_bounds(series, idx)))
        back, contact, follow = window["back"], window["contact"], window["follow"]
        if follow - back < 4:
            continue
        if any(max(0, min(follow, f2) - max(back, b2)) / max(1, min(follow - back, f2 - b2)) > max_overlap
               for b2, f2 in taken):
            continue

        metrics, quality = aggregate(series, window)
        if not _passes_quality(quality):
            continue

        sw, _ = _window_scale(series, slice(back, follow + 1))
        track = local[back:follow + 1] * (series["base_sw"] / max(sw, 1e-6))
        i_contact = max(0, min(contact - back, track.shape[0] - 1))

        samples.append({
            "metrics": metrics,
            "quality": quality,
            "back_time": float(times[contact] - times[back]),
            "follow_time": float(times[follow] - times[contact]),
            "peak": float(speed[contact]) / max(sw, 1e-6),
            "contact_u": float(contact - back) / max(follow - back, 1),
            "anchors": [track[0].tolist(), track[i_contact].tolist(), track[-1].tolist()],
            "detection_rate": detection_rate,
        })
        taken.append((back, follow))
    return samples, detection_rate
