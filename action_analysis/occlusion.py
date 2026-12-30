"""遮挡感知与被遮挡肢体的时序补全。

背景：MediaPipe 对人体被球台/家具挡住的部位仍会给出坐标（而且 visibility
不一定低——实测球台挡住的后腿 visibility 仍有 0.85），直接拿来做膝角、
站距、重心等指标，会把「模型猜的位置」当成「测到的位置」。

本模块做三件事：

1. ``assess(seq)``：逐帧判断各肢体链可不可信。判据不止看 visibility，
   还看几何自洽——左右腿骨长应基本对称、单腿骨长不应明显缩水、
   两脚不应叠在一起（站距塌缩就是后腿被挡后贴到前腿上的典型特征）。
2. ``repair(seq)``：把不可信的关节用同一段视频里可信帧的姿态补全。
   补全保留锚点帧的骨长与关节角，只按当前髋/肩位置做刚体平移，
   所以补出来的腿不会拉长缩短；同时输出 `estimated` 掩码，
   供绘图区分为虚线「推断」，也供评分层决定这些部位不参与打分。
3. ``unavailable_metrics(coverage)`` / ``window_coverage()``：按动作窗口
   内各部位可信帧占比，给出哪些指标应当标为「遮挡未测」，而不是给一个假数。
"""

import numpy as np

from . import features
from .pose import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE,
                   R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

# —— 可信度判据 ——
VIS_MIN = 0.45             # 关键点可见度下限
THIGH_LO, THIGH_HI = 0.70, 1.40   # 大腿长 / 参考骨长
SHANK_LO, SHANK_HI = 0.62, 1.40   # 小腿长 / 参考骨长
SYM_THIGH_MIN = 0.85       # 左右大腿骨长比（短/长）
SYM_SHANK_MIN = 0.80       # 左右小腿骨长比
STANCE_MIN_RATIO = 0.55    # 站距 / 参考站距，低于此值视为两脚叠在一起
KNEE_MIN, KNEE_MAX = 45.0, 180.0
TORSO_MIN_RATIO = 0.50     # 躯干长 / 参考躯干长

# 动作窗口内该部位可信帧低于这个比例，相关指标标为「遮挡未测」
COVERAGE_MIN = 0.60
# 可信帧介于 [COVERAGE_MIN, COVERAGE_EDGE] 时照常计分，但标注为估算
COVERAGE_EDGE = 0.85

# 指标依赖的身体部位
PART_OF_METRIC = {
    "knee_bend": "legs",
    "stance_width": "legs",
    "com_shift": "torso",
    "torso_lean": "torso",
    "hip_shoulder_separation": "torso",
    "torso_twist_range": "torso",
    "peak_wrist_speed": "wrist",
    "backswing_amplitude": "wrist",
    "follow_through": "wrist",
    "wrist_height_contact": "wrist",
    "path_efficiency": "wrist",
}
PART_LABEL = {"legs": "下肢", "torso": "躯干与髋", "wrist": "持拍手腕"}

# 左侧上肢关节（肘、腕、手）与右侧
_LEFT_ARM = [L_ELBOW, L_WRIST, 17, 19, 21]
_RIGHT_ARM = [R_ELBOW, R_WRIST, 18, 20, 22]


def _vangle(a, b, c):
    """逐帧向量夹角（a-b-c），输入 [T,2]。"""
    u = np.asarray(a, float) - np.asarray(b, float)
    v = np.asarray(c, float) - np.asarray(b, float)
    nu = np.linalg.norm(u, axis=1)
    nv = np.linalg.norm(v, axis=1)
    cos = np.sum(u * v, axis=1) / np.maximum(nu * nv, 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _pct(arr, mask, q, fallback=0.0):
    """在 mask 内的有效值上取分位数。"""
    vals = np.asarray(arr, float)[mask]
    vals = vals[np.isfinite(vals) & (vals > 1e-5)]
    if vals.size == 0:
        return float(fallback)
    return float(np.percentile(vals, q))


def assess(seq):
    """逐帧评估各肢体链的可信度。返回 occ 字典（不修改 seq）。"""
    frames = np.asarray(seq["frames"], dtype=float)
    valid = np.asarray(seq["valid"], dtype=bool)
    n = frames.shape[0]
    iso = features._isotropic(seq)
    vis = frames[:, :, 3].astype(float)

    def seg(a, b):
        return np.linalg.norm(iso[:, a, :2] - iso[:, b, :2], axis=1)

    thL, thR = seg(L_HIP, L_KNEE), seg(R_HIP, R_KNEE)
    shL, shR = seg(L_KNEE, L_ANKLE), seg(R_KNEE, R_ANKLE)
    stance = seg(L_ANKLE, R_ANKLE)
    shc = (iso[:, L_SHOULDER, :2] + iso[:, R_SHOULDER, :2]) / 2.0
    hipc = (iso[:, L_HIP, :2] + iso[:, R_HIP, :2]) / 2.0
    torso = np.linalg.norm(shc - hipc, axis=1)

    torso_ref = _pct(torso, valid, 50)
    # 参考骨长只从「左右腿长得像同一双腿」的帧里取：被挡住后腿撑长/缩短的帧
    # 自身就不自洽，混进分位数会把参考值本身带偏（实测右腿被挡住后贴到左腿，
    # 直接把 p85「大腿长」从 0.09 拉到 0.16）。
    rough = valid & (np.minimum(thL, thR) / np.maximum(np.maximum(thL, thR), 1e-6) >= 0.75) \
        & (np.minimum(shL, shR) / np.maximum(np.maximum(shL, shR), 1e-6) >= 0.70)
    if int(rough.sum()) >= 5:
        ref_thigh = _pct((thL + thR) / 2.0, rough, 60)
        ref_shank = _pct((shL + shR) / 2.0, rough, 60)
    else:
        ref_thigh = max(_pct(thL, valid, 85), _pct(thR, valid, 85))
        ref_shank = max(_pct(shL, valid, 85), _pct(shR, valid, 85))
    if ref_thigh <= 1e-4:
        ref_thigh = 0.90 * torso_ref
    if ref_shank <= 1e-4:
        ref_shank = 0.90 * torso_ref
    ref_thigh = max(ref_thigh, 1e-4)
    ref_shank = max(ref_shank, 1e-4)
    torso_ref = max(torso_ref, 0.5 * max(ref_thigh, ref_shank, 1e-4))

    def ratio_ok(arr, ref, lo, hi):
        r = arr / max(ref, 1e-6)
        return (r >= lo) & (r <= hi)

    kneeL = _vangle(iso[:, L_HIP, :2], iso[:, L_KNEE, :2], iso[:, L_ANKLE, :2])
    kneeR = _vangle(iso[:, R_HIP, :2], iso[:, R_KNEE, :2], iso[:, R_ANKLE, :2])

    v_legL = np.minimum.reduce([vis[:, L_HIP], vis[:, L_KNEE], vis[:, L_ANKLE]])
    v_legR = np.minimum.reduce([vis[:, R_HIP], vis[:, R_KNEE], vis[:, R_ANKLE]])

    legL_self = (valid & (v_legL >= VIS_MIN)
                 & ratio_ok(thL, ref_thigh, THIGH_LO, THIGH_HI)
                 & ratio_ok(shL, ref_shank, SHANK_LO, SHANK_HI)
                 & (kneeL >= KNEE_MIN) & (kneeL <= KNEE_MAX))
    legR_self = (valid & (v_legR >= VIS_MIN)
                 & ratio_ok(thR, ref_thigh, THIGH_LO, THIGH_HI)
                 & ratio_ok(shR, ref_shank, SHANK_LO, SHANK_HI)
                 & (kneeR >= KNEE_MIN) & (kneeR <= KNEE_MAX))

    sym_th = np.minimum(thL, thR) / np.maximum(np.maximum(thL, thR), 1e-6)
    sym_sh = np.minimum(shL, shR) / np.maximum(np.maximum(shL, shR), 1e-6)
    core_leg = (valid & legL_self & legR_self
                & (sym_th >= SYM_THIGH_MIN) & (sym_sh >= SYM_SHANK_MIN))
    stance_ref = _pct(stance, core_leg, 50, fallback=_pct(stance, valid, 50))
    stance_ref = max(stance_ref, 0.25 * torso_ref)
    legs_ok = core_leg & (stance / max(stance_ref, 1e-6) >= STANCE_MIN_RATIO)

    v_torso = np.minimum.reduce([vis[:, L_SHOULDER], vis[:, R_SHOULDER],
                                 vis[:, L_HIP], vis[:, R_HIP]])
    torso_ok = (valid & (v_torso >= VIS_MIN)
                & (torso >= TORSO_MIN_RATIO * torso_ref)
                & (torso <= 2.5 * torso_ref))

    armL_ok = (valid & torso_ok
               & (vis[:, L_SHOULDER] >= VIS_MIN)
               & (vis[:, L_ELBOW] >= VIS_MIN) & (vis[:, L_WRIST] >= VIS_MIN))
    armR_ok = (valid & torso_ok
               & (vis[:, R_SHOULDER] >= VIS_MIN)
               & (vis[:, R_ELBOW] >= VIS_MIN) & (vis[:, R_WRIST] >= VIS_MIN))

    reliable = np.zeros((n, 33), dtype=bool)
    for j in range(0, 11):
        reliable[:, j] = torso_ok & (vis[:, j] >= 0.40)
    reliable[:, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] = torso_ok[:, None]
    for j in (L_KNEE, L_ANKLE, 29, 31, R_KNEE, R_ANKLE, 30, 32):
        reliable[:, j] = legs_ok
    for j in _LEFT_ARM:
        reliable[:, j] = armL_ok
    for j in _RIGHT_ARM:
        reliable[:, j] = armR_ok

    n_valid = max(int(valid.sum()), 1)

    def cov(mask):
        return float((mask & valid).sum()) / n_valid

    return {
        "valid": valid,
        "legs_ok": legs_ok,
        "torso_ok": torso_ok,
        "arm_ok": {"left": armL_ok, "right": armR_ok},
        "legs_left_self": legL_self,
        "legs_right_self": legR_self,
        "reliable": reliable,
        "refs": {
            "thigh": round(float(ref_thigh), 4),
            "shank": round(float(ref_shank), 4),
            "stance": round(float(stance_ref), 4),
            "torso": round(float(torso_ref), 4),
        },
        "coverage": {
            "legs": round(cov(legs_ok), 3),
            "torso": round(cov(torso_ok), 3),
            "wrist": round(cov(armL_ok), 3),
            "wrist_left": round(cov(armL_ok), 3),
            "wrist_right": round(cov(armR_ok), 3),
        },
        "reliable_frames": int(legs_ok.sum()),
    }


# ---------------------------------------------------------------------------
# 被遮挡肢体的时序补全
# ---------------------------------------------------------------------------

def _nearest_anchor(anchors, i):
    """anchors 升序数组里离 i 最近的帧号。"""
    pos = int(np.searchsorted(anchors, i))
    cand = []
    if pos < anchors.size:
        cand.append(int(anchors[pos]))
    if pos > 0:
        cand.append(int(anchors[pos - 1]))
    if not cand:
        return None
    return min(cand, key=lambda j: (abs(j - i), j))


def repair(seq, occ=None):
    """把不可信的关节按同段视频里可信帧补全，原地写入 seq。

    写入：
      seq["raw_frames"]  原始检测（保留备查）
      seq["frames"]      补全后的序列（分析/绘图都用它）
      seq["estimated"]   [T,33] bool，哪些关节是补全出来的（推断值）
      seq["occlusion"]   assess() 的结果
    返回 occ。
    """
    occ = occ or assess(seq)
    raw = np.asarray(seq.get("raw_frames", seq["frames"]), dtype=float).copy()
    valid = np.asarray(occ["valid"], dtype=bool)
    n = raw.shape[0]
    filled = raw.copy()

    # 归一化坐标 -> 等比例坐标（y 乘 height/width），补全完再换回来
    width = float(seq.get("width") or 0.0)
    height = float(seq.get("height") or 0.0)
    ratio = float(np.clip(height / width, 0.2, 5.0)) if (width > 1.0 and height > 1.0) else 1.0
    iso = raw.copy()
    iso[..., 1] *= ratio
    filled = iso.copy()
    estimated = np.zeros((n, 33), dtype=bool)

    def translate_group(i, j, joints, root):
        """按 root 的位移把锚点帧 j 的 joints 刚体搬到第 i 帧。"""
        delta = filled[i, root, :3] - iso[j, root, :3]
        filled[i, joints, :3] = iso[j, joints, :3] + delta
        estimated[i, joints] = True

    # 1) 躯干（肩、髋）：不可信时直接借用最近可信帧（整体平移无可靠基准）
    torso_ok = np.asarray(occ["torso_ok"], dtype=bool)
    anchors_t = np.where(torso_ok & valid)[0]
    for i in range(n):
        if not valid[i] or torso_ok[i]:
            continue
        j = _nearest_anchor(anchors_t, i)
        if j is not None:
            filled[i, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP], :3] = iso[j, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP], :3]
            estimated[i, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] = True
        else:
            # 整段都没检出躯干：没有可借的姿态，保持原样并标为推断
            estimated[i, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] = True

    # 2) 腿：用腿部可信帧作锚点，按髋位置平移；保留锚点骨长与膝角
    legs_ok = np.asarray(occ["legs_ok"], dtype=bool)
    anchors_l = np.where(legs_ok & valid)[0]
    if anchors_l.size < 3:
        # 一段视频里几乎没有「双腿同时可信」的帧：退而用任一侧自洽的帧作锚点
        side_ok = np.asarray(occ.get("legs_left_self", legs_ok), bool) | \
            np.asarray(occ.get("legs_right_self", legs_ok), bool)
        anchors_l = np.where(valid & side_ok)[0]
    refs = occ["refs"]
    for i in range(n):
        if not valid[i] or legs_ok[i]:
            continue
        j = _nearest_anchor(anchors_l, i) if anchors_l.size else None
        if j is not None:
            translate_group(i, j, [L_KNEE, L_ANKLE, 29, 31], L_HIP)
            translate_group(i, j, [R_KNEE, R_ANKLE, 30, 32], R_HIP)
        else:
            # 整段视频一条腿都没露出来过：按骨长先验摆一条直腿（站立默认）
            for hip, knee, ankle, foot in ((L_HIP, L_KNEE, L_ANKLE, 31), (R_HIP, R_KNEE, R_ANKLE, 32)):
                hp = filled[i, hip, :2]
                filled[i, knee, :2] = hp + np.array([0.0, refs["thigh"]])
                filled[i, ankle, :2] = filled[i, knee, :2] + np.array([0.0, refs["shank"]])
                filled[i, foot, :2] = filled[i, ankle, :2] + np.array([0.015, 0.005])
                estimated[i, [knee, ankle, foot]] = True

    # 3) 手臂：只在手腕/肘部不可信时，用最近可信帧按肩位置平移
    for side, joints, root in (("left", [L_ELBOW, L_WRIST], L_SHOULDER),
                               ("right", [R_ELBOW, R_WRIST], R_SHOULDER)):
        arm_ok = np.asarray(occ["arm_ok"][side], dtype=bool)
        anchors_a = np.where(arm_ok & valid)[0]
        for i in range(n):
            if not valid[i] or arm_ok[i]:
                continue
            j = _nearest_anchor(anchors_a, i) if anchors_a.size else None
            if j is not None and torso_ok[i]:
                translate_group(i, j, joints, root)
            else:
                estimated[i, joints] = True

    # 4) 鼻尖：躯干不可信时按肩中点平移锚点鼻尖
    for i in range(n):
        if not valid[i] or torso_ok[i]:
            continue
        j = _nearest_anchor(anchors_t, i)
        if j is not None:
            shc_i = (filled[i, L_SHOULDER, :2] + filled[i, R_SHOULDER, :2]) / 2.0
            shc_j = (iso[j, L_SHOULDER, :2] + iso[j, R_SHOULDER, :2]) / 2.0
            filled[i, NOSE, :2] = iso[j, NOSE, :2] + (shc_i - shc_j)
        estimated[i, NOSE] = True

    # 换回归一化坐标；z 沿用锚点
    filled[..., 1] /= ratio
    filled = np.nan_to_num(filled, nan=0.0)

    seq["raw_frames"] = raw.astype(np.float32)
    seq["frames"] = filled.astype(np.float32)
    seq["estimated"] = estimated & valid[:, None]
    seq["occlusion"] = occ
    occ["estimated_joints"] = int(estimated[valid].sum())
    return occ


# ---------------------------------------------------------------------------
# 指标可用性门控
# ---------------------------------------------------------------------------

def window_coverage(occ, window, dominant="right"):
    """动作窗口内各部位的可信帧占比（只统计检出姿态的帧）。"""
    if not occ or not window:
        return {"legs": 1.0, "torso": 1.0, "wrist": 1.0}
    start, end = int(window.get("back", 0)), int(window.get("follow", 0))
    sl = slice(max(0, start), max(0, end) + 1)
    valid = np.asarray(occ["valid"], dtype=bool)[sl]
    denom = max(int(valid.sum()), 1)

    def cov(arr):
        return float((np.asarray(arr, bool)[sl] & valid).sum()) / denom

    side = "left" if dominant == "left" else "right"
    return {
        "legs": round(cov(occ["legs_ok"]), 3),
        "torso": round(cov(occ["torso_ok"]), 3),
        "wrist": round(cov(occ["arm_ok"][side]), 3),
    }


def unavailable_metrics(coverage, min_cov=COVERAGE_MIN):
    """哪些指标因部位遮挡达不到可信覆盖率，返回 {指标: 原因}。"""
    out = {}
    for key, part in PART_OF_METRIC.items():
        c = float((coverage or {}).get(part, 1.0))
        if c < min_cov:
            out[key] = "%s被遮挡或跟踪不稳：本动作窗口内仅 %d%% 帧可信（需 ≥%d%%）" % (
                PART_LABEL.get(part, part), int(round(c * 100)), int(round(min_cov * 100)))
    return out


def metric_cautions(coverage):
    """可信帧介于「刚过门」与「基本全可信」之间的指标，附加估算说明。"""
    out = {}
    for key, part in PART_OF_METRIC.items():
        c = float((coverage or {}).get(part, 1.0))
        if COVERAGE_MIN <= c < COVERAGE_EDGE:
            out[key] = "%s部分帧被遮挡：该项按 %d%% 可信帧加相邻帧补全估算，" \
                       "只作参考" % (PART_LABEL.get(part, part), int(round(c * 100)))
    return out


def frame_reliable(occ, index, dominant="right"):
    """单帧（关键帧）各部位是否可信，供标准位骨架决定画哪些部位。"""
    if not occ:
        return {"legs": True, "torso": True, "wrist": True}
    i = int(index)
    valid = occ["valid"]
    if i < 0 or i >= len(valid) or not bool(valid[i]):
        return {"legs": True, "torso": True, "wrist": True}
    side = "left" if dominant == "left" else "right"
    return {
        "legs": bool(occ["legs_ok"][i]),
        "torso": bool(occ["torso_ok"][i]),
        "wrist": bool(occ["arm_ok"][side][i]),
    }


def video_warnings(occ, coverage):
    """整段视频级别的提示（上传后直接告知能否可靠评估下盘）。"""
    warnings = []
    if not occ:
        return warnings
    legs = float((coverage or {}).get("legs", 1.0))
    torso = float((coverage or {}).get("torso", 1.0))
    wrist = float((coverage or {}).get("wrist", 1.0))
    if legs < 0.45:
        warnings.append(
            "下肢大部分被遮挡：整段视频仅 %d%% 帧双腿可信，膝角、站距等下肢指标不会计入评分"
            "（对应部位在对照图中以虚线显示推断补全）。建议把机位放到球台侧面或抬高，让双腿完整入镜后重拍。" % int(round(legs * 100)))
    elif legs < 0.75:
        warnings.append(
            "下肢有部分帧被遮挡（可信帧 %d%%），膝角、站距按可见帧估算，部分动作的这些指标可能被标为未测。" % int(round(legs * 100)))
    if torso < 0.70:
        warnings.append("躯干/髋部有时被遮挡（可信帧 %d%%），躯干前倾、髋肩分离、重心转移等指标参考价值下降。" % int(round(torso * 100)))
    if wrist < 0.70:
        warnings.append("持拍手腕有时跟踪不稳（可信帧 %d%%），挥拍速度与击球点高度可能受影响。" % int(round(wrist * 100)))
    return warnings
