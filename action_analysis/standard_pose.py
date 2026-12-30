"""关键帧「标准位」骨架：按教学规范区间中点重建，并合成左右对照图。

思路（与评审稿 docs/standard_pose_feasibility.html 一致）：

* 评分函数 ``robust_scale`` 把「落在参考区间中点」判为 100 分，所以标准位就是
  各指标区间中点的组合——不是唯一正确动作，只是「区间中点姿势」。
* 左右对照：左图沿用报告现有的黄色骨架关键帧，右图是同一帧原图的复制，
  只叠加绿色标准位骨架；两图底图、机位、人物比例完全一致。
* 单帧只能表达静态指标：屈膝、躯干前倾、髋肩分离、击球点腕高；
  腕位方向借「腕相对肩」跨帧向量，幅度取引拍/随挥的中点目标。
  速度、节奏、重心转移这些时间窗口量不在单帧里画。
* 基座坐标取与评分同源的平滑关节（``features._pts``），骨长用当帧平滑骨长；
  踝点与腿段长是例外——左右踝标签会逐帧串号，平滑后两脚会揉到一起、脚会浮空，
  所以腿脚直接用当帧原始检测（与左侧黄色关键帧同一来源）。
"""

import os

import cv2
import numpy as np

from . import features, occlusion
from .geometry import angle, angle_diff, line_angle
from .pose import SKELETON, draw_dashed

SLOTS = (("back", "引拍"), ("contact", "击球"), ("follow", "随挥"))

# 参与「单帧标准位」的指标（其余时间窗口量不画）
TARGET_KEYS = (
    "knee_bend", "torso_lean", "hip_shoulder_separation",
    "wrist_height_contact", "backswing_amplitude", "follow_through",
    "torso_twist_range",
)

_JIDX = dict(nose=0, lsh=11, rsh=12, lel=13, rel=14, lwr=15, rwr=16,
             lhip=23, rhip=24, lkn=25, rkn=26, lank=27, rank=28)

DELTA_LABELS = {
    "knee_bend": ("膝角", "°", 1),
    "torso_lean": ("躯干前倾", "°", 1),
    "hip_shoulder_separation": ("髋肩分离", "°", 1),
    "wrist_height_contact": ("持拍腕高", "身宽", 2),
    "wrist_height": ("持拍腕高", "身宽", 2),
}

_BG = (15, 20, 29)          # BGR
_GREEN = (110, 225, 70)     # BGR：标准位
_YELLOW = (46, 196, 255)    # BGR：你的动作（与报告关键帧一致）
_TXT = (236, 239, 245)
_SUB = (170, 178, 192)
_DIM = (124, 132, 146)

_FONT_PATHS = [
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 1),
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("/System/Library/Fonts/Supplemental/Songti.ttc", 0),
    ("C:/Windows/Fonts/msyhbd.ttc", 0),
    ("C:/Windows/Fonts/msyh.ttc", 0),
    ("C:/Windows/Fonts/simhei.ttf", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
]


def _font(size):
    from PIL import ImageFont
    for path, index in _FONT_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=index)
            except Exception:
                continue
    return None


# ---------------------------------------------------------------- 目标与求解

def targets(action):
    """各指标区间中点（= robust_scale 的 100 分点）。未知动作走默认兜底区间。"""
    from . import scoring
    ranges, _weights = scoring._defaults(action)
    out = {}
    for key in TARGET_KEYS:
        if key in ranges:
            lo, hi = ranges[key]
            out[key] = float((lo + hi) / 2.0)
    return out


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _circ(A, rA, B, rB, prefer):
    """两圆交点中离 prefer 更近的那个（用于膝/肘的圆规解算）。"""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    d = float(np.linalg.norm(B - A))
    if d < 1e-6:
        return A.copy()
    d = min(max(d, abs(rA - rB) + 1e-3), rA + rB - 1e-3)
    a = (rA ** 2 - rB ** 2 + d ** 2) / (2.0 * d)
    h = np.sqrt(max(rA ** 2 - a ** 2, 0.0))
    e = (B - A) / d
    M = A + a * e
    n = np.array([-e[1], e[0]])
    p1, p2 = M + h * n, M - h * n
    return p1 if np.linalg.norm(p1 - prefer) <= np.linalg.norm(p2 - prefer) else p2


def _signed(v, nd=1):
    return ("+" if v >= 0 else "-") + ("%.*f" % (nd, abs(v)))


def solve(seq, feat, action, out_width=900.0):
    """重建三帧标准位骨架。

    参数
    ----
    seq   : 姿态序列（features.detect 的同一份 seq，含 frames/valid/width/height）
    feat  : features.extract / extract_swings 产出的特征字典（需 window 与 dominant）
    action: 动作类型（决定参考区间）

    返回 dict 或 None（数据不足时）::

        {
          "sw": 一「身宽」在 out_width 图上的像素数,
          "targets": {指标: 区间中点},
          "slots": {
            "back": {"std": [33,2] 像素坐标, "user": [33,2],
                     "deltas": [{key,label,user,std,delta,unit}],
                     "notes": [说明...],
                     "clamped": bool},
            ...
          }
        }
    """
    try:
        window = feat.get("window") or {}
        if not window or window.get("back") is None:
            return None
        back, contact, follow = int(window["back"]), int(window["contact"]), int(window["follow"])
        series = features.build_series(seq)
        valid = np.asarray(seq["valid"], dtype=bool)
        iso = features._isotropic(seq)
        dominant = feat.get("dominant") or series.get("dominant") or "right"
        tgt = targets(action)
        if not tgt:
            return None
        if not all(k in tgt for k in ("knee_bend", "torso_lean", "hip_shoulder_separation",
                                      "wrist_height_contact")):
            return None

        OUTW = float(out_width)
        sw_unit, _spread = features._window_scale(series, slice(back, follow + 1))
        SW = float(sw_unit) * OUTW
        if not np.isfinite(SW) or SW <= 1.0:
            return None

        S = {k: features._pts(iso, valid, idx) * OUTW for k, idx in _JIDX.items()}

        # 扭转目标：引拍 = +髋肩分离；击球 = 保持本人当帧；随挥 = -(转体幅度 - 髋肩分离)
        tors_now = float(series["torsion"][contact]) if "torsion" in series and np.isfinite(series["torsion"][contact]) else 0.0
        tors_back = float(series["torsion"][back]) if np.isfinite(series["torsion"][back]) else tors_now
        sgn = 1.0 if tors_back >= 0 else -1.0
        sep_t = tgt["hip_shoulder_separation"]
        twist_t = tgt.get("torso_twist_range", sep_t)
        tors_t = {
            "back": sgn * sep_t,
            "contact": tors_now,
            "follow": -sgn * max(0.0, twist_t - sep_t),
        }

        def geom(P, knee=None, lean=None, tors=None):
            """P: 33 点像素坐标 -> 几何量（knee/lean/tors 可传入评分同源序列值覆盖）"""
            shc = (P[11] + P[12]) / 2.0
            hc = (P[23] + P[24]) / 2.0
            if knee is None:
                knee = (angle(P[23], P[25], P[27]) + angle(P[24], P[26], P[28])) / 2.0
            tv = shc - hc
            if lean is None:
                lean = abs(90.0 - float(np.degrees(np.arctan2(-tv[1], tv[0]))))
            if tors is None:
                tors = angle_diff(line_angle(P[11], P[12]), line_angle(P[23], P[24]))
            wi = 15 if dominant == "left" else 16
            wh = -float((P[wi][1] - shc[1])) / SW
            return dict(knee=float(knee), lean=float(lean), tors=float(tors), wh=float(wh))

        def rel(i):
            """持拍腕相对肩中点在当帧的位置（身宽单位）"""
            wi = _JIDX["lwr" if dominant == "left" else "rwr"]
            shc = (S["lsh"][i] + S["rsh"][i]) / 2.0
            return (S["lwr" if dominant == "left" else "rwr"][i] - shc) / SW

        c_rel = rel(contact)
        std_contact_rel = np.array([c_rel[0], -tgt["wrist_height_contact"]])

        result = {"sw": SW, "targets": tgt, "slots": {}}
        occ = seq.get("occlusion")
        est_mask = seq.get("estimated")
        # 关键帧的标定口径必须和这一板的评分一致：评分层因遮挡把某项标为
        # 「未测」时，关键帧里也不能画这一项的标准位与差值（哪怕这一帧碰巧
        # 单帧判为可信）。
        win_cov = occlusion.window_coverage(occ, window, dominant)
        cov_ok = {p: float(win_cov.get(p, 1.0)) >= occlusion.COVERAGE_MIN
                  for p in ("legs", "torso", "wrist")}

        for slot, _zh in SLOTS:
            i = {"back": back, "contact": contact, "follow": follow}[slot]
            _frame_parts = occlusion.frame_reliable(occ, i, dominant)
            parts = {p: bool(_frame_parts.get(p, True) and cov_ok[p]) for p in cov_ok}
            # ---- 腿脚：用补全后的当帧坐标（遮挡帧来自相邻可信帧的刚体平移）----
            lhip, rhip = S["lhip"][i], S["rhip"][i]
            lank = iso[i, 27, :2].astype(float) * OUTW
            rank = iso[i, 28, :2].astype(float) * OUTW
            lkn_raw = iso[i, 25, :2].astype(float) * OUTW
            rkn_raw = iso[i, 26, :2].astype(float) * OUTW
            lkn_s, rkn_s = S["lkn"][i], S["rkn"][i]

            P = np.zeros((33, 2), dtype=float)
            knee_ach = float("nan")
            leg_ok = True
            if parts["legs"]:
                t1 = {"L": float(np.linalg.norm(lkn_raw - lhip)), "R": float(np.linalg.norm(rkn_raw - rhip))}
                t2 = {"L": float(np.linalg.norm(lank - lkn_raw)), "R": float(np.linalg.norm(rank - rkn_raw))}

                def legs_at(dy):
                    nonlocal leg_ok
                    out = {}
                    angs = []
                    ok_all = True
                    for s, hj, kj, aj, tt1, tt2 in (
                            ("L", lhip, lkn_s, lank, t1["L"], t2["L"]),
                            ("R", rhip, rkn_s, rank, t1["R"], t2["R"])):
                        Hj = hj + np.array([0.0, dy])
                        if tt1 < 2.0 or tt2 < 2.0:
                            ok_all = False
                            out[s] = (Hj, kj, aj, float("nan"), False)
                            angs.append(180.0)
                            continue
                        d = float(np.linalg.norm(aj - Hj))
                        in_range = (abs(tt1 - tt2) <= d <= tt1 + tt2)
                        dc = min(max(d, abs(tt1 - tt2) + 1e-3), tt1 + tt2 - 1e-3)
                        ka = float(np.degrees(np.arccos(np.clip(
                            (tt1 ** 2 + tt2 ** 2 - dc ** 2) / (2.0 * tt1 * tt2), -1.0, 1.0))))
                        out[s] = (Hj, _circ(Hj, tt1, aj, tt2, kj), aj, ka, in_range)
                        angs.append(ka)
                        ok_all = ok_all and in_range
                    leg_ok = ok_all
                    return out, float(np.mean(angs))

                knee_t = float(tgt["knee_bend"])
                _lg, k0 = legs_at(0.0)
                lo, hi = -140.0, 220.0
                for _ in range(60):
                    mid = (lo + hi) / 2.0
                    _lg, km = legs_at(mid)
                    if km > knee_t:      # 仍然太直 -> 髋继续下移
                        lo = mid
                    else:
                        hi = mid
                dy = (lo + hi) / 2.0
                legs, knee_ach = legs_at(dy)
                if not np.isfinite(knee_ach):
                    return None

                P[23], P[25], P[27] = legs["L"][0], legs["L"][1], legs["L"][2]
                P[24], P[26], P[28] = legs["R"][0], legs["R"][1], legs["R"][2]
            else:
                # 下肢被遮挡：不做屈膝标定，腿脚保持本人补全后的姿态（图中画虚线）
                P[23], P[25], P[27] = lhip, lkn_s, lank
                P[24], P[26], P[28] = rhip, rkn_s, rank
                leg_ok = False
                kn = float(series["knee"][i]) if np.isfinite(series["knee"][i]) else 0.0
                knee_ach = kn
            P[31], P[32] = P[27] + np.array([0.0, 4.0]), P[28] + np.array([0.0, 4.0])

            # ---- 躯干 / 肩线 ----
            hipc = (P[23] + P[24]) / 2.0
            shc_u = (S["lsh"][i] + S["rsh"][i]) / 2.0
            hipc_u = (lhip + rhip) / 2.0
            torso_len = float(np.linalg.norm(shc_u - hipc_u))
            tv = shc_u - hipc_u
            lean_sgn = -1.0 if tv[0] < 0 else 1.0
            if parts["torso"]:
                v = np.array([lean_sgn * np.sin(np.radians(tgt["torso_lean"])),
                              -np.cos(np.radians(tgt["torso_lean"]))])
                Sstd = hipc + torso_len * v
                hip_ang = float(np.degrees(np.arctan2(-(P[24][1] - P[23][1]), P[24][0] - P[23][0])))
                phi = hip_ang + tors_t[slot]
                half = float(np.linalg.norm(S["rsh"][i] - S["lsh"][i])) / 2.0
                e = np.array([np.cos(np.radians(phi)), -np.sin(np.radians(phi))])
                P[11], P[12] = Sstd - e * half, Sstd + e * half
            else:
                Sstd = shc_u
                phi = float(np.degrees(np.arctan2(-(S["rsh"][i][1] - S["lsh"][i][1]),
                                                  S["rsh"][i][0] - S["lsh"][i][0])))
                P[11], P[12] = S["lsh"][i], S["rsh"][i]

            # ---- 持拍腕目标 ----
            dsh = "lsh" if dominant == "left" else "rsh"
            delb = "lel" if dominant == "left" else "rel"
            dwr = "lwr" if dominant == "left" else "rwr"
            Sh = P[_JIDX[dsh]]
            reach_err = 0.0
            if parts["wrist"]:
                if slot == "contact":
                    std_rel = std_contact_rel
                else:
                    amp = tgt.get("backswing_amplitude" if slot == "back" else "follow_through")
                    if amp is None:
                        std_rel = c_rel
                    else:
                        d = rel(i) - c_rel
                        std_rel = std_contact_rel + float(amp) * _unit(d)
                Wt = Sstd + SW * std_rel

                # ---- 持拍臂 IK（用当帧平滑臂长）----
                L1 = float(np.linalg.norm(S[delb][i] - S[dsh][i]))
                L2 = float(np.linalg.norm(S[dwr][i] - S[delb][i]))
                if L1 > 2.0 and L2 > 2.0:
                    dist = float(np.linalg.norm(Wt - Sh))
                    reach = min(max(dist, abs(L1 - L2) + 1e-2), L1 + L2 - 1e-2)
                    Wp = Sh + _unit(Wt - Sh) * reach
                    El = _circ(Sh, L1, Wp, L2, S[delb][i])
                    reach_err = float(np.linalg.norm(Wp - Wt))
                    P[_JIDX[delb]], P[_JIDX[dwr]] = El, Wp
                else:
                    P[_JIDX[delb]] = P[_JIDX[dsh]] + (S[delb][i] - S[dsh][i])
                    P[_JIDX[dwr]] = P[_JIDX[dsh]] + (S[dwr][i] - S[dsh][i])
            else:
                P[_JIDX[delb]] = S[delb][i]
                P[_JIDX[dwr]] = S[dwr][i]

            # ---- 非持拍臂：肩线可信时随肩线刚体旋转；否则保持本人姿态 ----
            sn = "R" if dominant == "left" else "L"
            snum = {"R": ("rsh", "rel", "rwr"), "L": ("lsh", "lel", "lwr")}[sn]
            ss, se, saw = snum
            if parts["torso"]:
                sh_ang_u = float(np.degrees(np.arctan2(-(S["rsh"][i][1] - S["lsh"][i][1]),
                                                       S["rsh"][i][0] - S["lsh"][i][0])))
                dphi = np.radians(phi - sh_ang_u)
                Rm = np.array([[np.cos(dphi), -np.sin(dphi)], [np.sin(dphi), np.cos(dphi)]])
                Sh0 = S[ss][i]
                P[_JIDX[se]] = Sh0 + Rm @ (S[se][i] - Sh0) + (P[_JIDX[ss]] - Sh0)
                P[_JIDX[saw]] = Sh0 + Rm @ (S[saw][i] - Sh0) + (P[_JIDX[ss]] - Sh0)
            else:
                P[_JIDX[se]] = S[se][i]
                P[_JIDX[saw]] = S[saw][i]

            P[0] = S["nose"][i] + (Sstd - shc_u) * 0.5

            # ---- 用户平滑骨架（右图差值用；左图仍是报告黄色关键帧）----
            U = np.zeros((33, 2), dtype=float)
            for k, idx in _JIDX.items():
                U[idx] = S[k][i]

            # ---- 该帧几何与差值（被遮挡的部位跳过，不给假差值）----
            g_std = geom(P, knee=knee_ach if not parts["legs"] else None)
            g_user = geom(U, knee=float(series["knee"][i]),
                          lean=float(series["lean"][i]),
                          tors=float(series["torsion"][i]))
            delta_specs = []
            if parts["legs"]:
                delta_specs.append(("knee_bend", "膝角", "°", 1, "knee"))
            if parts["torso"]:
                delta_specs += [("torso_lean", "躯干前倾", "°", 1, "lean"),
                                ("hip_shoulder_separation", "髋肩分离", "°", 1, "tors")]
            if parts["wrist"]:
                delta_specs.append(("wrist_height_contact" if slot == "contact" else "wrist_height",
                                    "持拍腕高", "身宽", 2, "wh"))
            deltas = []
            for key, label, unit, nd, gk in delta_specs:
                uval, sval = g_user[gk], g_std[gk]
                dv = round(float(sval - uval), nd)
                if abs(dv) < 0.5 * (10 ** -nd):
                    dv = 0.0
                deltas.append({
                    "key": key, "label": label, "unit": unit, "decimals": nd,
                    "user": round(float(uval), nd), "std": round(float(sval), nd),
                    "delta": dv,
                })

            notes = []
            skipped_labels = []
            if not parts["legs"]:
                skipped_labels.append("膝角")
                notes.append("下肢被遮挡或本轮动作窗口内腿部可信帧不足：本板不标定屈膝/站距，"
                             "腿部虚线为按相邻可见帧补全的推断姿态")
            if not parts["torso"]:
                skipped_labels.append("躯干前倾/髋肩分离")
                notes.append("躯干或髋部被遮挡：本板不标定躯干前倾与髋肩分离")
            if not parts["wrist"]:
                skipped_labels.append("持拍腕高")
                notes.append("持拍手腕跟踪不稳：本板不标定腕高与摆臂幅度")
            if parts["legs"]:
                notes.append("脚位沿用本人当帧（侧视下站距主要落在纵深，不在二维画面里搬脚）")
                notes.append("屈膝目标 %.1f°、前倾 %.1f°、髋肩分离 %.1f°（均为各自参考区间中点）"
                             % (tgt["knee_bend"], tgt["torso_lean"], sep_t))
            if slot == "contact" and parts["wrist"]:
                notes.append("击球点腕高目标 %.3f 身宽；扭转保持本人当帧" % tgt["wrist_height_contact"])
            elif slot == "back" and parts["wrist"]:
                notes.append("引拍腕位按目标幅度 %.2f 身宽、沿本人挥拍方向从击球点放出"
                             % tgt.get("backswing_amplitude", 0.0))
            elif slot == "follow" and parts["wrist"]:
                notes.append("随挥腕位按目标幅度 %.2f 身宽、反向扭转目标 %.1f°"
                             % (tgt.get("follow_through", 0.0), tors_t["follow"]))
            if reach_err > 1.5:
                notes.append("该帧目标腕位略超臂长，已按可达距离收拢 %.0f px" % reach_err)
            if parts["legs"] and not leg_ok:
                notes.append("该帧腿部目标接近骨长极限，膝角已按可达值取整")

            est_joints = []
            if est_mask is not None and i < len(est_mask):
                est_joints = [int(j) for j in np.where(np.asarray(est_mask[i], dtype=bool))[0]]

            result["slots"][slot] = {
                "std": P, "user": U, "deltas": deltas, "notes": notes,
                "parts": parts, "estimated": est_joints, "skipped": skipped_labels,
                "clamped": bool((not leg_ok and parts["legs"]) or reach_err > 1.5),
            }
        return result
    except Exception:
        if os.environ.get("STANDARD_POSE_DEBUG"):
            raise
        return None


def delta_text(deltas):
    """把差值列表拼成一行图注文字。"""
    parts = []
    for d in deltas:
        nd = int(d.get("decimals", 1))
        parts.append("%s %s%s" % (d["label"], _signed(d["delta"], nd), d.get("unit", "")))
    return "　".join(parts)


# ------------------------------------------------------------------ 渲染

_INFER = (150, 170, 190)       # BGR：遮挡补全/推断的虚线（与黄色骨架虚线一致）
_ARROW = (245, 245, 245)       # BGR：你 -> 标准 的位移箭头
_ARROW_EDGE = (24, 28, 38)

_EDGE_PART = {}
for _e in ((11, 12), (11, 23), (12, 24), (23, 24)):
    _EDGE_PART[_e] = "torso"
for _e in ((23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32)):
    _EDGE_PART[_e] = "legs"
for _e in ((11, 13), (13, 15), (12, 14), (14, 16)):
    _EDGE_PART[_e] = "wrist"

_PART_JOINTS = {
    "legs": (25, 27, 29, 31, 26, 28, 30, 32),
    "torso": (11, 12, 23, 24),
}
_ARROW_JOINTS = (11, 12, 23, 24, 25, 26, 15, 16)


def draw_standard(image, points, dominant="right", color=_GREEN, parts=None):
    """在图像上画标准位骨架。parts 里为 False 的部位画灰色虚线（未标定/推断）。

    原地修改并返回图像。
    """
    P = np.asarray(points, dtype=float)
    pts = {i: tuple(np.round(P[i]).astype(int))
           for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32)}
    parts = parts or {"legs": True, "torso": True, "wrist": True}

    def active(part):
        return bool(parts.get(part, True))

    def edge_active(a, b):
        part = _EDGE_PART.get((a, b))
        return True if part is None else active(part)

    for a, b in SKELETON:
        if a not in pts or b not in pts:
            continue
        if edge_active(a, b):
            cv2.line(image, pts[a], pts[b], color, 3, cv2.LINE_AA)
        else:
            draw_dashed(image, pts[a], pts[b], _INFER, 2, dash=9, gap=6)

    skipped = set()
    for part, flag in parts.items():
        if not flag:
            skipped.update(_PART_JOINTS.get(part, ()))
            if part == "wrist":
                wi = 15 if dominant == "left" else 16
                skipped.update([wi, 13 if dominant == "left" else 14])

    for idx, p in pts.items():
        if idx in skipped:
            cv2.circle(image, p, 4, _INFER, 1, cv2.LINE_AA)
        else:
            cv2.circle(image, p, 5, (18, 44, 12), -1, cv2.LINE_AA)
            cv2.circle(image, p, 4, color, -1, cv2.LINE_AA)

    wi = 15 if dominant == "left" else 16
    if wi in pts and active("wrist"):
        cv2.circle(image, pts[wi], 12, color, 3, cv2.LINE_AA)
        cv2.circle(image, pts[wi], 5, color, -1, cv2.LINE_AA)
    return image


def draw_displacement(image, user_points, std_points, dominant="right", parts=None,
                      min_px=14.0):
    """把「你的关节 -> 标准位关节」的位移画成箭头，只画可信且挪动明显的部位。"""
    parts = parts or {"legs": True, "torso": True, "wrist": True}
    U = np.asarray(user_points, dtype=float)
    P = np.asarray(std_points, dtype=float)
    wi = 15 if dominant == "left" else 16
    for j in _ARROW_JOINTS:
        if j == 25 or j == 26:
            if not parts.get("legs", True):
                continue
        elif j in (11, 12, 23, 24):
            if not parts.get("torso", True):
                continue
        elif not parts.get("wrist", True):
            continue
        u = U[j]
        s = P[j] if j != wi else P[wi]
        if float(np.linalg.norm(s - u)) < min_px:
            continue
        a = (int(round(u[0])), int(round(u[1])))
        b = (int(round(s[0])), int(round(s[1])))
        cv2.arrowedLine(image, a, b, _ARROW_EDGE, 5, cv2.LINE_AA, tipLength=0.22)
        cv2.arrowedLine(image, a, b, _ARROW, 2, cv2.LINE_AA, tipLength=0.22)
        cv2.circle(image, a, 4, _ARROW_EDGE, -1, cv2.LINE_AA)
        cv2.circle(image, a, 2, _ARROW, -1, cv2.LINE_AA)
    return image


def compose_compare(left_img, raw_img, std_points, dominant, slot_label, deltas,
                    out_width=900, user_points=None, parts=None, footer_note=None):
    """合成左右对照图：左＝现有黄色关键帧，右＝同帧原图复制 + 绿色标准位。

    left_img / raw_img 为同一帧的 BGR 图（可不同尺寸，内部统一缩到 out_width 宽）；
    std_points 为 33 点像素坐标（与 out_width 同尺度）；
    user_points 用于画「你 -> 标准」的位移箭头；
    parts 标记哪些部位可信（腿部不可信时画虚线且不标定膝角）；
    footer_note 是底部附加的遮挡/推断说明（有则把说明带加高一行）。
    """
    PW = int(out_width)

    def _fit(img):
        h, w = img.shape[:2]
        if w == PW:
            return img.copy()
        return cv2.resize(img, (PW, int(round(h * PW / float(w)))), interpolation=cv2.INTER_AREA)

    left = _fit(left_img)
    right = _fit(raw_img)
    PH = min(left.shape[0], right.shape[0])
    left, right = left[:PH], right[:PH]

    draw_standard(right, std_points, dominant, parts=parts)
    if user_points is not None:
        try:
            draw_displacement(right, user_points, std_points, dominant, parts=parts)
        except Exception:
            pass

    M, GAP = 14, 14
    BAND = 96 + (26 if footer_note else 0)
    CW = M + PW + GAP + PW + M
    CH = M + PH + BAND + M
    canvas = np.zeros((CH, CW, 3), np.uint8)
    canvas[:] = _BG
    canvas[M:M + PH, M:M + PW] = left
    canvas[M:M + PH, M + PW + GAP:M + PW + GAP + PW] = right

    f_title = _font(25)
    f_legend = _font(19)
    f_chips = _font(18)
    f_note = _font(14)

    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)

    def rgb(bgr):
        return (bgr[2], bgr[1], bgr[0])

    # 两图左上角标题条
    bar_h = 44
    for x0, text, color in ((M, "你的动作 · %s" % slot_label, _YELLOW),
                            (M + PW + GAP, "标准位置 · %s" % slot_label, _GREEN)):
        d.rectangle([x0, M, x0 + 330, M + bar_h], fill=rgb(_BG))
        if f_title:
            d.text((x0 + 14, M + 8), text, font=f_title, fill=rgb(color))

    # 底部说明带
    y0 = M + PH + 10
    d.line([(M + 4, y0 + 13), (M + 46, y0 + 13)], fill=rgb(_YELLOW), width=4)
    if f_legend:
        d.text((M + 56, y0), "你的动作（报告关键帧 · 黄实线；灰虚线＝遮挡补全）",
               font=f_legend, fill=rgb(_TXT))
    xr = M + PW + GAP
    d.line([(xr + 4, y0 + 13), (xr + 46, y0 + 13)], fill=rgb(_GREEN), width=4)
    if f_legend:
        d.text((xr + 56, y0), "标准位置（绿实线＝可信标定；灰虚线＝未标定/推断）",
               font=f_legend, fill=rgb(_TXT))

    if deltas and f_chips:
        d.text((M + 4, y0 + 32), "本帧差值（标准 - 你）：" + delta_text(deltas),
               font=f_chips, fill=rgb(_SUB))
    if f_note:
        d.text((M + 4, y0 + 62),
               "左＝报告输出的关键帧；右＝同一帧原图复制后叠加绿色「标准位」骨架（区间中点＝该指标 100 分），"
               "白箭头＝你的关节指向标准位置的位移。",
               font=f_note, fill=rgb(_DIM))
    if footer_note and f_note:
        d.text((M + 4, y0 + 86), footer_note, font=f_note, fill=rgb((255, 200, 120)))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
