"""专业动作参考模板。

数值区间来自乒乓球技术教学中的通用标准（以“肩宽”为归一化尺度，可跨机位复用），
教练/体育老师可直接修改本文件里的区间，无需改代码。

这个文件里的是**人工整理版**，是默认值。如果跑过 `action_analysis.calibrate`，
文件末尾的 apply_profile() 会用实测参考视频统计出来的分布就地覆盖 RANGES，
届时评分环、速度基准曲线、轨迹基准会同时换成实测标准（见文件末尾说明）。
"""

ACTIONS = ["发球", "正手攻球", "反手推挡", "正手弧圈", "反手弧圈", "搓球", "削球"]

# 单位说明（改数值前务必先看这一段）
#   - 长度类指标（引拍幅度、随挥幅度、站位宽度、重心转移、击球点高度）
#     一律以「肩宽」为单位，可直接理解成"几个肩膀那么宽"。
#   - wrist_height_contact 是**相对肩中点的竖直高度，向上为正**：
#     击球点在肩下方时取负值。正手弧圈在腰到胸之间触球，因此是 -0.8 ~ -0.25；
#     这个符号约定曾写反过（旧版按"在肩上方"给区间），已按解剖位置修正。
#   - 角度类指标为真实夹角（度），要求 x/y 坐标先换算到同一比例尺，
#     这一步在 features.build_series 里完成（见 _isotropic）。

# 每个动作：指标 -> (理想下限, 理想上限)
RANGES = {
    "正手弧圈": {
        "peak_wrist_speed": (12, 26),
        "swing_time": (0.26, 0.55),
        "tempo_ratio": (0.70, 1.70),
        "backswing_amplitude": (0.55, 1.40),
        "follow_through": (0.50, 1.50),
        "torso_twist_range": (25, 65),
        "hip_shoulder_separation": (12, 40),
        "knee_bend": (105, 145),
        "stance_width": (1.10, 2.00),
        "com_shift": (0.15, 0.55),
        "wrist_height_contact": (-0.80, -0.25),
        "torso_lean": (5, 30),
        "path_efficiency": (0.62, 0.92),
    },
    "正手攻球": {
        "peak_wrist_speed": (8, 18),
        "swing_time": (0.20, 0.42),
        "tempo_ratio": (0.50, 1.30),
        "backswing_amplitude": (0.30, 0.90),
        "follow_through": (0.25, 0.90),
        "torso_twist_range": (15, 45),
        "hip_shoulder_separation": (8, 30),
        "knee_bend": (110, 150),
        "stance_width": (1.00, 1.90),
        "com_shift": (0.10, 0.40),
        "wrist_height_contact": (-0.85, -0.30),
        "torso_lean": (3, 22),
        "path_efficiency": (0.70, 0.95),
    },
    "反手推挡": {
        "peak_wrist_speed": (4, 12),
        "swing_time": (0.16, 0.40),
        "tempo_ratio": (0.50, 1.40),
        "backswing_amplitude": (0.18, 0.60),
        "follow_through": (0.15, 0.60),
        "torso_twist_range": (8, 30),
        "hip_shoulder_separation": (5, 22),
        "knee_bend": (105, 145),
        "stance_width": (1.00, 1.80),
        "com_shift": (0.06, 0.30),
        "wrist_height_contact": (-0.80, -0.25),
        "torso_lean": (3, 20),
        "path_efficiency": (0.78, 0.97),
    },
    "反手弧圈": {
        "peak_wrist_speed": (9, 20),
        "swing_time": (0.20, 0.45),
        "tempo_ratio": (0.60, 1.50),
        "backswing_amplitude": (0.35, 1.00),
        "follow_through": (0.35, 1.10),
        "torso_twist_range": (15, 45),
        "hip_shoulder_separation": (10, 32),
        "knee_bend": (105, 145),
        "stance_width": (1.10, 2.00),
        "com_shift": (0.10, 0.40),
        "wrist_height_contact": (-0.75, -0.20),
        "torso_lean": (5, 28),
        "path_efficiency": (0.60, 0.90),
    },
    "发球": {
        "peak_wrist_speed": (3, 10),
        "swing_time": (0.14, 0.45),
        "tempo_ratio": (0.40, 1.60),
        "backswing_amplitude": (0.15, 0.80),
        "follow_through": (0.10, 0.70),
        "torso_twist_range": (5, 35),
        "hip_shoulder_separation": (3, 25),
        "knee_bend": (115, 155),
        "stance_width": (0.80, 1.60),
        "com_shift": (0.05, 0.35),
        "wrist_height_contact": (-0.55, 0.20),
        "torso_lean": (2, 18),
        "path_efficiency": (0.55, 0.92),
    },
    "搓球": {
        "peak_wrist_speed": (2, 7),
        "swing_time": (0.18, 0.50),
        "tempo_ratio": (0.60, 1.90),
        "backswing_amplitude": (0.15, 0.55),
        "follow_through": (0.10, 0.50),
        "torso_twist_range": (5, 25),
        "hip_shoulder_separation": (3, 18),
        "knee_bend": (105, 150),
        "stance_width": (0.90, 1.70),
        "com_shift": (0.05, 0.28),
        "wrist_height_contact": (-1.15, -0.55),
        "torso_lean": (8, 35),
        "path_efficiency": (0.75, 0.97),
    },
    "削球": {
        "peak_wrist_speed": (7, 18),
        "swing_time": (0.26, 0.60),
        "tempo_ratio": (0.70, 1.90),
        "backswing_amplitude": (0.50, 1.30),
        "follow_through": (0.45, 1.30),
        "torso_twist_range": (20, 55),
        "hip_shoulder_separation": (10, 35),
        "knee_bend": (95, 140),
        "stance_width": (1.10, 2.10),
        "com_shift": (0.15, 0.50),
        "wrist_height_contact": (-1.20, -0.55),
        "torso_lean": (10, 40),
        "path_efficiency": (0.60, 0.92),
    },
}

# 各指标的权重（同类动作不同技术侧重点不同）
WEIGHTS = {
    "正手弧圈": {
        "peak_wrist_speed": 1.30, "swing_time": 1.00, "tempo_ratio": 0.80,
        "backswing_amplitude": 1.20, "follow_through": 1.10, "torso_twist_range": 1.30,
        "hip_shoulder_separation": 1.20, "knee_bend": 0.90, "stance_width": 0.60,
        "com_shift": 1.10, "wrist_height_contact": 1.00, "torso_lean": 0.50,
        "path_efficiency": 0.90,
    },
    "正手攻球": {
        "peak_wrist_speed": 1.20, "swing_time": 1.10, "tempo_ratio": 0.90,
        "backswing_amplitude": 0.80, "follow_through": 0.80, "torso_twist_range": 1.00,
        "hip_shoulder_separation": 0.90, "knee_bend": 1.00, "stance_width": 0.70,
        "com_shift": 0.90, "wrist_height_contact": 1.10, "torso_lean": 0.60,
        "path_efficiency": 1.20,
    },
    "反手推挡": {
        "peak_wrist_speed": 0.90, "swing_time": 1.00, "tempo_ratio": 1.10,
        "backswing_amplitude": 0.90, "follow_through": 0.80, "torso_twist_range": 0.60,
        "hip_shoulder_separation": 0.60, "knee_bend": 1.00, "stance_width": 0.70,
        "com_shift": 0.80, "wrist_height_contact": 1.30, "torso_lean": 0.70,
        "path_efficiency": 1.40,
    },
    "反手弧圈": {
        "peak_wrist_speed": 1.30, "swing_time": 0.90, "tempo_ratio": 0.80,
        "backswing_amplitude": 1.00, "follow_through": 1.00, "torso_twist_range": 1.10,
        "hip_shoulder_separation": 1.20, "knee_bend": 0.90, "stance_width": 0.60,
        "com_shift": 1.00, "wrist_height_contact": 1.10, "torso_lean": 0.60,
        "path_efficiency": 0.90,
    },
    "发球": {
        "peak_wrist_speed": 1.00, "swing_time": 0.80, "tempo_ratio": 0.80,
        "backswing_amplitude": 0.70, "follow_through": 0.70, "torso_twist_range": 0.70,
        "hip_shoulder_separation": 0.60, "knee_bend": 1.00, "stance_width": 0.50,
        "com_shift": 0.70, "wrist_height_contact": 1.20, "torso_lean": 0.60,
        "path_efficiency": 1.10,
    },
    "搓球": {
        "peak_wrist_speed": 0.70, "swing_time": 0.90, "tempo_ratio": 1.00,
        "backswing_amplitude": 0.70, "follow_through": 0.70, "torso_twist_range": 0.50,
        "hip_shoulder_separation": 0.50, "knee_bend": 1.10, "stance_width": 0.60,
        "com_shift": 0.60, "wrist_height_contact": 1.00, "torso_lean": 1.20,
        "path_efficiency": 1.30,
    },
    "削球": {
        "peak_wrist_speed": 1.10, "swing_time": 1.00, "tempo_ratio": 0.80,
        "backswing_amplitude": 1.10, "follow_through": 1.10, "torso_twist_range": 1.10,
        "hip_shoulder_separation": 1.00, "knee_bend": 1.10, "stance_width": 0.70,
        "com_shift": 1.20, "wrist_height_contact": 0.80, "torso_lean": 0.80,
        "path_efficiency": 0.90,
    },
}

# 通用问题诊断（指标偏低 / 偏高）
METRIC_COACHING = {
    "peak_wrist_speed": {
        "low": ("挥拍速度不足，发力不集中", "放松前臂与手腕，触球瞬间加速收前臂，体会“鞭打”式发力"),
        "high": ("挥拍速度偏快，动作容易失控", "先降速保证命中率，再逐步加速，避免全程用力"),
    },
    "swing_time": {
        "low": ("挥拍过快，动作被压缩", "放慢节奏，把引拍、触球、随挥三段做完整"),
        "high": ("挥拍偏慢，节奏拖沓", "缩短引拍与随挥的多余等待，提高动作连贯性"),
    },
    "tempo_ratio": {
        "low": ("引拍太急，蓄力不充分", "引拍稍慢、稍大，触球瞬间再爆发"),
        "high": ("引拍偏慢，挥拍跟不上", "引拍与挥拍之间的过渡要连贯，不要停顿"),
    },
    "backswing_amplitude": {
        "low": ("引拍幅度不足，力量储备不够", "向后多让出半个身位，充分展开肩关节"),
        "high": ("引拍过大，容易被来球顶住", "缩小引拍半径，用身体重心带动而非大幅摆臂"),
    },
    "follow_through": {
        "low": ("随挥缺失，击球后急停", "击球后顺势前送，动作完整才不会掉球"),
        "high": ("随挥过长，还原慢", "随挥到眉心/左肩附近即可收住，立刻回到准备姿势"),
    },
    "torso_twist_range": {
        "low": ("转体不足，靠手臂单打", "用腰部带动手臂，引拍收腹、击球送髋"),
        "high": ("转体过量，动作容易散", "控制转体到约 45°，把力量集中在击球瞬间"),
    },
    "hip_shoulder_separation": {
        "low": ("髋肩分离不明显，发力链断开", "引拍时让肩膀比髋部多转 20-30°，形成扭转" ),
        "high": ("髋肩扭转过大，腰部负荷高", "适度降低扭转幅度，注意核心收紧保护腰椎"),
    },
    "knee_bend": {
        "low": ("屈膝不足，重心偏高", "降低重心到膝盖约 120-135°，脚掌踩实"),
        "high": ("下蹲过深，启动变慢", "适当抬高重心，保持能快速移动的准备姿态"),
    },
    "stance_width": {
        "low": ("站位过窄，下盘不稳", "双脚宽度略大于肩宽，前脚掌着地"),
        "high": ("站位过宽，横向移动受限", "收窄到 1.2-1.5 倍肩宽，保持灵活"),
    },
    "com_shift": {
        "low": ("重心转移不明显，力量只来自手臂", "击球前把重心压到持拍侧腿，触球时再蹬转送出去"),
        "high": ("重心晃动过大，回位变慢", "把重心转移控制在支撑面内，击球后迅速回中"),
    },
    "wrist_height_contact": {
        "low": ("击球点偏低，容易被顶", "迎前击球，把击球点提高到腰部以上"),
        "high": ("击球点偏高，压不住球", "降低引拍高度，在身体侧前方触球"),
    },
    "torso_lean": {
        "low": ("身体过于直立，压不住球", "上体稍前倾 10-20°，重心压在前脚掌"),
        "high": ("前倾过多，背部吃力", "保持脊柱中立，靠屈髋屈膝降重心而不是弯腰"),
    },
    "path_efficiency": {
        "low": ("挥拍轨迹偏绕，能量损耗大", "让球拍走更直接的弧线，减少多余的横向摆动"),
        "high": ("轨迹过于平直，缺乏包裹感", "增加一点弧线包裹，制造旋转"),
    },
}

# 每项指标的「专业做法」——不管是否达标都给出来。
# 这张表是本系统扮演"教练"的核心素材：区间只说明好不好，这里说明专业运动员是怎么做的。
PRO_REFERENCE = {
    "peak_wrist_speed":
        "专业选手不靠手臂单独发力：蹬地→转髋→送肩→前臂快速内收，四段加速叠加。"
        "峰值集中在触球前 0.05 秒的极短窗口内，其余阶段拍头是放松的。",
    "swing_time":
        "专业挥拍全程很短，因为引拍在来球过网时就已完成，击球点靠前，"
        "引拍、触球、随挥之间没有任何停顿，是一次连贯的加速过程。",
    "tempo_ratio":
        "节奏是明确的“慢—快”两段：引拍相对从容，把力量存起来；触球瞬间爆发。"
        "比值接近 1 说明两段用时均衡，不会有“抢”或“停”的感觉。",
    "backswing_amplitude":
        "专业选手让出空间靠的是转体与沉肩，不是把手往后拉。"
        "引拍结束时拍面在身体侧后方，肘部仍贴近身体，没有被“甩出去”。",
    "follow_through":
        "随挥是发力方向的结果，不是刻意多做一个动作。"
        "正手弧圈收在眉心或对侧肩附近，此时前臂已完全内收，重心已送到前脚。",
    "torso_twist_range":
        "髋和肩同向转动，由蹬地驱动，大约 45°。"
        "腰部单独扭、髋不动，是最常见的“只用手臂打球”的根源。",
    "hip_shoulder_separation":
        "引拍阶段肩膀比髋部多转 20–30°，形成躯干扭转蓄力；"
        "击球瞬间两者几乎同步还原，这股回弹力就是所谓“身体发力”。",
    "knee_bend":
        "专业选手的膝角常年在 120–135° 的“半蹲待发”状态，"
        "重心低但脚掌灵活，能随时蹬转，而不是深蹲后站起。",
    "stance_width":
        "站位约 1.3–1.6 倍肩宽，为左右蹬转留出空间。"
        "两脚前后略错开（持拍侧脚稍后），便于腰胯旋转。",
    "com_shift":
        "重心从持拍侧后腿蹬转传到前腿，位移量不大但方向明确，"
        "击球后立刻回到两脚之间，为下一板做准备。",
    "wrist_height_contact":
        "弧圈球在腰部到胸口高度、身体侧前方击球，抢在球的上升后期或高点，"
        "不等球下降到最低点——这是“迎前”意识的核心。",
    "torso_lean":
        "上体前倾 10–20°，配合屈膝形成稳定的三点支撑，"
        "注意是屈髋而不是弯腰，背部保持中立位。",
    "path_efficiency":
        "专业挥拍轨迹是一条内收的弧线，拍头走最短路径，"
        "没有多余的横向摆动或上下晃动，能量几乎全部作用在球上。",
}


# 动作专属补充建议（会与指标诊断一起展示）
ACTION_DRILLS = {
    "正手弧圈": [
        "多球练习：中台定点拉下旋，每组 20 球，专注“蹬地-转髋-收前臂”的顺序",
        "对镜空挥：慢速做 30 次完整弧圈动作，检查引拍高度与随挥终点",
        "橡皮筋阻力：固定一端，做转体收前臂的爆发练习，强化发力链",
    ],
    "正手攻球": [
        "近台快攻多球，强调迎前和击球点固定",
        "半台两点走位攻球，练习重心转换与还原",
    ],
    "反手推挡": [
        "反手对推 100 板不失误，稳定拍形与触球节奏",
        "加力推与减力挡交替，练习手感变化",
    ],
    "反手弧圈": [
        "反手拧拉多球，注意肘部为支点、前臂外展",
        "反手连续拉，强调每板还原到身前",
    ],
    "发球": [
        "同一抛球动作发出转与不转，隐蔽性训练",
        "定点发球：短球过网即落、长球到底线，各 30 个",
    ],
    "搓球": [
        "摆短与劈长交替练习，控制第一落点",
        "搓球转与不转变化，观察对手回球质量",
    ],
    "削球": [
        "中远台连续削球，稳定削球深度",
        "削中反攻衔接练习",
    ],
}

# 动作专属的关键指标重点提示
ACTION_FOCUS = {
    "正手弧圈": ["hip_shoulder_separation", "torso_twist_range", "peak_wrist_speed", "backswing_amplitude"],
    "正手攻球": ["wrist_height_contact", "path_efficiency", "peak_wrist_speed"],
    "反手推挡": ["path_efficiency", "wrist_height_contact", "tempo_ratio"],
    "反手弧圈": ["peak_wrist_speed", "hip_shoulder_separation", "wrist_height_contact"],
    "发球": ["wrist_height_contact", "path_efficiency", "knee_bend"],
    "搓球": ["torso_lean", "path_efficiency", "knee_bend"],
    "削球": ["com_shift", "backswing_amplitude", "follow_through"],
}

# 雷达图展示的 6 个核心维度（从指标聚合而来）
RADAR_AXES = [
    ("力量", ["peak_wrist_speed", "backswing_amplitude", "follow_through"]),
    ("转体", ["torso_twist_range", "hip_shoulder_separation"]),
    ("节奏", ["tempo_ratio", "swing_time"]),
    ("稳定", ["path_efficiency", "com_shift"]),
    ("下盘", ["knee_bend", "stance_width"]),
    ("击球点", ["wrist_height_contact", "torso_lean"]),
]


# ---------------------------------------------------------------------------
# 标准的来源
# ---------------------------------------------------------------------------
# 上面 RANGES 里的数字是"人工整理版"：来自教学规范，可读、可改、零数据即可用。
# 但它不是唯一来源——`calibrate.py` 可以从参考视频里实测出同一批指标的真实分布，
# 写成 ml_models/reference_profile.json，再由下面的 apply_profile() 覆盖到 RANGES 上。
#
# 覆盖是**就地改写**：scoring / baseline / trajectory / model 都是 `from .reference
# import RANGES`，拿到的是同一个 dict 对象，所以改一处，评分环、速度基准曲线、
# 轨迹基准全部跟着换，不需要在任何调用点加分支。
#
# RANGES_PRIOR 保存人工版原值，用在两个地方：
#   1) 校准报告里做「实测 vs 人工」的对照，能立刻看出哪个动作的区间不合理；
#   2) --reset 撤销校准后恢复现场。

import copy
import json
import os as _os

_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
PROFILE_PATH = _os.path.join(_PROJECT_ROOT, "ml_models", "reference_profile.json")

RANGES_PRIOR = copy.deepcopy(RANGES)
PROVENANCE = {}          # 动作 -> {"source", "n", "n_clips", "generated_at", "profile"}
ANCHOR_OVERRIDES = {}    # 动作 -> {"contact": [x,y], "back": [x,y,z], "follow": [x,y,z]}


def standard_info(action):
    """当前这个动作用的标准是哪来的——报告里要如实标出来。"""
    info = PROVENANCE.get(action)
    if info:
        return {"source": "measured", "label": "实测参考视频",
                "n": int(info.get("n") or 0),
                "n_clips": int(info.get("n_clips") or 0),
                "generated_at": info.get("generated_at") or ""}
    return {"source": "reference", "label": "教学规范整理", "n": 0, "n_clips": 0, "generated_at": ""}


def apply_profile(path=None, strict=False):
    """加载实测标准并覆盖到 RANGES / ANCHOR_OVERRIDES。

    读取失败时默认静默回退到人工版（strict=True 则抛错），
    因为一份写坏的标准文件不该让整个系统起不来。
    """
    path = path or PROFILE_PATH
    if not _os.path.exists(path):
        return False
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        if strict:
            raise
        print("[reference] 标准文件读取失败，回退到人工区间: %s" % exc)
        return False

    applied = 0
    for action, payload in (data.get("actions") or {}).items():
        if action not in RANGES or not isinstance(payload, dict):
            continue
        # 样本不足的动作只留档、不覆盖：宁可继续用人工区间，也不要用 3 板推出的标准
        if not payload.get("applied", True):
            continue
        ranges = payload.get("ranges") or {}
        for key, pair in ranges.items():
            if key not in RANGES[action] or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            lo, hi = float(pair[0]), float(pair[1])
            if not (lo < hi):
                continue
            RANGES[action][key] = (lo, hi)
        anchors = payload.get("anchors") or {}
        if anchors:
            ANCHOR_OVERRIDES[action] = {
                k: [float(v) for v in anchors[k]]
                for k in ("contact", "back", "follow") if k in anchors
            }
        PROVENANCE[action] = dict(payload, source="measured")
        applied += 1
    return applied > 0


def reset_profile(path=None, remove=True):
    """撤销实测标准，恢复人工区间（内存态）。

    remove=False 只清内存、保留磁盘文件——自检里要"先回到干净状态再验证加载"，
    不能顺手把待测的文件删掉。
    """
    path = path or PROFILE_PATH
    for action, ranges in RANGES_PRIOR.items():
        RANGES[action] = copy.deepcopy(ranges)
    PROVENANCE.clear()
    ANCHOR_OVERRIDES.clear()
    if remove and _os.path.exists(path):
        try:
            _os.remove(path)
        except OSError:
            pass
    return True


# 导入即生效：让 Flask / CLI / selftest 拿到的是同一套标准。
apply_profile()
