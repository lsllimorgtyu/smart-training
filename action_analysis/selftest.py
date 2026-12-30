"""合成数据自检：不依赖任何真实视频，验证特征/评分/模型链路是否正常。

用法: python -m action_analysis.selftest
"""

import sys

import numpy as np

from . import features, scoring
from .geometry import angle
from .model import ActionModel
from .pose import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE,
                   R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)

FPS = 30
DURATION = 3.0


def _rotate(point, center, deg):
    rad = np.radians(deg)
    c, s = np.cos(rad), np.sin(rad)
    v = np.array(point, dtype=float) - np.asarray(center, dtype=float)
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c]) + np.asarray(center, dtype=float)


def _wrist_path(progress):
    """正手弧圈的手腕轨迹：准备 -> 引拍 -> 挥拍 -> 随挥。

    每段的缓动方式不同，这一点决定了速度峰值落在哪儿：
      引拍段  减速进入引拍顶点（顶点处速度为零）
      挥拍段  一路加速到触球（触球处速度最大）
      随挥段  从触球起单调减速（随挥终点速度为零）
    早先四段都用对称缓动，最快的一瞬落在引拍中段、随挥比触球还快，
    与真实挥拍"在触球前后最快"正好相反，用它当夹具会把切分算法带偏。
    """
    keys = [
        (0.00, np.array([0.62, 0.52]), lambda k: k * (2.0 - k)),      # 起手：快出慢收
        (0.30, np.array([0.79, 0.62]), lambda k: k * k),              # 引拍 -> 触球：越挥越快
        (0.46, np.array([0.44, 0.47]), lambda k: k * (2.0 - k)),      # 触球 -> 随挥：越走越慢
        (0.62, np.array([0.30, 0.31]), lambda k: k * (2.0 - k)),      # 收拍回位
        (1.00, np.array([0.60, 0.50]), None),
    ]
    for (p0, v0, ease), (p1, v1, _nxt) in zip(keys, keys[1:]):
        if progress <= p1:
            k = (progress - p0) / max(p1 - p0, 1e-6)
            return v0 + (v1 - v0) * ease(k)
    return keys[-1][1]


def synthetize_pose(n_frames=None, action="正手弧圈"):
    """生成一段合成的正手弧圈姿态序列。"""
    n_frames = n_frames or int(FPS * DURATION)
    times = np.arange(n_frames) / float(FPS)
    frames = np.zeros((n_frames, 33, 4), dtype=np.float32)

    sh_mid = np.array([0.50, 0.38])
    hip_mid = np.array([0.50, 0.58])
    sw = 0.13

    for i, t in enumerate(times):
        progress = (t / DURATION) % 1.0
        # 挥拍阶段：进度 0.30~0.62
        swing = np.clip((progress - 0.30) / 0.32, 0.0, 1.0)
        twist = 28.0 - 60.0 * swing
        crowd = 1.0 + 0.05 * np.sin(progress * 6.28)

        l_sh = _rotate(sh_mid + np.array([-sw / 2.0, 0.0]), sh_mid, twist)
        r_sh = _rotate(sh_mid + np.array([sw / 2.0, 0.0]), sh_mid, twist * 0.92)
        l_hip = _rotate(hip_mid + np.array([-0.05, 0.0]), hip_mid, twist * 0.35)
        r_hip = _rotate(hip_mid + np.array([0.05, 0.0]), hip_mid, twist * 0.35)

        wrist = _wrist_path(progress)
        elbow = (r_sh + wrist) / 2.0 + np.array([0.015, 0.035])

        l_wrist = l_sh + np.array([-0.06, 0.16])
        l_elbow = (l_sh + l_wrist) / 2.0 + np.array([-0.03, 0.01])

        l_ankle = np.array([0.435, 0.86])
        r_ankle = np.array([0.575, 0.86])
        l_knee = (l_hip * 0.5 + l_ankle * 0.5) + np.array([-0.03, 0.0]) * crowd
        r_knee = (r_hip * 0.5 + r_ankle * 0.5) + np.array([0.03, 0.0]) * crowd

        def put(idx, p, vis=1.0):
            frames[i, idx, 0] = p[0]
            frames[i, idx, 1] = p[1]
            frames[i, idx, 2] = 0.0
            frames[i, idx, 3] = vis

        put(L_SHOULDER, l_sh)
        put(R_SHOULDER, r_sh)
        put(NOSE, sh_mid + np.array([0.0, -0.15]), vis=1.0)
        frames[i, NOSE, 2] = -0.09   # 面向镜头（正面机位）：面朝方向落在 z 轴上
        put(L_ELBOW, l_elbow)
        put(R_ELBOW, elbow)
        put(L_WRIST, l_wrist)
        put(R_WRIST, wrist)
        put(L_HIP, l_hip)
        put(R_HIP, r_hip)
        put(L_KNEE, l_knee)
        put(R_KNEE, r_knee)
        put(L_ANKLE, l_ankle)
        put(R_ANKLE, r_ankle)

    return {
        "frames": frames,
        "valid": np.ones(n_frames, dtype=bool),
        "times": times,
        "frame_indices": np.arange(n_frames),
        "fps": FPS,
        "stride": 1,
        "width": 1280,
        "height": 720,
        "total_frames": n_frames,
        "duration": DURATION,
    }


def run():
    ok = True
    seq = synthetize_pose()
    result = features.extract(seq)

    print("1) 特征提取:", "通过" if result.get("ok") else "失败")
    if not result.get("ok"):
        print("   原因:", result.get("reason"))
        return 1

    metrics = result["metrics"]
    print("   %-22s %s" % ("指标", "数值"))
    for key in features.METRIC_KEYS:
        value = metrics.get(key)
        print("   %-22s %-10s %s" % (features.METRIC_LABELS[key], round(value, 3), features.METRIC_UNITS[key]))
        if value is None or not np.isfinite(value):
            ok = False

    phases = result["phases"]
    print("2) 挥拍分段:", "通过" if len(phases) == 4 else "失败", [p["name"] for p in phases])
    ok = ok and len(phases) == 4

    report = scoring.build_report(metrics, "正手弧圈")
    print("3) 评分:", "通过" if 0 <= report["overall"] <= 100 else "失败",
          "总分 %.1f (%s)" % (report["overall"], report["rating"]))
    print("   雷达:", {a["name"]: a["score"] for a in report["radar"]})
    print("   问题数:", len(report["issues"]), "| 训练建议数:", len(report["drills"]))
    ok = ok and 0 <= report["overall"] <= 100 and len(report["issues"]) >= 0

    model = ActionModel()
    pred = model.predict(metrics)
    print("4) 模型推理:", "通过" if pred.get("label") else "失败",
          "-> %s (%.0f%%, source=%s)" % (pred["label"], pred["confidence"] * 100, pred["source"]))
    ok = ok and bool(pred.get("label"))

    # 数值合理性断言
    checks = [
        ("挥拍时长在 0.15~1.2s", 0.15 <= metrics["swing_time"] <= 1.2),
        ("屈膝角度在 80~180°", 80 <= metrics["knee_bend"] <= 180),
        ("站位宽度在 0.3~3 身宽", 0.3 <= metrics["stance_width"] <= 3.0),
        ("轨迹效率在 0~1", 0.0 <= metrics["path_efficiency"] <= 1.0),
        ("关键帧索引有效", result["frame_window"]["contact"] < seq["total_frames"]),
    ]
    print("5) 数值合理性:")
    for name, passed in checks:
        print("   %-28s %s" % (name, "通过" if passed else "失败"))
        ok = ok and passed

    # 6) 多主体锁定：两个人出现在不同横向位置时，应锁定帧数更多的那一侧
    from . import subject as subject_mod
    n = 120
    fr = np.zeros((n, 33, 4), dtype=np.float32)
    fr[:80, L_SHOULDER, 0], fr[:80, R_SHOULDER, 0] = 0.25, 0.31   # 左侧选手 80 帧
    fr[80:, L_SHOULDER, 0], fr[80:, R_SHOULDER, 0] = 0.66, 0.72   # 右侧选手 40 帧
    fr[:, :, 3] = 1.0
    mask, info = subject_mod.select(fr, np.ones(n, dtype=bool), "auto")
    lock_ok = info["locked"] == "left" and int(mask.sum()) == 80 and info["multi_person"]
    print("6) 多人主体锁定:", "通过" if lock_ok else "失败",
          "锁定=%s 命中帧=%d 覆盖率=%.0f%%" % (info["locked"], int(mask.sum()), info["coverage"] * 100))
    ok = ok and lock_ok

    # 7) 专业基准曲线对比：与基准一致的曲线应拿高分且不提意见，
    #    节奏被明显拉长时必须点出"引拍慢"。
    from . import baseline
    params = baseline._params("正手弧圈")

    def _synthetic(back, fwd):
        # 速度峰值必须落在 contact 上——真实链路里击球点就是这么定义的，
        # 否则"节奏"这一项根本比不出来。
        total = back + fwd
        gu, gbase, _uc = baseline.template_curve("正手弧圈", baseline.GRID, back / total)
        return {
            "metrics": {"swing_time": total, "tempo_ratio": back / fwd,
                        "wrist_height_contact": params["contact_height"]},
            "series": {"t": list(gu * total), "speed": list(gbase),
                       "contact_t": back},
        }

    exact = baseline.compare(_synthetic(params["back_time"], params["forward_time"]), "正手弧圈")
    steady_ok = bool(exact) and exact["match"] >= 95 and not exact["deviations"]

    slow = baseline.compare(_synthetic(params["back_time"] * 1.6, params["forward_time"]), "正手弧圈")
    slow_ok = (bool(slow) and slow["match"] < 88
               and any("引拍" in d["phase"] and "慢" in d["title"] for d in slow["deviations"]))

    live = baseline.compare(result, "正手弧圈")
    live_ok = bool(live) and 0 <= live["match"] <= 100 and len(live["u"]) == len(live["actual"])

    print("7) 基准曲线对比:", "通过" if (steady_ok and slow_ok and live_ok) else "失败",
          "| 等于基准 %.0f%%/偏差%d | 引拍拉长 %.0f%%/%s | 真实姿态 %.0f%%"
          % (exact["match"] if exact else -1, len(exact["deviations"]) if exact else -1,
             slow["match"] if slow else -1,
             "已提示" if slow_ok else "未提示",
             live["match"] if live else -1))
    ok = ok and steady_ok and slow_ok and live_ok

    # 8) 轨迹空间对比：参考轨迹原样喂回应满分且不提意见；
    #    把引拍终点抬高后必须点出"引拍偏高"。
    from . import trajectory
    c_pt, b_pt, f_pt = trajectory._params("正手弧圈")
    ref_curve = trajectory._catmull([b_pt, c_pt, f_pt], 120)
    idx = int(np.argmin(np.linalg.norm(ref_curve - c_pt, axis=1)))
    # 与 features.extract 的约定一致：contact_u 是**帧序号占比**，不是弧长占比。
    # 用弧长占比会让 contact 索引偏出好几格，凭空多出一条"击球点跑偏"的偏差。
    frac = float(idx) / max(ref_curve.shape[0] - 1, 1)

    def _traj_feat(back_point):
        pts = trajectory._catmull([back_point, c_pt, f_pt], 120)
        return {"metrics": {}, "series": {"trajectory": {
            "points": pts.tolist(), "contact_u": frac, "depth": 0.85,
            "planar": 1.0, "view": "侧视机位"}}}

    same = trajectory.compare(_traj_feat(b_pt), "正手弧圈")
    raised_back = b_pt.copy()
    raised_back[2] += 0.45
    raised = trajectory.compare(_traj_feat(raised_back), "正手弧圈")
    live_traj = trajectory.compare(result, "正手弧圈")

    traj_ok = (bool(same) and same["match"] >= 95 and not same["deviations"]
               and bool(raised) and raised["match"] < 85
               and any("引拍" in d["phase"] and "高" in d["title"] for d in raised["deviations"])
               and bool(live_traj) and 0 <= live_traj["match"] <= 100)

    print("8) 轨迹空间对比:", "通过" if traj_ok else "失败",
          "| 等于基准 %.0f%%/偏差%d | 引拍抬高 %.0f%%/%s | 真实姿态 %s"
          % (same["match"] if same else -1, len(same["deviations"]) if same else -1,
             raised["match"] if raised else -1,
             "已提示" if raised and any("引拍" in d["phase"] for d in raised["deviations"]) else "未提示",
             ("%.0f%%" % live_traj["match"]) if live_traj else "无数据"))
    ok = ok and traj_ok

    # 9) 标准校准：实测样本应生成一份可用区间，写盘后能覆盖到评分/曲线链路，
    #    撤销后必须完全回到人工区间。
    import os
    import tempfile

    from . import calibrate, reference

    base_samples, _rate = features.extract_samples(synthetize_pose(n_frames=int(FPS * DURATION * 4)))
    rng = np.random.default_rng(7)
    fitted_input = []
    for rep in range(3):
        for sample in base_samples:
            jittered = {k: float(v) * (1.0 + rng.normal(0.0, 0.05))
                        for k, v in sample["metrics"].items()}
            fitted_input.append(dict(sample, metrics=jittered, clip="c%d" % rep))

    payload = calibrate.fit_action("正手弧圈", fitted_input, 3)
    ranges_ok = (payload["applied"]
                 and len(payload["ranges"]) >= len(features.METRIC_KEYS) - 2
                 and all(lo < hi for lo, hi in payload["ranges"].values())
                 and all(s["width_vs_prior"] >= calibrate.MIN_WIDTH_RATIO - 0.01
                         for s in payload["stats"].values())
                 # 偏离过大必须被挑出来而不是悄悄覆盖
                 and all(k in payload["suspect"] for k, s in payload["stats"].items()
                         if s["suspect"]))

    tmpdir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmpdir, "profile.json")
    calibrate.save_profile({"version": 1, "generated_at": "selftest",
                            "actions": {"正手弧圈": payload}}, tmp_path)
    reference.reset_profile(tmp_path, remove=False)
    apply_ok = reference.apply_profile(tmp_path)
    from . import baseline as _bl
    measured_peak = (payload["ranges"]["peak_wrist_speed"][0]
                     + payload["ranges"]["peak_wrist_speed"][1]) / 2.0
    curve_follows = abs(_bl._params("正手弧圈")["peak"] - measured_peak) < 0.05
    info = reference.standard_info("正手弧圈")
    live_ok = apply_ok and curve_follows and info["source"] == "measured" and info["n"] == len(fitted_input)

    reference.reset_profile(tmp_path)
    # 先判"是否回到人工区间"，再把外部真实环境（可能已校准过）恢复回来。
    # 顺序反了的话，机器上一旦存在实测标准，这项自检就会误报失败。
    restored = reference.RANGES["正手弧圈"] == reference.RANGES_PRIOR["正手弧圈"]
    reference.apply_profile()

    calib_ok = bool(ranges_ok and live_ok and restored and base_samples)
    print("9) 标准校准:", "通过" if calib_ok else "失败",
          "| %d 板/%d 段 -> 覆盖 %d 项 | 生效 %s | 曲线同步 %s | 撤销复原 %s"
          % (payload["n"], payload["n_clips"], len(payload["ranges"]),
             "是" if apply_ok else "否", "是" if curve_follows else "否",
             "是" if restored else "否"))
    ok = ok and calib_ok

    # 10) 遮挡感知：把一段合成序列的右腿“collapse”到左腿位置（模拟被球台挡住后
    #     MediaPipe 把腿贴到另一条腿上），应判定该段下肢不可信、对应指标不计分、
    #     补全后骨长恢复且标记为 estimated。
    from . import occlusion

    occ_seq = synthetize_pose()
    collapse = slice(20, 61)
    occ_seq["frames"][collapse, R_KNEE] = occ_seq["frames"][collapse, L_KNEE]
    occ_seq["frames"][collapse, R_ANKLE] = occ_seq["frames"][collapse, L_ANKLE]
    occ_seq["frames"][collapse, R_KNEE, 3] = 0.9
    occ_seq["frames"][collapse, R_ANKLE, 3] = 0.9
    occ = occlusion.assess(occ_seq)
    occlusion.repair(occ_seq, occ)
    sw_occ, _dr = features.extract_swings(occ_seq, max_swings=2)
    cov_occ = occlusion.window_coverage(occ, sw_occ[0]["window"], "right") if sw_occ else {"legs": 0}
    unavail = occlusion.unavailable_metrics(cov_occ)
    rep_occ = scoring.build_report(sw_occ[0]["metrics"] if sw_occ else {}, "正手弧圈",
                                   unavailable=unavail) if sw_occ else {"per_metric": {}, "unmeasured": {}}
    # 补全后右踝与左踝应重新分开，右腿骨长回到参考附近
    iso_occ = features._isotropic(occ_seq)
    frame_probe = 40
    ikn, iank = iso_occ[frame_probe, R_KNEE, :2], iso_occ[frame_probe, R_ANKLE, :2]
    ihp = iso_occ[frame_probe, R_HIP, :2]
    thigh_len = float(np.linalg.norm(ikn - ihp))
    shank_len = float(np.linalg.norm(iank - ikn))
    ref_t, ref_s = occ["refs"]["thigh"], occ["refs"]["shank"]
    est_ok = bool(occ_seq["estimated"][frame_probe, R_ANKLE])
    bone_ok = (abs(thigh_len - ref_t) / ref_t < 0.2) and (abs(shank_len - ref_s) / ref_s < 0.2)
    sep_ok = float(np.linalg.norm(iso_occ[frame_probe, R_ANKLE, :2] - iso_occ[frame_probe, L_ANKLE, :2])) > 0.02
    gate_ok = ("knee_bend" in unavail and "stance_width" in unavail
               and len(rep_occ["per_metric"]) == len(features.METRIC_KEYS) - len(unavail)
               and all(k in rep_occ["unmeasured"] for k in unavail))
    occ_ok = (occ["coverage"]["legs"] < 0.8 and est_ok and bone_ok and sep_ok and gate_ok)
    print("10) 遮挡感知与补全:", "通过" if occ_ok else "失败",
          "| 腿部可信帧 %.0f%% | 未测 %d 项 %s | 补全后右腿骨长 %.1f/%.1f 身宽(参考 %.1f/%.1f) | 标记推断 %s"
          % (occ["coverage"]["legs"] * 100, len(unavail), "/".join(unavail.keys()),
             thigh_len * 100, shank_len * 100, ref_t * 100, ref_s * 100, "是" if est_ok else "否"))
    ok = ok and occ_ok

    print("\n结果:", "全部通过 ✅" if ok else "存在失败项 ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
