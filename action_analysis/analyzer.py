"""端到端动作分析：视频 -> 姿态 -> 按动作切分 -> 每板指标/评分 -> 对照关键帧。"""

import os
import shutil
import uuid

import cv2
import numpy as np

from . import baseline, features, occlusion, scoring, standard_pose, subject, trajectory
from .geometry import to_python
from .model import ActionModel
from .pose import L_SHOULDER, R_SHOULDER, PoseExtractor, draw_skeleton

_ANALYZER = None

# 两遍分析：第一遍粗扫定位"是哪一板"，第二遍把击球点前后各一秒按 stride=1
# 重取一次。粗扫在 stride=2 下一板球只剩 6 个采样点，速度谷底根本定位不出来，
# 切出来的窗口会跨两板（实测重心转移算出 3.67 身宽——人不可能在一板球里
# 横移一米二）。重取一秒多只多花十几帧，粗扫那部分成本不变。
FINE_BACK = 1.0
FINE_FWD = 1.0

# 一条视频最多出多少个「逐动作报告」。每个动作 3 张对照关键帧，
# 太多会让报告页与推理耗时都失控；超出的动作只在 swings_detected 里计数。
MAX_SWING_REPORTS = 8

# 一个连贯动作最多 3 个关键帧：引拍 / 击球 / 随挥
KEYFRAME_SLOTS = (("back", "引拍"), ("contact", "击球"), ("follow", "随挥"))

FONT_CANDIDATES = [
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _load_font(size=22):
    try:
        from PIL import ImageFont
        for path in FONT_CANDIDATES:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    continue
    except Exception:
        pass
    return None


def _caption(image, text, color=(255, 255, 255)):
    """在图片左上角写中文标题（无中文字体时自动跳过）。"""
    font = _load_font(int(image.shape[0] * 0.035))
    if font is None:
        return image
    try:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.rectangle([0, 0, int(image.shape[1] * 0.42), int(image.shape[0] * 0.075)],
                       fill=(10, 14, 23))
        draw.text((14, 6), text, font=font, fill=(255, 138, 61))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return image


def data_confidence(detection_rate, pred, action_type=None):
    """计算「这次分析结果有多可信」。

    分两种情形，因为两者的依赖完全不同：

    - 用户手动选了动作类型：评分、教练建议、参考区间全部走规则比对，
      分类器只作为交叉参考展示。此时可信度应由**姿态数据质量**主导，
      不能被「分类器猜得不一样」拖低，否则没有训练数据时结果会系统性偏低。
    - 用户没选动作：整条链路依赖自动识别，模型置信度理应占主导。

    :param detection_rate: 姿态检出率（0-1）
    :param pred: ActionModel.predict 的返回字典
    :param action_type: 用户在界面上选定的动作名，未选则为 None
    :return: 0.05 ~ 0.99 之间的可信度
    """
    detection_rate = float(detection_rate or 0.0)
    proba = (pred or {}).get("proba") or {}
    pred_label = (pred or {}).get("label")
    pred_conf = float((pred or {}).get("confidence") or 0.0)

    if action_type:
        if pred_label == action_type:
            agreement = 1.0
        else:
            # 分类器不认同用户的选择时，看它给该动作留了多少概率，
            # 但给一个下限，避免「基线模型没见过这类动作」把可信度打到最低。
            support = float(proba.get(action_type, 0.0) or 0.0)
            agreement = min(0.85, max(0.35, support))
        confidence = 0.82 * detection_rate + 0.18 * agreement
    else:
        confidence = 0.45 * detection_rate + 0.55 * pred_conf

    return float(np.clip(confidence, 0.05, 0.99))


def _shoulder_center_x(frames):
    """每帧肩中点横坐标（已归一化到 0-1 的画面宽度）。"""
    return ((frames[:, L_SHOULDER, 0] + frames[:, R_SHOULDER, 0]) / 2.0).astype(float)


def _coarse_anchor(seq, feat):
    """粗扫里锁定对象在击球点前后的肩中点横向位置。

    粗扫的 valid 已经过主体选择，只含被分析对象；第二遍截取的短片段
    用这个位置认人，防止 MediaPipe 重新起跟踪后锁到对手身上。
    """
    frames = seq.get("frames")
    valid = np.asarray(seq.get("valid"), dtype=bool)
    if frames is None or not valid.any():
        return None
    xs = _shoulder_center_x(frames)
    times = np.asarray(seq.get("times"), dtype=float)
    t_contact = (feat.get("window") or {}).get("t_contact")
    if t_contact is not None and times.size == valid.size:
        near = valid & (np.abs(times - float(t_contact)) <= 1.5)
        if int(near.sum()) >= 4:
            valid = near
    vals = xs[valid]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def _save_compare_keyframes(video_path, frame_indices, out_dir, prefix, dominant,
                            action_type, extractor, roi, std_result, seq=None):
    """为单个动作保存最多 3 张「你的动作（黄）| 标准位置（绿）」对照关键帧。

    左图就是报告一直输出的那种关键帧（同帧检测 + 黄色骨架），右图是同一帧
    原图的复制、只叠加绿色标准位骨架；标准位不可用时退化为单张黄色关键帧。
    返回 [{"slot","label","file","deltas","notes"}]。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    # 优先用分析时那一帧的检测结果画黄色骨架，保证左图和评分是同一个人的同一次检测；
    # 单帧重新检测可能锁到画面里的其他人（尤其是双人对拉时）。
    pos_of = {}
    if seq is not None and seq.get("frame_indices") is not None:
        for pos, fi in enumerate(seq["frame_indices"]):
            pos_of[int(fi)] = pos
    saved = []
    try:
        for slot, caption in KEYFRAME_SLOTS:
            frame_idx = frame_indices.get(slot)
            if frame_idx is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
            ok, frame = cap.read()
            if not ok:
                continue
            # 与历史关键帧保持一致：宽度压到 900 像素以内
            max_w = 900
            if frame.shape[1] > max_w:
                scale = max_w / float(frame.shape[1])
                frame = cv2.resize(frame, (max_w, int(frame.shape[0] * scale)))
            raw = frame.copy()

            left = frame.copy()
            lms = None
            pos = pos_of.get(int(frame_idx))
            if pos is not None and bool(seq["valid"][pos]):
                lms = seq["frames"][pos]
            elif pos is None and seq is None:
                try:
                    lms = extractor.process_frame(left, roi)
                except Exception:
                    lms = None
            est = None
            if pos is not None and seq is not None and seq.get("estimated") is not None:
                est = seq["estimated"][pos]
            if lms is not None:
                left = draw_skeleton(left, lms, dominant_side=dominant, estimated=est)

            std_slot = None
            if std_result and (std_result.get("slots") or {}).get(slot):
                std_slot = std_result["slots"][slot]
            if std_slot is not None:
                try:
                    parts = std_slot.get("parts") or {}
                    skipped = std_slot.get("skipped") or []
                    if skipped:
                        footer_note = "遮挡提示：%s 本帧未标定（结果不计入对应评分）；灰虚线为按相邻可见帧补全的推断姿态，白箭头＝你→标准 的位移。" % "、".join(skipped)
                    elif est is not None and np.any(est):
                        footer_note = "灰虚线＝遮挡补全的推断关节（不参与评分）；白箭头＝你的关节指向标准位置的位移。"
                    else:
                        footer_note = "白箭头＝你的关节指向标准位置的位移；实线绿＝标准位。"
                    out_img = standard_pose.compose_compare(
                        left, raw, std_slot["std"], dominant, caption, std_slot.get("deltas"),
                        user_points=std_slot.get("user"), parts=parts,
                        footer_note=footer_note)
                    deltas = std_slot.get("deltas") or []
                    notes = std_slot.get("notes") or []
                except Exception:
                    out_img = _caption(left, "%s · %s" % (action_type, caption))
                    deltas, notes = [], []
            else:
                out_img = _caption(left, "%s · %s" % (action_type, caption))
                deltas, notes = [], []

            name = "%s%s.jpg" % (prefix, slot)
            cv2.imwrite(os.path.join(out_dir, name), out_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved.append({
                "slot": slot,
                "label": caption,
                "file": name,
                "deltas": deltas,
                "notes": notes,
                "skipped": list((std_slot or {}).get("skipped") or []),
                "parts": (std_slot or {}).get("parts") or {},
                "clamped": bool((std_slot or {}).get("clamped")),
            })
    finally:
        cap.release()
    return saved


def _swing_evaluation(report, summary):
    """一句话动作评价：达标项数 + 最弱项与得分 + 主要问题 + 遮挡未测项数。"""
    per_metric = report.get("per_metric") or {}
    n_unmeasured = len(report.get("unmeasured") or {})
    if not per_metric:
        return "可测指标不足（%s），请调整机位让身体完整入镜后重拍" % (
            summary or "遮挡过重")
    good = sum(1 for info in per_metric.values() if float(info.get("score") or 0) >= 85)
    weakest = report.get("weakest") or {}
    head = "%d/%d 项达 85 分" % (good, len(per_metric))
    if n_unmeasured:
        head += "（%d 项遮挡未测）" % n_unmeasured
    if weakest:
        head += "，最弱：%s %.1f 分" % (weakest.get("label") or weakest.get("metric"),
                                      float(weakest.get("score") or 0))
    if summary:
        return "%s。%s" % (head, summary)
    return head + "。动作整体规范，继续保持"


class StrokeAnalyzer:
    """动作分析器。进程内复用，避免重复加载模型。"""

    def __init__(self, model_dir="ml_models", chart_root="uploads/analysis_charts"):
        self.model_dir = model_dir
        self.chart_root = chart_root
        self.model = ActionModel(model_dir)
        self._extractor = None

    def _get_extractor(self):
        if self._extractor is None:
            self._extractor = PoseExtractor(
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        return self._extractor

    @property
    def model_info(self):
        meta = dict(self.model.metadata or {})
        meta["available"] = self.model.available
        if not meta:
            meta["note"] = "未找到训练好的模型，当前使用专业模板匹配兜底"
        return meta

    def _fine_pass(self, video_path, seq, feat, roi, subject_info):
        """在粗扫选中的击球点附近重取一段，用高帧序列把窗口切准。

        粗扫的用途只是"定位是哪一板"；窗口有多长、引拍到哪儿、随挥收到哪儿
        需要更高的时间分辨率。第二遍失败或质量更差时返回 None，
        调用方继续用粗扫结果——宁可粗一点，也不能因为第二遍出错让报告失败。

        返回 (特征字典, 第二遍的姿态序列)；特征字典里 window 的索引是相对
        第二遍序列的下标，frame_window 仍是视频里的绝对帧号。
        """
        fw = feat.get("frame_window") or {}
        contact = fw.get("contact")
        hint = (feat.get("window") or {}).get("t_contact")
        if contact is None or hint is None or int(seq.get("stride") or 1) <= 1:
            return None

        fps = float(seq.get("fps") or 30.0)
        start = max(0, int(contact) - int(round(FINE_BACK * fps)))
        end = int(contact) + int(round(FINE_FWD * fps))

        # 第二遍要认准粗扫锁定的那个人的位置。注意**不能**改裁剪区：换 roi 等于
        # 换了检测行为，结果会整个跑偏；保持同样的裁剪，只把"粗扫锁在哪个横向
        # 位置"告诉主体选择。锚点优先取粗扫里击球点附近的肩中点，取不到时再
        # 退回多人聚类的中心。
        hint_center = _coarse_anchor(seq, feat)
        if hint_center is None:
            centers = (subject_info or {}).get("centers")
            if (subject_info or {}).get("multi_person") and centers:
                locked = subject_info.get("locked")
                if locked == "left":
                    hint_center = min(centers)
                elif locked == "right":
                    hint_center = max(centers)

        # 画面里可能还有对手：精扫时把检测区域收到锁定对象所在的一侧。
        # 不裁的话，MediaPipe 在新片段首帧常会先抓到更"显眼"的对手并一路跟下去；
        # 贴近画面中线时不裁，免得把被分析者切掉一半。
        fine_roi = roi
        if roi == "auto" and hint_center is not None:
            if hint_center <= 0.42:
                fine_roi = "left"
            elif hint_center >= 0.58:
                fine_roi = "right"

        extractor = self._get_extractor()
        try:
            extractor._reset_tracking()   # 跳帧重取，旧的跟踪状态已经接不上
            fine = extractor.extract(video_path, stride=1, max_frames=end - start + 1,
                                     roi=fine_roi, start_frame=start, end_frame=end)
            mask, fine_info = subject.select(fine["frames"], fine["valid"], roi,
                                             hint_center=hint_center)
        except Exception:
            return None

        # 锚点附近几乎没有帧：这一遍锁到的是画面里的另一个人（双人对拉时
        # MediaPipe 重新起跟踪后很容易跟到对手），整遍作废、退回粗扫结果。
        if hint_center is not None:
            kept = int(np.asarray(mask, dtype=bool).sum())
            if kept < max(6, int(0.25 * int(np.asarray(fine["valid"], dtype=bool).sum()))):
                return None

        fine["valid"] = np.asarray(fine["valid"], dtype=bool) & mask
        # 精扫片段同样做遮挡判定与补全：否则第二遍会拿被挡住的腿去算膝角
        occ_fine = occlusion.assess(fine)
        occlusion.repair(fine, occ_fine)
        out = features.extract(fine, contact_hint=float(hint))
        if not out.get("ok"):
            return None
        # 粗扫过关、第二遍反而不过关：说明这一板本身有问题，保留粗扫的判断。
        # 两边都不过关时用第二遍——分辨率更高，结果只会更准，不会更差。
        if not out.get("quality_ok") and feat.get("quality_ok"):
            return None
        if fine_info.get("multi_person") or fine_info.get("hinted"):
            out["subject"] = fine_info
        return out, fine

    def analyze(self, video_path, action_type=None, stride=3, max_frames=560,
                save_frames=True, progress=None, roi="auto"):
        """分析一段视频，返回可直接 JSON 序列化的结果字典。

        流程：整段按挥拍峰切成多个动作 → 每个动作单独精扫、评分、评价，
        并生成最多 3 张「你的动作 | 标准位置」对照关键帧；最后汇总为视频级
        均分与平均指标。顶层保留 score / per_metric / curve / trajectory 等
        兼容字段（对应最佳动作或均值），逐动作明细在 ``swings`` 里。

        roi: auto / left / right / center —— 画面里有两个人时用它指定分析对象
        """
        if not os.path.exists(video_path):
            return {"ok": False, "reason": "视频文件不存在"}

        try:
            seq = self._get_extractor().extract(
                video_path, stride=stride, max_frames=max_frames,
                on_progress=progress, roi=roi
            )
        except Exception as exc:
            return {"ok": False, "reason": "姿态提取失败：%s" % exc}

        # 画面中有多人时，锁定同一个被分析对象，避免分析到对手身上
        mask, subject_info = subject.select(seq["frames"], seq["valid"], roi)
        seq["valid"] = np.asarray(seq["valid"], dtype=bool) & mask

        # 遮挡感知：逐帧判断肢体链可信度，并用同一段视频的可见帧补全被挡部位
        occ = occlusion.assess(seq)
        occlusion.repair(seq, occ)

        # 按动作切分：每个质量合格的挥拍峰都是一次独立动作
        swings_feat, detection_rate = features.extract_swings(
            seq, max_swings=MAX_SWING_REPORTS)
        if not swings_feat:
            reason = "未检测到明显的挥拍动作。请拍摄包含完整挥拍过程的短视频（3-10 秒、全身入镜、机位固定）"
            if subject_info.get("multi_person"):
                reason += "（画面中检测到多人，可尝试在上传时指定「分析对象」为左侧或右侧）"
            return {
                "ok": False,
                "reason": reason,
                "detection_rate": round(float(detection_rate), 3),
                "subject": subject_info,
            }

        passing = [s for s in swings_feat if s.get("quality_ok")]
        if passing:
            chosen = passing
        else:
            # 一板都不过质量门时，退一步只保留峰值最强的那一板，结果里标 quality_ok=False
            chosen = [max(swings_feat, key=lambda s: float(s.get("peak") or 0.0))]
        chosen = chosen[:MAX_SWING_REPORTS]
        chosen.sort(key=lambda s: float(s["window"]["t_contact"]))

        asset_id, asset_dir = None, None
        if save_frames:
            asset_id = uuid.uuid4().hex[:12]
            asset_dir = os.path.join(self.chart_root, asset_id)
            os.makedirs(asset_dir, exist_ok=True)

        swing_reports = []
        for k, coarse_feat in enumerate(chosen, 1):
            used_seq = seq
            feat = coarse_feat
            two_pass = False
            refined = self._fine_pass(video_path, seq, coarse_feat, roi, subject_info)
            if refined:
                # 检出率要按整段视频算，不能换成第二遍那一秒多的比例
                feat, fine_seq = refined
                feat["detection_rate"] = detection_rate
                used_seq = fine_seq
                two_pass = True

            metrics = feat["metrics"]
            pred = self.model.predict(metrics)
            label = action_type or pred["label"]

            # 遮挡门控：窗口内可信帧不足的部位，对应指标不参与评分，避免把估计值当测量值
            coverage = occlusion.window_coverage(
                used_seq.get("occlusion"), feat.get("window"),
                feat.get("dominant") or "right")
            unavailable = occlusion.unavailable_metrics(coverage)
            report = scoring.build_report(metrics, label, unavailable=unavailable)
            cautions = occlusion.metric_cautions(coverage)
            for _k, _info in report["per_metric"].items():
                if _k in cautions:
                    _info["caution"] = cautions[_k]

            # 指标级评分之外，再逐点叠合专业基准速度剖面，
            # 把"哪一项弱"细化为"慢在哪一段、早了还是晚了多少"
            curve, curve_error = None, None
            try:
                curve = baseline.compare(feat, label)
            except Exception as exc:  # 曲线对比失败不影响整份报告
                curve_error = str(exc)

            # 速度剖面管时序，轨迹对比管空间：
            # 拍子走的是哪条线、在身体哪个位置碰到球、收到哪里停。
            traj, traj_error = None, None
            try:
                traj = trajectory.compare(feat, label)
            except Exception as exc:
                traj_error = str(exc)

            confidence = data_confidence(float(feat["detection_rate"]), pred, action_type)

            # 标准位骨架（左黄右绿对照图的右半张）；失败不影响评分与报告
            std = None
            try:
                std = standard_pose.solve(used_seq, feat, label)
            except Exception:
                std = None

            keyframes = []
            if save_frames and asset_dir:
                fw = feat.get("frame_window") or {}
                try:
                    keyframes = _save_compare_keyframes(
                        video_path, fw, asset_dir, "swing%d_" % k,
                        feat.get("dominant", "right"), label,
                        self._get_extractor(), roi, std, seq=used_seq,
                    )
                except Exception:
                    keyframes = []

            issues = report["issues"]
            summary = "；".join(i["problem"] for i in issues[:3]) or "动作整体规范，继续保持"

            winfo = feat.get("window") or {}
            sw = {
                "index": k,
                "label": "第 %d 板" % k,
                "time": {
                    "start": round(float(winfo.get("t_back") or 0.0), 2),
                    "contact": round(float(winfo.get("t_contact") or 0.0), 2),
                    "end": round(float(winfo.get("t_follow") or 0.0), 2),
                },
                "frames": {
                    "back": feat.get("frame_window", {}).get("back"),
                    "contact": feat.get("frame_window", {}).get("contact"),
                    "follow": feat.get("frame_window", {}).get("follow"),
                },
                "action": {
                    "type": label,
                    "predicted": pred["label"],
                    "confidence": round(float(pred["confidence"]), 3),
                    "proba": pred["proba"],
                    "source": pred["source"],
                    "auto_detected": action_type is None,
                },
                "confidence": round(float(confidence), 3),
                "quality": feat.get("quality", {}),
                "quality_ok": bool(feat.get("quality_ok", False)),
                "two_pass": two_pass,
                "metrics": {key: round(float(v), 3) for key, v in metrics.items()},
                "per_metric": report["per_metric"],
                "unmeasured": report.get("unmeasured") or {},
                "occlusion": {"coverage": coverage, "unavailable": list(unavailable.keys())},
                "score": report["overall"],
                "rating": report["rating"],
                "radar": report["radar"],
                "standard": report.get("standard"),
                "weakest": report.get("weakest"),
                "issues": issues,
                "highlights": report["highlights"],
                "drills": report["drills"],
                "phases": feat["phases"],
                "series": feat["series"],
                "curve": curve,
                "trajectory": traj,
                "keyframes": keyframes,
                "summary": summary,
                "evaluation": _swing_evaluation(report, summary),
                "dominant": feat.get("dominant") or seq.get("dominant") or "right",
                "is_best": False,
            }
            if curve_error:
                sw["curve_error"] = curve_error
            if traj_error:
                sw["trajectory_error"] = traj_error
            swing_reports.append(sw)

        # 所有动作都没有任何可测指标：说明遮挡/跟踪失败到无法评价，直接拦截
        if not any(s.get("per_metric") for s in swing_reports):
            return {
                "ok": False,
                "reason": "身体主要部位被遮挡或跟踪失败，没有可参与评分的指标。"
                          "请让躯干与持拍手臂完整入镜（最好全身入镜），必要时把机位放到球台侧面或抬高后重拍。",
                "occlusion": {
                    "coverage": occ.get("coverage") or {},
                    "repaired_joints": int(occ.get("estimated_joints") or 0),
                },
                "subject": subject_info,
                "detection_rate": round(float(detection_rate), 3),
            }

        # ---------------- 动作级评分 -> 视频级汇总 ----------------
        n_swings = len(swing_reports)
        scores = [float(s["score"]) for s in swing_reports]
        mean_score = round(float(np.mean(scores)), 1)
        best = max(swing_reports, key=lambda s: float(s["score"]))
        best["is_best"] = True

        # 动作类型：用户指定优先；否则取各板分类的多数派
        if action_type:
            top_label = action_type
        else:
            counts = {}
            for s in swing_reports:
                name = s["action"]["predicted"]
                counts[name] = counts.get(name, 0) + 1
            top_label = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

        # 平均指标表：逐项取各板平均值与平均得分，保证和均分口径一致
        keys = []
        for s in swing_reports:
            for key in (s.get("per_metric") or {}):
                if key not in keys:
                    keys.append(key)
        avg_pm = {}
        for key in keys:
            infos = [s["per_metric"][key] for s in swing_reports if key in (s.get("per_metric") or {})]
            first = infos[0]
            value = float(np.mean([float(i.get("value") or 0.0) for i in infos]))
            score = round(float(np.mean([float(i.get("score") or 0.0) for i in infos])), 1)
            avg_pm[key] = {
                "label": first.get("label", key),
                "value": round(value, 3),
                "unit": first.get("unit", ""),
                "target": first.get("target"),
                "score": score,
                "weight": float(first.get("weight", 1.0)),
                "status": "良好" if score >= 85 else ("一般" if score >= 70 else "待改进"),
                "note": first.get("note", ""),
            }
        avg_issues, avg_highlights, avg_drills = scoring.build_feedback(avg_pm, top_label)
        weakest = None
        if avg_pm:
            wkey, winfo = min(avg_pm.items(), key=lambda kv: float(kv[1]["score"]))
            weakest = {
                "metric": wkey, "label": winfo["label"], "value": winfo["value"],
                "unit": winfo["unit"], "target": winfo["target"], "score": winfo["score"],
            }
        avg_metrics = {}
        for key in (swing_reports[0].get("metrics") or {}):
            vals = [float(s["metrics"].get(key) or 0.0) for s in swing_reports]
            avg_metrics[key] = round(float(np.mean(vals)), 3)

        try:
            pred_top = self.model.predict(avg_metrics) if avg_metrics else pred
        except Exception:
            pred_top = pred
        confidence_top = data_confidence(detection_rate, pred_top, action_type)
        rating = scoring.rating_label(mean_score)

        summary = "共识别 %d 个有效动作，平均 %.1f 分（%s）；最佳为第 %d 板 %.1f 分（%s）。" % (
            n_swings, mean_score, rating, best["index"], float(best["score"]), best["rating"])

        # 旧版页面/导出/缩略图仍按 back|contact|follow.jpg 取图：把最佳动作复制一份过去
        if save_frames and asset_dir:
            for kf in (best.get("keyframes") or []):
                src = os.path.join(asset_dir, kf["file"])
                dst = os.path.join(asset_dir, "%s.jpg" % kf["slot"])
                try:
                    if os.path.exists(src) and not os.path.exists(dst):
                        shutil.copyfile(src, dst)
                except Exception:
                    pass

        # 整段视频的遮挡提示与汇总
        dom = best.get("dominant") or seq.get("dominant") or "right"
        occ_cov = occ.get("coverage") or {}
        video_cov = {
            "legs": float(occ_cov.get("legs", 1.0)),
            "torso": float(occ_cov.get("torso", 1.0)),
            "wrist": float(occ_cov.get("wrist_" + ("left" if dom == "left" else "right"), 1.0)),
        }
        warnings = occlusion.video_warnings(occ, video_cov)
        unmeasured_top = {}
        for s in swing_reports:
            for key, info in (s.get("unmeasured") or {}).items():
                item = unmeasured_top.setdefault(key, {
                    "label": info.get("label", key), "unit": info.get("unit", ""),
                    "reason": info.get("reason", ""), "count": 0,
                })
                item["count"] += 1
        for item in unmeasured_top.values():
            item["total"] = n_swings

        result = {
            "ok": True,
            "version": "3.1",
            "video": {
                "fps": round(float(seq["fps"]), 2),
                "duration": round(float(seq["duration"]), 2),
                "size": "%dx%d" % (seq["width"], seq["height"]),
                "frames_analyzed": int(len(seq["valid"])),
                "pose_frames": int(np.asarray(seq["valid"]).sum()),
            },
            "action": {
                "type": top_label,
                "predicted": pred_top["label"],
                "confidence": round(float(pred_top["confidence"]), 3),
                "proba": pred_top["proba"],
                "source": pred_top["source"],
                "auto_detected": action_type is None,
            },
            # 汇总层：均分 + 平均指标（与逐板评分同口径的加权均值）
            "confidence": round(float(confidence_top), 3),
            "detection_rate": round(float(detection_rate), 3),
            "dominant_side": best.get("dominant", seq.get("dominant")) or "right",
            "subject": subject_info,
            "quality": best.get("quality", {}),
            "quality_ok": bool(best.get("quality_ok", False)),
            "two_pass": bool(best.get("two_pass", False)),
            "swings_detected": n_swings,
            "n_swings": n_swings,
            "best": {"index": best["index"], "score": best["score"], "rating": best["rating"]},
            "phases": best["phases"],
            "metrics": avg_metrics,
            "per_metric": avg_pm,
            "score": mean_score,
            "rating": rating,
            "radar": scoring.radar_scores(avg_pm),
            "standard": best.get("standard"),
            "weakest": weakest,
            "issues": avg_issues,
            "highlights": avg_highlights,
            "drills": avg_drills,
            "series": best["series"],
            "curve": best.get("curve"),
            "trajectory": best.get("trajectory"),
            "keyframes": best.get("keyframes") or [],
            "asset_id": asset_id,
            "summary": summary,
            "swings": swing_reports,
            "occlusion": {
                "coverage": {k: round(v, 3) for k, v in video_cov.items()},
                "per_frame": occ_cov,
                "repaired_joints": int(occ.get("estimated_joints") or 0),
                "legs_reliable_frames": int(occ.get("reliable_frames") or 0),
            },
            "warnings": warnings,
            "unmeasured": unmeasured_top,
        }
        if best.get("curve_error"):
            result["curve_error"] = best["curve_error"]
        if best.get("trajectory_error"):
            result["trajectory_error"] = best["trajectory_error"]
        # dominant 供前端/调试查看
        result["dominant_side"] = best.get("dominant") or result["dominant_side"]
        return to_python(result)


def get_analyzer(model_dir="ml_models", chart_root="uploads/analysis_charts"):
    """获取全局单例分析器。"""
    global _ANALYZER
    if _ANALYZER is None or _ANALYZER.model_dir != model_dir:
        _ANALYZER = StrokeAnalyzer(model_dir=model_dir, chart_root=chart_root)
    return _ANALYZER
