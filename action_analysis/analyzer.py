"""端到端动作分析：视频 -> 姿态 -> 指标 -> 评分 -> 技术反馈 -> 关键帧。"""

import os
import uuid

import cv2
import numpy as np

from . import baseline, features, scoring, subject, trajectory
from .geometry import to_python
from .model import ActionModel
from .pose import PoseExtractor, draw_skeleton

_ANALYZER = None

# 两遍分析：第一遍粗扫定位"是哪一板"，第二遍把击球点前后各一秒按 stride=1
# 重取一次。粗扫在 stride=2 下一板球只剩 6 个采样点，速度谷底根本定位不出来，
# 切出来的窗口会跨两板（实测重心转移算出 3.67 身宽——人不可能在一板球里
# 横移一米二）。重取一秒多只多花十几帧，粗扫那部分成本不变。
FINE_BACK = 1.0
FINE_FWD = 1.0

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


def _load_font(size=22):
    try:
        from PIL import ImageFont
        for path in FONT_CANDIDATES:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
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


def _save_keyframes(video_path, frame_indices, out_dir, dominant, action_type, extractor, roi="auto"):
    """抽取关键帧并叠加骨架，返回文件名列表。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    saved = []
    labels = [("back", "引拍"), ("contact", "击球"), ("follow", "随挥")]
    try:
        for (slot, caption), frame_idx in zip(labels, frame_indices):
            if frame_idx is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
            ok, image = cap.read()
            if not ok:
                continue
            max_w = 900
            if image.shape[1] > max_w:
                scale = max_w / float(image.shape[1])
                image = cv2.resize(image, (max_w, int(image.shape[0] * scale)))
            lms = extractor.process_frame(image, roi)
            if lms is not None:
                image = draw_skeleton(image, lms, dominant_side=dominant)
            image = _caption(image, "%s · %s" % (action_type, caption))
            name = "%s.jpg" % slot
            cv2.imwrite(os.path.join(out_dir, name), image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            saved.append(name)
    finally:
        cap.release()
    return saved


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
        """
        fw = feat.get("frame_window") or {}
        contact = fw.get("contact")
        hint = (feat.get("window") or {}).get("t_contact")
        if contact is None or hint is None or int(seq.get("stride") or 1) <= 1:
            return None

        fps = float(seq.get("fps") or 30.0)
        start = max(0, int(contact) - int(round(FINE_BACK * fps)))
        end = int(contact) + int(round(FINE_FWD * fps))

        # 画面里有两个人时，第二遍要认准同一侧那个人的位置。
        # 注意**不能**改裁剪区：换 roi 等于换了检测行为，结果会整个跑偏；
        # 保持同样的裁剪，只把"上一遍锁在哪个横向位置"告诉主体选择。
        hint_center = None
        centers = (subject_info or {}).get("centers")
        if (subject_info or {}).get("multi_person") and centers:
            locked = subject_info.get("locked")
            if locked == "left":
                hint_center = min(centers)
            elif locked == "right":
                hint_center = max(centers)

        extractor = self._get_extractor()
        try:
            extractor._reset_tracking()   # 跳帧重取，旧的跟踪状态已经接不上
            fine = extractor.extract(video_path, stride=1, max_frames=end - start + 1,
                                     roi=roi, start_frame=start, end_frame=end)
            mask, fine_info = subject.select(fine["frames"], fine["valid"], roi,
                                             hint_center=hint_center)
        except Exception:
            return None

        fine["valid"] = np.asarray(fine["valid"], dtype=bool) & mask
        out = features.extract(fine, contact_hint=float(hint))
        if not out.get("ok"):
            return None
        # 粗扫过关、第二遍反而不过关：说明这一板本身有问题，保留粗扫的判断。
        # 两边都不过关时用第二遍——分辨率更高，结果只会更准，不会更差。
        if not out.get("quality_ok") and feat.get("quality_ok"):
            return None
        if fine_info.get("multi_person"):
            out["subject"] = fine_info
        return out

    def analyze(self, video_path, action_type=None, stride=3, max_frames=560,
                save_frames=True, progress=None, roi="auto"):
        """分析一段视频，返回可直接 JSON 序列化的结果字典。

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

        feat = features.extract(seq)
        if not feat.get("ok"):
            reason = feat.get("reason", "未能识别到有效动作")
            if subject_info.get("multi_person"):
                reason += "（画面中检测到多人，可尝试在上传时指定「分析对象」为左侧或右侧）"
            return {
                "ok": False,
                "reason": reason,
                "detection_rate": round(float(feat.get("detection_rate", 0.0)), 3),
                "subject": subject_info,
            }

        refined = self._fine_pass(video_path, seq, feat, roi, subject_info)
        two_pass = False
        if refined:
            # 检出率要按整段视频算，不能换成第二遍那一秒多的比例
            refined["detection_rate"] = feat.get("detection_rate", 0.0)
            feat = refined
            two_pass = True

        metrics = feat["metrics"]
        pred = self.model.predict(metrics)
        label = action_type or pred["label"]
        report = scoring.build_report(metrics, label)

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

        # 数据可信度：姿态检出率 + 动作判定可靠度
        confidence = data_confidence(float(feat["detection_rate"]), pred, action_type)

        keyframes = []
        asset_id = None
        if save_frames:
            asset_id = uuid.uuid4().hex[:12]
            asset_dir = os.path.join(self.chart_root, asset_id)
            os.makedirs(asset_dir, exist_ok=True)
            fw = feat.get("frame_window") or {}
            keyframes = _save_keyframes(
                video_path,
                [fw.get("back"), fw.get("contact"), fw.get("follow")],
                asset_dir,
                feat.get("dominant", "right"),
                label,
                self._get_extractor(),
                roi,
            )

        issues = report["issues"]
        summary = "；".join(i["problem"] for i in issues[:3]) or "动作整体规范，继续保持"

        result = {
            "ok": True,
            "version": "2.0",
            "video": {
                "fps": round(float(seq["fps"]), 2),
                "duration": round(float(seq["duration"]), 2),
                "size": "%dx%d" % (seq["width"], seq["height"]),
                "frames_analyzed": int(len(seq["valid"])),
                "pose_frames": int(np.asarray(seq["valid"]).sum()),
            },
            "action": {
                "type": label,
                "predicted": pred["label"],
                "confidence": round(float(pred["confidence"]), 3),
                "proba": pred["proba"],
                "source": pred["source"],
                "auto_detected": action_type is None,
            },
            "confidence": round(confidence, 3),
            "detection_rate": round(float(feat["detection_rate"]), 3),
            "dominant_side": feat.get("dominant", "right"),
            "subject": subject_info,
            "quality": feat.get("quality", {}),
            "quality_ok": bool(feat.get("quality_ok", False)),
            # 窗口是在击球点附近按 stride=1 重取的，还是只用了粗扫
            "two_pass": two_pass,
            "swings_detected": int(feat.get("swings_detected", 0)),
            "phases": feat["phases"],
            "metrics": {k: round(float(v), 3) for k, v in metrics.items()},
            "per_metric": report["per_metric"],
            "score": report["overall"],
            "rating": report["rating"],
            "radar": report["radar"],
            "standard": report.get("standard"),
            # 短板折算让总分能反映最弱项，但只说"47 分"没法指导训练，
            # 报告页和导出表都要能直接指出是哪一项在拖后腿。
            "weakest": report.get("weakest"),
            "issues": issues,
            "highlights": report["highlights"],
            "drills": report["drills"],
            "series": feat["series"],
            "curve": curve,
            "trajectory": traj,
            "keyframes": keyframes,
            "asset_id": asset_id,
            "summary": summary,
        }
        if curve_error:
            result["curve_error"] = curve_error
        if traj_error:
            result["trajectory_error"] = traj_error
        return to_python(result)


def get_analyzer(model_dir="ml_models", chart_root="uploads/analysis_charts"):
    """获取全局单例分析器。"""
    global _ANALYZER
    if _ANALYZER is None or _ANALYZER.model_dir != model_dir:
        _ANALYZER = StrokeAnalyzer(model_dir=model_dir, chart_root=chart_root)
    return _ANALYZER
