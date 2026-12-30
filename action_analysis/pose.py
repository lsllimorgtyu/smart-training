"""MediaPipe 姿态提取。

输出统一为 [T, 33, 4] 的数组：x, y（图像归一化坐标，y 向下）、z、visibility。
"""

import os

import cv2
import numpy as np

try:  # mediapipe 是可选依赖，缺失时给出明确提示而不是直接崩溃
    import mediapipe as mp
    _MP_AVAILABLE = True
except Exception:  # pragma: no cover
    mp = None
    _MP_AVAILABLE = False


# MediaPipe Pose 33 点中本项目会用到的关键点
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# 骨架连线（用于关键帧绘制）
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 31), (28, 32),
]


class PoseExtractor:
    """逐帧提取人体姿态关键点。"""

    def __init__(self, model_complexity=1, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, process_width=640):
        if not _MP_AVAILABLE:
            raise RuntimeError(
                "未安装 mediapipe，无法进行动作分析。请执行: pip install mediapipe"
            )
        self.process_width = int(process_width)
        self._mp_args = (model_complexity, min_detection_confidence, min_tracking_confidence)
        self._pose = self._build_pose()

    def _build_pose(self):
        model_complexity, det_conf, trk_conf = self._mp_args
        return mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=det_conf,
            min_tracking_confidence=trk_conf,
        )

    def _reset_tracking(self):
        """丢弃跟踪状态。换处理带宽重跑时，旧尺度下的历史帧会干扰首帧检测。"""
        try:
            self._pose.close()
        except Exception:
            pass
        self._pose = self._build_pose()

    def _prepare(self, image):
        """按 process_width 缩放，兼顾速度与精度（关键点坐标仍是归一化的）。"""
        h, w = image.shape[:2]
        if self.process_width and w > self.process_width:
            scale = self.process_width / float(w)
            image = cv2.resize(image, (self.process_width, max(1, int(h * scale))),
                               interpolation=cv2.INTER_AREA)
        return image

    @staticmethod
    def _roi_box(width, roi):
        """把"分析对象"换算成裁剪窗口，返回 (x0, w_crop) 像素值。

        画面里有两个人时，MediaPipe 只会跟踪其中一个人（通常是画面里更"显眼"的那个）。
        通过限制检测区域，可以强制只分析指定一侧的选手。
        """
        if roi == "left":
            x0, w = 0, int(width * 0.58)
        elif roi == "right":
            w = int(width * 0.58)
            x0 = width - w
        elif roi == "center":
            w = int(width * 0.62)
            x0 = (width - w) // 2
        else:  # auto / full
            x0, w = 0, width
        return x0, max(1, w)

    def _process_image(self, image, roi="auto"):
        """对单帧做姿态检测，返回映射回整幅画面的 [33,4] 坐标（未检测到返回 None）。"""
        h, w = image.shape[:2]
        x0, cw = self._roi_box(w, roi)
        crop = image[:, x0:x0 + cw] if cw < w else image

        prepared = self._prepare(crop)
        result = self._pose.process(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB))
        if not result.pose_landmarks:
            return None

        coords = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                           for lm in result.pose_landmarks.landmark], dtype=np.float32)
        if cw < w:  # 把裁剪区坐标还原到整帧坐标系
            coords[:, 0] = (coords[:, 0] * cw + x0) / float(w)
        return coords

    def extract(self, video_path, stride=1, max_frames=900, on_progress=None, roi="auto",
                start_frame=0, end_frame=None):
        """读取视频并返回姿态序列。

        stride      抽帧间隔（>1 时提速，时间轴仍按真实 fps 还原）
        max_frames  最多处理的帧数，防止超长视频阻塞请求
        roi         分析区域：auto / left / right / center
        start_frame 从第几帧开始读（两遍分析里，第二遍只看击球点附近的片段）
        end_frame   读到第几帧为止（不含）；None 表示读到结尾
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("无法打开视频文件: %s" % os.path.basename(str(video_path)))

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 1.0 or fps > 240:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        stride = max(1, int(stride))
        max_frames = max(1, int(max_frames))
        start = max(0, int(start_frame or 0))
        stop = None if end_frame is None else max(start + 1, int(end_frame))

        frames = []
        valid = []
        times = []
        frame_indices = []
        index = start
        processed = 0

        if start > 0:
            # 直接定位到起始帧；某些容器不支持随机定位，退回逐帧丢弃
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        while True:
            if stop is not None and index >= stop:
                break
            ok, image = cap.read()
            if not ok:
                break

            if (index - start) % stride == 0:
                coords = self._process_image(image, roi)
                if coords is not None:
                    frames.append(coords)
                    valid.append(True)
                else:
                    frames.append(np.zeros((33, 4), dtype=np.float32))
                    valid.append(False)
                times.append(index / fps)
                frame_indices.append(index)
                processed += 1
                if on_progress and processed % 30 == 0:
                    on_progress(processed, max_frames)
                if processed >= max_frames:
                    break
            index += 1

        if index < 1:
            index = 1
        # 未处理到的帧按 fps 估算总时长
        duration = (total / fps) if total else (index / fps)
        cap.release()

        if not frames:
            raise ValueError("视频中没有可读取的帧")

        return {
            "frames": np.stack(frames).astype(np.float32),
            "valid": np.array(valid, dtype=bool),
            "times": np.array(times, dtype=np.float32),
            "frame_indices": np.array(frame_indices, dtype=np.int32),
            "fps": fps,
            "stride": stride,
            "width": width,
            "height": height,
            "total_frames": total,
            "duration": duration,
            "roi": roi,
        }

    def process_frame(self, bgr_image, roi="auto"):
        """对单张 BGR 图像做姿态检测，返回映射回整帧的 [33,4] 数组或 None。"""
        return self._process_image(bgr_image, roi)

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass

    def __del__(self):
        self.close()


def draw_dashed(image, p1, p2, color, thickness=2, dash=10, gap=6):
    """画虚线（OpenCV 的 line 不支持虚线，按段切分）。"""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    total = float(np.linalg.norm(p2 - p1))
    if total < 1e-6:
        return image
    direction = (p2 - p1) / total
    pos = 0.0
    while pos < total:
        a = p1 + direction * pos
        b = p1 + direction * min(pos + dash, total)
        cv2.line(image, (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])), int(round(b[1]))), color, thickness, cv2.LINE_AA)
        pos += dash + gap
    return image


def draw_skeleton(image, landmarks, dominant_side="right", color=(46, 196, 255),
                  wrist_color=(255, 92, 46), thickness=2, estimated=None,
                  est_color=(150, 170, 190)):
    """在图像上绘制骨架，高亮持拍手腕。返回绘制后的图像。

    estimated: 长度 33 的布尔序列，标记该关节是「遮挡补全」的推断值——
    与这些关节相连的骨骼画成虚线、关节点画空心圈，和真实检测区分开。
    """
    if landmarks is None:
        return image
    h, w = image.shape[:2]
    est = None
    if estimated is not None:
        est = [bool(v) for v in estimated]
    pts = {}
    for idx in {p for edge in SKELETON for p in edge}:
        x, y, _, vis = landmarks[idx]
        if vis <= 0.15:
            continue
        pts[idx] = (int(np.clip(x, 0, 1) * w), int(np.clip(y, 0, 1) * h))

    for a, b in SKELETON:
        if a in pts and b in pts:
            if est is not None and (est[a] or est[b]):
                draw_dashed(image, pts[a], pts[b], est_color, thickness)
            else:
                cv2.line(image, pts[a], pts[b], color, thickness, cv2.LINE_AA)

    for idx, pt in pts.items():
        if est is not None and est[idx]:
            cv2.circle(image, pt, 4, est_color, 1, cv2.LINE_AA)
        else:
            cv2.circle(image, pt, 3, color, -1, cv2.LINE_AA)

    wrist = R_WRIST if dominant_side == "right" else L_WRIST
    if wrist in pts:
        cv2.circle(image, pts[wrist], 10, wrist_color, 2, cv2.LINE_AA)
        cv2.circle(image, pts[wrist], 4, wrist_color, -1, cv2.LINE_AA)
    return image
