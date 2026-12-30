"""主体选择：当画面里出现多个人时，锁定同一个被分析对象。

MediaPipe Pose 每帧只输出一个人，且倾向于跟踪画面中更"显眼"的那个，
所以双人对拉视频里很容易锁到对手身上。这里用肩部中心点的水平位置做一维聚类，
把"位置稳定、帧数占优"的那一簇判为分析对象，其余帧标记为无效。
"""

import numpy as np

from .pose import L_SHOULDER, R_SHOULDER

# 两簇中心水平距离小于该值，视为同一个人（机位视角下人的横向抖动）
SAME_PERSON_SPREAD = 0.16

# 给了 hint_center 时，单帧肩中点离锚点超过这个距离就当作是另一个对象
HINT_TOL = 0.14


def _shoulder_x(frames):
    return ((frames[:, L_SHOULDER, 0] + frames[:, R_SHOULDER, 0]) / 2.0).astype(float)


def _kmeans_1d(values, iters=12):
    """一维两簇聚类，返回 (标签数组, 两个中心)。"""
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 1e-6:
        return np.zeros(values.size, dtype=int), np.array([lo, hi])
    centers = np.array([lo, hi], dtype=float)
    labels = np.zeros(values.size, dtype=int)
    for _ in range(iters):
        dist = np.abs(values[:, None] - centers[None, :])
        labels = np.argmin(dist, axis=1)
        new = np.array([
            float(np.mean(values[labels == 0])) if np.any(labels == 0) else centers[0],
            float(np.mean(values[labels == 1])) if np.any(labels == 1) else centers[1],
        ])
        if np.allclose(new, centers, atol=1e-5):
            centers = new
            break
        centers = new
    return labels, centers


def select(frames, valid, roi="auto", hint_center=None):
    """返回 (mask, info)。

    mask        布尔数组，True 表示该帧属于被分析对象
    info        锁定信息，用于在报告里提示"分析对象"
    hint_center 期望的肩中点横向位置。两遍分析的第二遍只取了一两秒，
                人数分布和整段不同，"按帧数占优"可能翻到对手身上；
                给出上一次锁定的位置，就按位置认人。
    """
    valid = np.asarray(valid, dtype=bool).copy()
    n_valid = int(valid.sum())
    info = {
        "roi": roi,
        "locked": "single",
        "coverage": 1.0,
        "switches": 0,
        "spread": 0.0,
        "multi_person": False,
    }

    if n_valid < 12:
        return valid, info

    xs = _shoulder_x(frames)
    xs_valid = xs[valid]

    # 给了锚点（两遍分析第二遍）：不管片段里检出的是一个人还是两个人，
    # 都只认锚点附近那个对象。第二遍只截了击球点前后一两秒，MediaPipe
    # 重新起跟踪后完全可能锁到画面另一侧的对手身上，只靠"帧数占优/离画面
    # 中心近"认人会认错；锚点附近没有足够的帧就整段作废，让调用方退回粗扫。
    if hint_center is not None:
        near = np.abs(xs_valid - float(hint_center)) <= HINT_TOL
        info["hinted"] = True
        info["hint_center"] = round(float(hint_center), 3)
        info["spread"] = round(float(np.percentile(xs_valid, 90)
                                     - np.percentile(xs_valid, 10)), 3)
        if int(near.sum()) >= max(6, int(0.25 * n_valid)):
            mask = np.zeros(frames.shape[0], dtype=bool)
            mask[np.flatnonzero(valid)] = near
            kept = xs[mask]
            info.update({
                "coverage": round(float(mask.sum()) / max(n_valid, 1), 3),
                "center": round(float(np.median(kept)), 3),
            })
            # 片段里两个对象都在，按聚类结果标注；只剩锚点一侧时记为 single
            other = int((~near).sum())
            info["multi_person"] = bool(other >= max(6, int(0.25 * n_valid)))
            if info["multi_person"]:
                info["locked"] = "left" if float(np.median(kept)) < 0.5 else "right"
                info["switches"] = int(np.sum(np.abs(np.diff(near.astype(int)))))
            return mask, info
        info["off_target"] = True
        return np.zeros(frames.shape[0], dtype=bool), info

    spread = float(np.percentile(xs_valid, 90) - np.percentile(xs_valid, 10))
    info["spread"] = round(spread, 3)

    if spread < SAME_PERSON_SPREAD:
        info["locked"] = "single"
        return valid, info

    labels, centers = _kmeans_1d(xs_valid)
    if abs(centers[0] - centers[1]) < SAME_PERSON_SPREAD:
        info["locked"] = "single"
        return valid, info

    # 取帧数更多的簇；数量接近时取横向更靠近画面中心的一侧（通常是被拍摄者）。
    # 给了 hint_center 就按位置认人——第二遍的片段太短，"谁帧数多"不可靠。
    counts = np.bincount(labels, minlength=2)
    thin = max(8, 0.25 * labels.size)
    if hint_center is not None and np.count_nonzero(labels == int(np.argmin(
            np.abs(centers - float(hint_center))))) >= thin:
        best = int(np.argmin(np.abs(centers - float(hint_center))))
    elif abs(int(counts[0]) - int(counts[1])) <= max(3, int(0.05 * labels.size)):
        best = int(np.argmin(np.abs(centers - 0.5)))
    else:
        best = int(np.argmax(counts))

    cluster = np.full(frames.shape[0], -1, dtype=int)
    cluster[valid] = labels

    mask = valid & (cluster == best)
    if mask.sum() < max(8, 0.25 * n_valid):
        # 锁定簇太小，说明画面里人一直在换，退回全量但提示多主体
        info["locked"] = "unstable"
        info["multi_person"] = True
        return valid, info

    switches = int(np.sum(np.abs(np.diff(cluster[cluster >= 0]))) if labels.size > 1 else 0)
    info.update({
        "locked": "left" if centers[best] < 0.5 else "right",
        "coverage": round(float(mask.sum()) / max(n_valid, 1), 3),
        "switches": switches,
        "multi_person": True,
        "centers": [round(float(c), 3) for c in sorted(centers)],
    })
    return mask, info
