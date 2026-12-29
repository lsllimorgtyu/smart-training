"""几何与信号处理工具。"""

import numpy as np


def angle(a, b, c):
    """计算 a-b-c 三点构成的夹角（度），b 为顶点。只使用 x/y 平面坐标。"""
    a = np.asarray(a, dtype=float)[:2]
    b = np.asarray(b, dtype=float)[:2]
    c = np.asarray(c, dtype=float)[:2]
    ba = a - b
    bc = c - b
    na = np.linalg.norm(ba)
    nc = np.linalg.norm(bc)
    if na < 1e-8 or nc < 1e-8:
        return 0.0
    cos = float(np.dot(ba, bc) / (na * nc))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def line_angle(p, q):
    """两点连线的方向角（度）。图像坐标 y 轴向下，这里取反使“向上为正”。"""
    p = np.asarray(p, dtype=float)[:2]
    q = np.asarray(q, dtype=float)[:2]
    return float(np.degrees(np.arctan2(-(q[1] - p[1]), q[0] - p[0])))


def dist(a, b):
    """两点距离（只取 x/y）。"""
    a = np.asarray(a, dtype=float)[:2]
    b = np.asarray(b, dtype=float)[:2]
    return float(np.linalg.norm(a - b))


def angle_diff(a, b):
    """两个角度的最小差值，结果落在 [-180, 180]。"""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return d


def smooth(x, window=5):
    """移动平均平滑，保持形状不变，边界用边缘值填充。"""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    window = max(1, int(window))
    n = x.shape[0]
    if window == 1 or n < 3:
        return x.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, n if n % 2 == 1 else n - 1)
    if window < 3:
        return x.copy()
    pad = window // 2
    kernel = np.ones(window) / window
    if x.ndim == 1:
        padded = np.pad(x, pad, mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    # 多维：逐列平滑
    out = np.empty_like(x)
    for col in range(x.shape[1]):
        padded = np.pad(x[:, col], pad, mode="edge")
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def fill_nan(x, fallback=0.0):
    """线性插值填充 NaN，全为 NaN 时返回常量填充。"""
    x = np.asarray(x, dtype=float).copy()
    mask = np.isfinite(x)
    if not mask.any():
        x[:] = fallback
        return x
    if mask.all():
        return x
    idx = np.arange(x.size)
    x[~mask] = np.interp(idx[~mask], idx[mask], x[mask])
    return x


def derivative(x, dt):
    """一阶导数（中心差分），保持与输入相同的形状。"""
    x = np.asarray(x, dtype=float)
    if x.shape[0] < 2:
        return np.zeros_like(x)
    dt = float(dt) if dt and dt > 1e-9 else 1.0
    if x.ndim == 1:
        return np.gradient(x, dt)
    grads = np.gradient(x, dt, axis=0)
    return np.stack(grads, axis=-1) if isinstance(grads, list) else grads


def robust_scale(value, lo, hi, softness=0.35, inner_drop=12.0):
    """把指标映射到 0-100 分。

    - 落在 [lo, hi] 内：不再一律给满分。越靠近**区间中心**越接近 100，
      压线仍然得 88 分左右。原因很简单——技术指导要给的是"离专业有多远"，
      如果只要沾到区间就是 100 分，报告就没有区分度，
      一个刚够格的爱好者和一个动作教科书式的人会拿到同样的分数。
    - 越出区间：按相对偏差指数衰减。
    """
    v = float(value)
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(v):
        return 0.0
    if lo <= v <= hi:
        mid = (lo + hi) / 2.0
        half = max((hi - lo) / 2.0, 1e-6)
        ratio = min(abs(v - mid) / half, 1.0)
        return float(np.clip(100.0 - inner_drop * ratio ** 2, 85.0, 100.0))
    scale = max(abs(lo), abs(hi), 1e-3)
    if v < lo:
        over = (lo - v) / scale
    else:
        over = (v - hi) / scale
    over = max(over, 0.0)
    return float(np.clip(100.0 * np.exp(-((over / max(softness, 1e-3)) ** 1.35)), 0.0, 100.0))


def to_python(obj):
    """把 numpy 类型递归转成可 JSON 序列化的原生类型。"""
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_python(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, np.integer)):
        value = obj.item()
        return None if isinstance(value, float) and not np.isfinite(value) else value
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
