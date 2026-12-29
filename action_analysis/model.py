"""动作分类模型：训练、保存、加载与推理。

模型文件是一个 joblib 字典 bundle，包含：
    model      scikit-learn 分类器
    scaler     特征标准化器
    labels     动作类别顺序
    metadata   训练来源、样本量、交叉验证准确率等
"""

import json
import os

import joblib
import numpy as np

from .features import METRIC_KEYS
from .reference import ACTIONS, RANGES

BUNDLE_FILE = "action_classifier.pkl"
META_FILE = "action_model_meta.json"


def to_vector(metrics):
    """按固定顺序把指标字典转成特征向量。"""
    return np.array([float(metrics.get(k, 0.0) or 0.0) for k in METRIC_KEYS], dtype=float)


def synthesize_dataset(samples_per_class=400, seed=42):
    """用参考模板合成训练集，作为开箱即用的基线模型数据。

    每条样本从该动作的参考区间内采样（正态分布 + 截断），并在边界附近保留一定重叠，
    使模型学到的是“技术画像”而不是简单的区间记忆。
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for action in ACTIONS:
        ranges = RANGES[action]
        for _ in range(samples_per_class):
            vec = []
            for key in METRIC_KEYS:
                lo, hi = ranges[key]
                mid = (lo + hi) / 2.0
                sigma = max((hi - lo) / 3.2, 1e-3)
                val = rng.normal(mid, sigma)
                spread = 0.28 * (hi - lo)
                val = float(np.clip(val, lo - spread, hi + spread))
                vec.append(val)
            X.append(vec)
            y.append(action)
    return np.array(X, dtype=float), np.array(y)


def train_model(X, y, random_state=42):
    """训练随机森林分类器，返回 (bundle, report)。"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.preprocessing import StandardScaler

    labels = sorted(set(y.tolist()))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    n_splits = int(min(5, max(2, min(np.bincount([labels.index(v) for v in y])))))
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xs, y, test_size=0.25, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=320,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(X_tr, y_tr)

    test_acc = float(clf.score(X_te, y_te))
    try:
        cv = cross_val_score(clf, Xs, y, cv=n_splits, n_jobs=-1)
        cv_mean, cv_std = float(cv.mean()), float(cv.std())
    except Exception:
        cv_mean, cv_std = test_acc, 0.0

    report = {
        "test_accuracy": round(test_acc, 4),
        "cv_mean": round(cv_mean, 4),
        "cv_std": round(cv_std, 4),
        "n_samples": int(len(y)),
        "n_classes": len(labels),
        "per_class": {k: int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "classification_report": classification_report(
            y_te, clf.predict(X_te), output_dict=True, zero_division=0
        ),
        "features": METRIC_KEYS,
    }

    bundle = {
        "model": clf,
        "scaler": scaler,
        "labels": labels,
        "feature_names": METRIC_KEYS,
        "metadata": report,
    }
    return bundle, report


def save_bundle(bundle, model_dir="ml_models"):
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, BUNDLE_FILE)
    joblib.dump(bundle, path)
    # 兼容旧代码：单独保存标准化器
    if bundle.get("scaler") is not None:
        joblib.dump(bundle["scaler"], os.path.join(model_dir, "feature_scaler.pkl"))
    with open(os.path.join(model_dir, META_FILE), "w", encoding="utf-8") as f:
        json.dump(bundle.get("metadata", {}), f, ensure_ascii=False, indent=2)
    return path


def load_bundle(model_dir="ml_models"):
    path = os.path.join(model_dir, BUNDLE_FILE)
    if not os.path.exists(path):
        return None
    try:
        bundle = joblib.load(path)
        if isinstance(bundle, dict) and "model" in bundle:
            return bundle
    except Exception:
        return None
    return None


def nearest_template(metrics):
    """无模型时的兜底：按各动作参考区间的归一化距离找最接近的技术画像。"""
    vec = to_vector(metrics)
    best_action, best_score = None, -1e9
    scores = {}
    for action in ACTIONS:
        ranges = RANGES[action]
        inside = 0.0
        for i, key in enumerate(METRIC_KEYS):
            lo, hi = ranges[key]
            span = max(hi - lo, 1e-6)
            mid = (lo + hi) / 2.0
            dev = abs(vec[i] - mid) / (span / 2.0)
            inside += max(0.0, 1.0 - dev)
        score = inside / len(METRIC_KEYS)
        scores[action] = round(float(score), 4)
        if score > best_score:
            best_action, best_score = action, score
    total = sum(max(v, 1e-6) for v in scores.values())
    proba = {k: round(v / total, 4) for k, v in scores.items()}
    return best_action, float(np.clip(best_score, 0.05, 0.95)), proba


class ActionModel:
    """动作分类推理封装。"""

    def __init__(self, model_dir="ml_models"):
        self.model_dir = model_dir
        self.bundle = load_bundle(model_dir)
        self.load_error = None

    @property
    def available(self):
        return self.bundle is not None

    @property
    def metadata(self):
        return (self.bundle or {}).get("metadata", {})

    def predict(self, metrics):
        vec = to_vector(metrics).reshape(1, -1)
        if not self.available:
            label, conf, proba = nearest_template(metrics)
            return {
                "label": label,
                "confidence": round(conf, 3),
                "proba": proba,
                "source": "template",
            }
        try:
            scaler = self.bundle.get("scaler")
            x = scaler.transform(vec) if scaler is not None else vec
            clf = self.bundle["model"]
            proba_arr = clf.predict_proba(x)[0]
            labels = self.bundle.get("labels") or list(clf.classes_)
            idx = int(np.argmax(proba_arr))
            return {
                "label": labels[idx],
                "confidence": round(float(proba_arr[idx]), 3),
                "proba": {labels[i]: round(float(p), 4) for i, p in enumerate(proba_arr)},
                "source": "ml",
            }
        except Exception as exc:  # 模型损坏时回退到模板匹配
            self.load_error = str(exc)
            label, conf, proba = nearest_template(metrics)
            return {
                "label": label,
                "confidence": round(conf, 3),
                "proba": proba,
                "source": "template",
            }
