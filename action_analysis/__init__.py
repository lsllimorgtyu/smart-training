"""乒乓球动作分析引擎。

模块结构:
    geometry   基础几何/信号处理工具
    pose       MediaPipe 姿态提取
    features   运动学特征工程（挥拍分段 + 指标计算）
    reference  专业动作参考模板（国家队技术标准区间）
    scoring    参考模板比对打分与技术反馈
    model      动作分类模型（训练/加载/推理）
    analyzer   端到端分析入口
    train      训练 CLI
    calibrate  参考视频实测校准（把人工基准换成实测基准）
    external   公开数据集抓取与接入（RacketVision / 外部关键点序列）
    figshare   figshare 已提取关键点数据直接定标准（跳过视频与 MediaPipe）

典型用法:
    from action_analysis import get_analyzer
    result = get_analyzer().analyze("video.mp4", action_type="正手弧圈")
"""

from .analyzer import StrokeAnalyzer, get_analyzer

__all__ = ["StrokeAnalyzer", "get_analyzer"]
__version__ = "2.0.0"
