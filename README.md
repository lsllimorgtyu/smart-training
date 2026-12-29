# 乒乓球智能训练系统（smart-training）

从乒乓球赛事编排系统中抽离出的**智能训练**独立系统，聚焦视频动作分析：

- **上传分析**：上传训练视频，基于 MediaPipe 33 点姿态识别，自动切分挥拍，按 13 项运动学指标对比专业模板打分并生成改进建议。
- **分析记录**：按选手 / 动作类型筛选历史报告，支持导出 Excel、删除记录。
- **视频工作室**：最近分析视频与关键帧预览，一键跳转完整技术报告。
- **模型与算法**：查看动作分类模型状态、重训基线模型、查看算法说明与支持的评分动作。

系统**无登录功能**，开箱即用，默认使用本地 SQLite 数据库（`instance/training.db`）。

## 技术栈

- 后端：Flask + Flask-SQLAlchemy
- 分析引擎：OpenCV + MediaPipe Pose + scikit-learn
- 报表导出：openpyxl
- 前端：Bootstrap 5 + Bootstrap Icons + Chart.js + 自定义主题 `static/css/theme.css`

## 快速开始

> 推荐 Python 3.9 ~ 3.11（MediaPipe 在新版本 Python 上暂无可用的 wheel）。

```bash
cd smart-training
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

启动后访问：<http://127.0.0.1:5002>

### 可选环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `PORT` | `5002` | 服务监听端口 |
| `DATABASE_URL` | `sqlite:///training.db` | 数据库连接串（例如 `mysql+mysqlconnector://user:pass@localhost/db`） |
| `FLASK_DEBUG` | 未设置 | 设为 `1` 开启调试模式 |
| `PINGPONG_SECRET_KEY` | 内置默认值 | Flask 会话密钥 |

## 目录结构

```
smart-training/
├── app.py                  # Flask 应用与全部路由
├── models.py               # Player / ActionAnalysis 数据模型
├── extensions.py           # SQLAlchemy 实例
├── requirements.txt        # Python 依赖
├── action_analysis/        # 姿态分析引擎（姿态提取、分段、评分、训练）
├── ml_models/              # 动作分类模型与元数据
├── models/                 # 姿态模型资产
├── dataset/                # 数据集说明与接入文档
├── static/                 # 样式与图片
├── templates/              # 上传分析 / 分析记录 / 视频工作室 / 模型与算法
├── uploads/
│   ├── videos/             # 上传的训练视频
│   └── analysis_charts/    # 生成的关键帧与图表
└── instance/               # 运行时自动生成的 SQLite 数据库
```

## 接入真实训练视频

把视频按 `dataset/动作名/xxx.mp4` 整理好，然后执行：

```bash
python -m action_analysis --dataset dataset
```

训练完成后交叉验证准确率会写入 `ml_models/action_model_meta.json`，「模型与算法」页面会自动更新。

## 数据说明

- `uploads/videos/`、`uploads/analysis_charts/` 与 `instance/` 属于运行时数据，已加入 `.gitignore`。
- 预置的动作分类模型位于 `ml_models/`，首次启动无需重新训练即可使用。
