from datetime import datetime

from extensions import db


class Player(db.Model):
    """训练者（选手）档案，用于归档分析记录。"""
    __tablename__ = '单打选手'

    选手ID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    选手名称 = db.Column(db.String(255), nullable=False, unique=True)
    性别 = db.Column(db.String(10), nullable=False, default='未填写')
    种子标志 = db.Column(db.String(10), nullable=False, default='否')


class ActionAnalysis(db.Model):
    """动作分析结果。"""
    __tablename__ = '动作分析结果'

    分析ID = db.Column(db.Integer, primary_key=True, autoincrement=True)
    选手ID = db.Column(db.Integer, db.ForeignKey('单打选手.选手ID'), nullable=False)
    视频路径 = db.Column(db.String(255), nullable=False)
    分析时间 = db.Column(db.DateTime, default=datetime.now)
    动作类型 = db.Column(db.String(50), nullable=False)
    标准度评分 = db.Column(db.Float, nullable=False)
    分析结果 = db.Column(db.Text)
    改进建议 = db.Column(db.Text)
    图表路径 = db.Column(db.String(255))
    置信度 = db.Column(db.Float)

    player = db.relationship('Player', backref=db.backref('analyses', lazy=True))
