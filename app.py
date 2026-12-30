"""乒乓球智能训练系统（独立版）。

只保留「智能训练」模块：上传分析 / 分析记录 / 视频工作室 / 模型与算法。
- 无登录、无赛事编排、无选手管理
- 默认使用本地 SQLite（instance/training.db），可用 DATABASE_URL 覆盖
"""
import io
import json
import os
import re
import uuid
from datetime import datetime

from flask import Flask, current_app, flash, redirect, render_template, request, send_file, send_from_directory, url_for
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from extensions import db


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('PINGPONG_SECRET_KEY', 'pingpong-training-secret')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///training.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 单次上传上限 1GB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join(UPLOAD_FOLDER, 'videos'), exist_ok=True)
os.makedirs(os.path.join(UPLOAD_FOLDER, 'analysis_charts'), exist_ok=True)

db.init_app(app)

with app.app_context():
    from models import ActionAnalysis, Player
    db.create_all()


@app.context_processor
def inject_now():
    return {'now': datetime.utcnow()}


@app.route('/')
def index():
    """独立系统首页直接进入上传分析。"""
    return redirect(url_for('upload_analysis'))


# ====================== 模型与算法 ======================
@app.route('/ai_models', methods=['GET', 'POST'])
def ai_models():
    """模型与算法：动作分类模型状态、重训与算法说明。"""
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'train_action':
            try:
                from action_analysis.train import bootstrap
                from action_analysis.model import ActionModel
                report = bootstrap(ANALYSIS_MODEL_DIR)
                flash('动作模型重训完成：%d 类 / %d 样本，交叉验证 %.1f%%' % (
                    report.get('n_classes', 0), report.get('n_samples', 0),
                    (report.get('cv_mean') or 0) * 100), 'success')
                analyzer = _action_analyzer()
                analyzer.model = ActionModel(ANALYSIS_MODEL_DIR)
            except Exception as exc:
                current_app.logger.error('动作模型训练失败: %s', exc, exc_info=True)
                flash('动作模型训练失败：%s' % exc, 'danger')

    model_status = {'action_trained': False, 'action_model': {}}
    try:
        info = _action_analyzer().model_info
        model_status['action_model'] = info
        model_status['action_trained'] = bool(info.get('available'))
    except Exception as exc:
        model_status['action_model'] = {'available': False, 'note': str(exc)}

    return render_template('ai_models.html',
                           model_status=model_status,
                           action_types=ACTION_TYPES)


# ====================== 分析报告导出 ======================
@app.route('/download_analysis/<int:analysis_id>', methods=['POST'], endpoint='download_analysis')
def download_analysis(analysis_id):
    """下载动作分析结果"""
    analysis = ActionAnalysis.query.get_or_404(analysis_id)
    player = Player.query.get(analysis.选手ID)

    # 报告现在有三层结论（指标 / 速度节奏 / 空间轨迹），每层都是结构化数据。
    # 早期这里把 issues 里的整条记录直接 append 进单元格，openpyxl 只认标量，
    # 遇到 dict 就抛 ValueError——所以必须按层拆表，并且统一过一遍标量化。
    report = _analysis_payload(analysis)

    action = report.get('action') or {}
    standard = report.get('standard') or {}
    weakest = report.get('weakest') or {}
    curve = report.get('curve') or {}
    traj = report.get('trajectory') or {}
    video = report.get('video') or {}
    score = float(report.get('score') or analysis.标准度评分 or 0)

    wb = Workbook()

    # ---------- 工作表 1：分析概览 ----------
    ws = wb.active
    ws.title = "分析概览"
    ws.append(["乒乓球动作分析报告"])
    ws.merge_cells('A1:D1')
    ws['A1'].font = Font(bold=True, size=15)
    ws['A1'].alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 28

    if standard.get('source') == 'measured':
        standard_text = "%s（%s 板 / %s 段参考视频）" % (
            standard.get('label') or "实测参考视频",
            standard.get('n') or 0, standard.get('n_clips') or 0)
    else:
        standard_text = standard.get('label') or "教学规范整理"

    if weakest:
        target = weakest.get('target') or [None, None]
        weakest_text = "%s %.0f 分（实测 %s%s，参考区间 %s~%s%s）" % (
            weakest.get('label') or '', float(weakest.get('score') or 0),
            weakest.get('value'), weakest.get('unit') or '',
            target[0], target[1], weakest.get('unit') or '')
    else:
        weakest_text = "—"

    ws.append([])
    ws.append(["技术总评"])
    ws.merge_cells(start_row=ws.max_row, start_column=1, end_row=ws.max_row, end_column=4)
    ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=12)

    overview = [
        ("选手名称", player.选手名称 if player else ""),
        ("分析时间", analysis.分析时间.strftime('%Y-%m-%d %H:%M') if analysis.分析时间 else ""),
        ("动作类型", action.get('type') or analysis.动作类型 or ""),
        ("动作判定", "%s（模型置信度 %.0f%%）" % (
            action.get('predicted') or '-', 100 * float(action.get('confidence') or 0))),
        ("标准度评分", round(score, 1)),
        ("评分等级", report.get('rating') or get_rating_label(score)),
        ("数据置信度", "%.0f%%" % (100 * float(report.get('confidence') or 0))),
        ("标准来源", standard_text),
        ("最弱环节", weakest_text),
    ]
    if report.get('n_swings'):
        _best = report.get('best') or {}
        overview.insert(5, ("动作评分口径", "逐动作评分，共识别 %s 个动作；均分 %.1f，最佳为第 %s 板 %.1f 分（%s）" % (
            report.get('n_swings'), score, _best.get('index'), float(_best.get('score') or 0),
            _best.get('rating') or '')))
    if video:
        overview += [
            ("视频规格", "%s · %.2f 秒 · %.1f fps" % (
                video.get('size') or '-', float(video.get('duration') or 0),
                float(video.get('fps') or 0))),
            ("分析帧数", "%s 帧（检出姿态 %s 帧）" % (
                video.get('frames_analyzed') or 0, video.get('pose_frames') or 0)),
        ]
    occ = report.get('occlusion') or {}
    if occ.get('coverage'):
        cov = occ.get('coverage') or {}
        un_top = report.get('unmeasured') or {}
        if isinstance(un_top, dict):
            un_names = [str((v or {}).get('label') or k) for k, v in un_top.items()]
        else:
            un_names = []
        overview.append((
            "遮挡情况",
            "逐帧可信率：下肢 %d%% · 躯干/髋 %d%% · 持拍手腕 %d%%%s；遮挡补全关节 %s 个" % (
                100 * float(cov.get('legs') or 0), 100 * float(cov.get('torso') or 0),
                100 * float(cov.get('wrist') or 0),
                ("；未计入评分的指标：" + "、".join(un_names)) if un_names else "",
                occ.get('repaired_joints') or 0)))
    for w in (report.get('warnings') or []):
        overview.append(("拍摄提示", w))
    for k, v in overview:
        ws.append([k, v])

    # 三层结论：让拿到表格的人一眼看出"分是怎么来的"
    ws.append([])
    ws.append(["三层评价", "结果", "说明"])
    for i in range(1, 4):
        c = ws.cell(row=ws.max_row, column=i)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = _HEAD_FILL
    layers = [
        ("① 指标级", "%.0f 分 · %s" % (score, report.get('rating') or get_rating_label(score)),
         "可测运动学指标逐项对照参考区间（被遮挡部位自动剔除并在明细中标为未测），按权重加权并做短板折算"),
    ]
    if curve:
        layers.append(("② 速度节奏", "吻合度 %s%% · %s" % (curve.get('match'), curve.get('verdict')),
                       "腕速剖面与专业基准曲线逐点叠合"))
    else:
        layers.append(("② 速度节奏", "—", report.get('curve_error') or "本段视频数据不足，未能对比"))
    if traj:
        layers.append(("③ 空间轨迹",
                       ("吻合度 %s%% · %s" % (traj.get('match'), traj.get('verdict')))
                       if traj.get('match') is not None else "本次不做轨迹评分",
                       traj.get('view_note') or "手腕在身体坐标系下的轨迹与基准轨迹按弧长对比"))
    else:
        layers.append(("③ 空间轨迹", "—", report.get('trajectory_error') or "本段视频数据不足，未能对比"))
    for row in layers:
        ws.append(list(row))

    for idx, w in enumerate((18, 46, 46, 16), start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w

    # ---------- 工作表 2：指标明细 ----------
    ws = wb.create_sheet("指标明细")
    per_metric = report.get('per_metric') or {}
    try:
        from action_analysis.features import METRIC_KEYS as _ORDER
    except Exception:
        _ORDER = []
    keys = [k for k in _ORDER if k in per_metric] + [k for k in per_metric if k not in _ORDER]

    rows = []
    for key in keys:
        info = per_metric.get(key) or {}
        target = info.get('target') or [None, None]
        rows.append([
            info.get('label') or key,
            info.get('value'),
            info.get('unit') or '',
            "%s ~ %s" % (target[0], target[1]) if len(target) == 2 else "",
            info.get('score'),
            info.get('status') or '',
            info.get('weight'),
            info.get('note') or '',
        ])
    # 因遮挡未计入评分的指标：明确写出来，不要让人以为漏了
    unmeasured = report.get('unmeasured') or {}
    if isinstance(unmeasured, dict):
        for key, info in unmeasured.items():
            info = info or {}
            rows.append([
                info.get('label') or key,
                "—", info.get('unit') or '', "—", "—", "未测（遮挡）", "",
                info.get('reason') or '对应部位被遮挡，可信帧不足',
            ])
    if rows:
        _sheet_table(ws, ["指标", "实测值", "单位", "参考区间", "得分", "状态", "权重", "专业做法"],
                     rows, widths=(18, 12, 10, 18, 8, 10, 8, 62))
    else:
        ws.append(["逐项指标数据缺失（该记录为旧版分析结果，只保留了总分与文字建议）"])
        ws.column_dimensions['A'].width = 70

    # ---------- 工作表 3：问题与建议 ----------
    ws = wb.create_sheet("问题与建议")
    rows = []
    for item in (report.get('issues') or []):
        if isinstance(item, dict):
            value = item.get('value')
            unit = item.get('unit') or ''
            shown = "%s%s" % (value, unit) if value is not None else ""
            target = item.get('target') or []
            rows.append([
                item.get('severity') or '',
                item.get('label') or item.get('metric') or '',
                shown,
                "%s ~ %s" % (target[0], target[1]) if len(target) == 2 else "",
                item.get('score'),
                item.get('problem') or '',
                item.get('cue') or '',
            ])
        else:
            # 旧版记录里 issues 就是几句话
            rows.append(['', '', '', '', '', str(item), ''])
    if rows:
        _sheet_table(ws, ["优先级", "指标", "实测", "参考区间", "该项得分", "问题", "纠正要点"],
                     rows, widths=(8, 18, 14, 18, 10, 46, 46))
    else:
        ws.append(["本次分析未发现明显偏离参考区间的环节。"])
        ws.column_dimensions['A'].width = 60

    drills = [d for d in (report.get('drills') or []) if d]
    if drills:
        ws.append([])
        ws.append(["训练建议"])
        ws.cell(row=ws.max_row, column=1).font = Font(bold=True, size=12)
        for d in drills:
            ws.append([_xls_value(d)])

    # ---------- 工作表 4：速度节奏 ----------
    ws = wb.create_sheet("速度节奏")
    if curve:
        ws.append(["与专业基准速度剖面的对比"])
        ws.merge_cells('A1:C1')
        ws['A1'].font = Font(bold=True, size=13)
        ws.append([])
        for k, v in [
            ("动作", curve.get('action')),
            ("基准吻合度", "%s%%" % curve.get('match')),
            ("结论", curve.get('verdict')),
            ("峰值腕速（身宽/秒）", "%s（基准 %s）" % (curve.get('peak'), curve.get('peak_baseline'))),
            ("引拍用时", "%.3f 秒（基准 %.3f 秒）" % (
                float(curve.get('back_time') or 0), float(curve.get('back_time_baseline') or 0))),
            ("前挥用时", "%.3f 秒（基准 %.3f 秒）" % (
                float(curve.get('follow_time') or 0), float(curve.get('follow_time_baseline') or 0))),
            ("击球点位置", "行程 %s%% 处（基准 %s%%）" % (
                curve.get('u_contact_actual'), curve.get('u_contact'))),
        ]:
            ws.append([k, v])
        ws.append([])
        devs = curve.get('deviations') or []
        if devs:
            _sheet_table(ws, ["阶段", "现象", "说明"],
                         [[d.get('phase'), d.get('title'), d.get('detail')] for d in devs],
                         widths=(16, 40, 78))
        else:
            ws.append(["节奏与基准无显著差异。"])
        for idx, w in enumerate((20, 42, 78), start=1):
            ws.column_dimensions[get_column_letter(idx)].width = w
    else:
        ws.append([report.get('curve_error') or "本段视频数据不足，未能与基准速度剖面对比。"])
        ws.column_dimensions['A'].width = 70

    # ---------- 工作表 5：空间轨迹 ----------
    ws = wb.create_sheet("空间轨迹")
    if traj:
        ws.append(["球拍（手腕）空间轨迹对比 · 单位：肩宽"])
        ws.merge_cells('A1:E1')
        ws['A1'].font = Font(bold=True, size=13)
        ws.append([])
        for k, v in [
            ("动作", traj.get('action')),
            ("轨迹吻合度", ("%s%%" % traj.get('match')) if traj.get('match') is not None else "本次不做评分"),
            ("结论", traj.get('verdict')),
            ("机位判读", traj.get('view_note') or traj.get('view') or ''),
        ]:
            ws.append([k, v])
        ws.append([])

        axis = (("lateral", "左右"), ("forward", "前后"), ("vertical", "上下"))
        axis_ok = traj.get('axes') or {}
        rows = []
        for a in (traj.get('anchors') or []):
            user = a.get('user') or {}
            base = a.get('baseline') or {}
            delta = a.get('delta') or {}
            for key, name in axis:
                if not axis_ok.get(key, True):
                    # 机位读不出这一维，宁可直接标注，也不要把噪声当测量值填进去
                    rows.append([a.get('name') or '', name, "本机位不可测", "", ""])
                    continue
                rows.append([
                    a.get('name') or '', name,
                    user.get(key), base.get(key), delta.get(key),
                ])
        if rows:
            _sheet_table(ws, ["锚点", "方向", "实测", "基准", "差值（实测-基准）"],
                         rows, widths=(14, 10, 14, 14, 20))
        else:
            ws.append(["本段素材的挥拍起止边界判得不干净，三个锚点的时机不可靠，"
                       "本次不给轨迹评分，也不做逐点对比。"])
            ws.append([])
        ws.append([])
        devs = traj.get('deviations') or []
        if devs:
            _sheet_table(ws, ["部位", "现象", "说明"],
                         [[d.get('phase'), d.get('title'), d.get('detail')] for d in devs],
                         widths=(14, 40, 78))
        elif traj.get('reliable'):
            ws.append(["轨迹与基准无显著差异。"])
        for idx, w in enumerate((16, 42, 78, 16, 20), start=1):
            ws.column_dimensions[get_column_letter(idx)].width = w
    else:
        ws.append([report.get('trajectory_error') or "本段视频数据不足，未能做空间轨迹对比。"])
        ws.column_dimensions['A'].width = 70

    swings = report.get('swings') or []
    if swings:
        ws = wb.create_sheet("逐动作评分")
        ws.append(["逐动作评分（按动作切分，每板单独评分，最多 3 张「你的动作 | 标准位置」对照关键帧）"])
        ws.merge_cells('A1:G1')
        ws['A1'].font = Font(bold=True, size=13)
        ws.append([])
        rows = []
        for sw in swings:
            weak = sw.get('weakest') or {}
            rows.append([
                sw.get('label') or ("第 %s 板" % sw.get('index')),
                "%.2f - %.2f" % (float((sw.get('time') or {}).get('start') or 0),
                                 float((sw.get('time') or {}).get('end') or 0)),
                (sw.get('action') or {}).get('type') or '',
                float(sw.get('score') or 0),
                sw.get('rating') or '',
                ("%s %.1f 分" % (weak.get('label'), float(weak.get('score') or 0))) if weak else '',
                sw.get('evaluation') or sw.get('summary') or '',
            ])
        _sheet_table(ws, ["序号", "时间区间(s)", "动作类型", "评分", "评级", "最弱项", "一句话评价"],
                     rows, widths=(10, 16, 14, 8, 8, 18, 64))

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name=f'{player.选手名称}_{analysis.动作类型}_分析报告.xlsx',
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )

# 辅助函数：获取评分标签
def get_rating_label(score):
    if score >= 90:
        return "优秀"
    elif score >= 80:
        return "良好"
    elif score >= 70:
        return "一般"
    else:
        return "需改进"


_HEAD_FILL = PatternFill('solid', fgColor='1F3A5F')
_HEAD_FONT = Font(bold=True, color='FFFFFF')


def _xls_value(value):
    """把任意结构压成单元格能放的内容。

    openpyxl 只接受标量，dict / list 直接写入会抛 ValueError。
    报告的字段结构还会继续演进，导出不能假设每个字段永远是扁平值。
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return "、".join(str(_xls_value(v)) for v in value)
    if isinstance(value, dict):
        return "；".join("%s=%s" % (k, _xls_value(v)) for k, v in value.items())
    return str(value)


def _sheet_table(ws, headers, rows, widths=None):
    """在 ws 当前末尾追加一张带表头的表格。"""
    ws.append(list(headers))
    head_row = ws.max_row
    for col in range(1, len(headers) + 1):
        cell = ws.cell(row=head_row, column=col)
        cell.fill = _HEAD_FILL
        cell.font = _HEAD_FONT
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

    for row in rows:
        ws.append([_xls_value(v) for v in row])

    for row in ws.iter_rows(min_row=head_row + 1, max_row=ws.max_row):
        for cell in row:
            cell.alignment = Alignment(vertical='top', wrap_text=True)

    if widths:
        for idx, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(idx)].width = w

# ====================== 动作分析（真实姿态引擎） ======================
ANALYSIS_MODEL_DIR = os.path.join(BASE_DIR, 'ml_models')
ANALYSIS_CHART_DIR = os.path.join(app.config['UPLOAD_FOLDER'], 'analysis_charts')
VIDEO_DIR = os.path.join(app.config['UPLOAD_FOLDER'], 'videos')
os.makedirs(ANALYSIS_CHART_DIR, exist_ok=True)

ACTION_TYPES = ["发球", "正手攻球", "反手推挡", "正手弧圈", "反手弧圈", "搓球", "削球"]


def _action_analyzer():
    """获取动作分析器（进程内复用）。"""
    from action_analysis import get_analyzer
    return get_analyzer(model_dir=ANALYSIS_MODEL_DIR, chart_root=ANALYSIS_CHART_DIR)


def _save_uploaded_video(file_storage):
    """保存上传视频，返回相对路径（相对 uploads/videos）与绝对路径。"""
    ext = os.path.splitext(file_storage.filename or '')[1].lower()
    if ext not in {'.mp4', '.avi', '.mov', '.mkv'}:
        raise ValueError('仅支持 mp4 / avi / mov / mkv 视频')
    day = datetime.now().strftime('%Y%m%d')
    folder = os.path.join(VIDEO_DIR, day)
    os.makedirs(folder, exist_ok=True)
    filename = uuid.uuid4().hex + ext
    abs_path = os.path.join(folder, filename)
    file_storage.save(abs_path)
    return '%s/%s' % (day, filename), abs_path


def _video_abs_path(stored_path):
    """把数据库里存的视频路径还原成绝对路径（兼容历史绝对路径记录）。"""
    if not stored_path:
        return None
    if os.path.isabs(stored_path) and os.path.exists(stored_path):
        return stored_path
    candidate = os.path.join(VIDEO_DIR, stored_path)
    if os.path.exists(candidate):
        return candidate
    basename = os.path.basename(stored_path)
    for root, _dirs, files in os.walk(VIDEO_DIR):
        if basename in files:
            return os.path.join(root, basename)
    return None


def _video_url(stored_path):
    """把存储路径转换成可播放的 URL 路径。"""
    if not stored_path:
        return None
    abs_path = _video_abs_path(stored_path)
    if not abs_path:
        return None
    rel = os.path.relpath(abs_path, VIDEO_DIR).replace('\\', '/')
    return url_for('uploaded_video', filename=rel)


def _analysis_payload(analysis):
    """解析分析结果；历史记录（旧版随机数据）转换为统一结构。"""
    try:
        raw = json.loads(analysis.分析结果) if analysis.分析结果 else {}
    except Exception:
        raw = {}

    if raw.get('per_metric'):
        raw.setdefault('ok', True)
        raw.setdefault('score', analysis.标准度评分)
        raw.setdefault('rating', get_rating_label(analysis.标准度评分))
        raw.setdefault('legend', '')
        # 早期报告存盘时没有 weakest 字段，这里按逐项得分补出来，
        # 免得老记录在页面上"最弱环节"永远是空的。
        if not raw.get('weakest'):
            per_metric = {k: v for k, v in raw['per_metric'].items() if v}
            if per_metric:
                key, info = min(per_metric.items(),
                                key=lambda kv: float(kv[1].get('score') or 0))
                raw['weakest'] = {
                    'metric': key,
                    'label': info.get('label') or key,
                    'value': info.get('value'),
                    'unit': info.get('unit') or '',
                    'target': info.get('target') or [None, None],
                    'score': info.get('score'),
                }
        return raw

    # 旧版记录：只有分数和几句建议
    score = float(analysis.标准度评分 or 0)
    suggestions = [s for s in re.split(r'[;；\n]', analysis.改进建议 or '') if s.strip()]
    return {
        'ok': True,
        'legacy': True,
        'score': score,
        'rating': get_rating_label(score),
        'confidence': float(analysis.置信度 or 0.0),
        'per_metric': {},
        'radar': [],
        'series': None,
        'curve': None,
        'trajectory': None,
        'phases': [],
        'keyframes': [],
        'asset_id': analysis.图表路径 or '',
        'action': {'type': analysis.动作类型, 'predicted': analysis.动作类型,
                   'confidence': float(analysis.置信度 or 0.0), 'source': 'legacy', 'proba': {}},
        'weakest': None,
        'issues': [{'problem': s, 'cue': '', 'label': '建议', 'severity': '中'} for s in suggestions],
        'highlights': [],
        'drills': suggestions,
        'summary': analysis.改进建议 or '',
    }

@app.route('/uploads/videos/<path:filename>')
def uploaded_video(filename):
    """视频访问（支持子目录；历史文件名无扩展名时按 mp4 返回）。"""
    resp = send_from_directory(VIDEO_DIR, filename, conditional=True)
    if '.' not in os.path.basename(filename):
        resp.headers['Content-Type'] = 'video/mp4'
    return resp


@app.route('/analysis_assets/<path:filename>')
def analysis_asset(filename):
    """分析关键帧图片访问。"""
    return send_from_directory(ANALYSIS_CHART_DIR, filename, conditional=True)


@app.route('/action_analysis/upload', methods=['GET', 'POST'], endpoint='upload_analysis')
def upload_analysis():
    """上传视频并执行真实动作分析。"""
    players = Player.query.order_by(Player.选手ID).all()

    if request.method == 'POST':
        player_name = (request.form.get('player_name') or '').strip()
        action_type = (request.form.get('action_type') or '').strip()
        if action_type not in ACTION_TYPES:
            action_type = ''
        target_roi = (request.form.get('target_roi') or 'auto').strip()
        if target_roi not in {'auto', 'left', 'right', 'center'}:
            target_roi = 'auto'
        video = request.files.get('video')

        if not player_name or not video or not video.filename:
            flash('请填写选手名称并上传视频文件', 'warning')
            return redirect(url_for('upload_analysis'))

        try:
            rel_path, abs_path = _save_uploaded_video(video)
        except Exception as exc:
            flash(str(exc), 'danger')
            return redirect(url_for('upload_analysis'))

        try:
            result = _action_analyzer().analyze(
                abs_path,
                action_type=(action_type or None),
                stride=2,
                max_frames=480,
                roi=target_roi,
            )
        except Exception as exc:
            current_app.logger.error('动作分析失败: %s', exc, exc_info=True)
            flash('动作分析失败：%s' % exc, 'danger')
            return redirect(url_for('upload_analysis'))

        if not result.get('ok'):
            flash(result.get('reason') or '未能从视频中识别到有效动作', 'warning')
            return redirect(url_for('upload_analysis'))

        subject = result.get('subject') or {}
        if subject.get('multi_person') and subject.get('coverage', 1) < 0.85:
            flash('画面中检测到多人，已按位置锁定其中一个选手分析；'
                  '如果分析的不是本人，请在上传时把「分析对象」指定为左侧或右侧。', 'warning')
        for _w in (result.get('warnings') or []):
            flash(_w, 'warning')

        try:
            player = Player.query.filter_by(选手名称=player_name).first()
            if player is None:
                player = Player(选手名称=player_name, 性别='未填写', 种子标志='否')
                db.session.add(player)
                db.session.flush()
            final_type = action_type or result['action']['type']
            analysis = ActionAnalysis(
                选手ID=player.选手ID,
                视频路径=rel_path,
                分析时间=datetime.now(),
                动作类型=final_type,
                标准度评分=float(result['score']),
                分析结果=json.dumps(result, ensure_ascii=False),
                改进建议=result.get('summary') or '',
                置信度=float(result.get('confidence') or 0),
                图表路径=result.get('asset_id') or '',
            )
            db.session.add(analysis)
            db.session.commit()
            _best = result.get('best') or {}
            if result.get('n_swings'):
                flash('分析完成：共识别 %d 个有效动作，平均 %.1f 分（%s）；最佳为第 %s 板 %.1f 分（%s）' % (
                    result.get('n_swings') or 0, result['score'], result['rating'],
                    _best.get('index'), float(_best.get('score') or 0), _best.get('rating') or ''), 'success')
            else:
                flash('分析完成：%s 综合评分 %.1f 分（%s）' % (final_type, result['score'], result['rating']), 'success')
            return redirect(url_for('analysis_detail', analysis_id=analysis.分析ID))
        except Exception as exc:
            db.session.rollback()
            current_app.logger.error('保存分析结果失败: %s', exc, exc_info=True)
            flash('保存分析结果失败：%s' % exc, 'danger')
            return redirect(url_for('upload_analysis'))

    info = {}
    try:
        info = _action_analyzer().model_info
    except Exception as exc:
        info = {'available': False, 'note': '模型未就绪：%s' % exc}

    try:
        from action_analysis.reference import standard_info as _std_info
        standards = {a: _std_info(a) for a in ACTION_TYPES}
        measured = sum(1 for v in standards.values() if v['source'] == 'measured')
        ruler = {
            'measured': measured,
            'total': len(ACTION_TYPES),
            'n_swings': sum(v.get('n', 0) for v in standards.values() if v['source'] == 'measured'),
            'generated_at': next((v.get('generated_at') for v in standards.values()
                                  if v.get('generated_at')), ''),
        }
    except Exception:
        ruler = {'measured': 0, 'total': len(ACTION_TYPES), 'n_swings': 0, 'generated_at': ''}

    return render_template('upload_analysis.html',
                           players=players,
                           action_types=ACTION_TYPES,
                           model_info=info,
                           ruler=ruler)


@app.route('/analysis/<int:analysis_id>', methods=['GET'], endpoint='analysis_detail')
def analysis_detail(analysis_id):
    """动作分析详情：指标、分阶段、逐项评分与技术建议。"""
    analysis = ActionAnalysis.query.get_or_404(analysis_id)
    player = Player.query.get(analysis.选手ID)
    payload = _analysis_payload(analysis)

    keyframe_urls = []
    asset_id = payload.get('asset_id') or analysis.图表路径
    swing_cards = []
    for sw in payload.get('swings') or []:
        kfs = []
        for kf in sw.get('keyframes') or []:
            if asset_id and isinstance(kf, dict) and kf.get('file'):
                chips = []
                for d in kf.get('deltas') or []:
                    nd = int(d.get('decimals') or 1)
                    dv = float(d.get('delta') or 0)
                    sign = '+' if dv > 0 else ('-' if dv < 0 else '')
                    chips.append({
                        'label': d.get('label') or '',
                        'unit': d.get('unit') or '',
                        'text': '%s%.*f%s' % (sign, nd, abs(dv), d.get('unit') or ''),
                        'cls': 'up' if dv > 0 else ('down' if dv < 0 else 'same'),
                        'detail': '%s → %s' % (d.get('user'), d.get('std')),
                    })
                kfs.append({
                    'slot': kf.get('slot'),
                    'label': kf.get('label') or '',
                    'url': url_for('analysis_asset', filename='%s/%s' % (asset_id, kf['file'])),
                    'deltas': kf.get('deltas') or [],
                    'chips': chips,
                    'notes': kf.get('notes') or [],
                    'skipped': kf.get('skipped') or [],
                    'clamped': bool(kf.get('clamped')),
                })
        swing_cards.append({'sw': sw, 'keyframes': kfs})
    if not swing_cards:
        for name in payload.get('keyframes') or []:
            fname = name if isinstance(name, str) else (name or {}).get('file')
            if asset_id and fname:
                keyframe_urls.append(url_for('analysis_asset', filename='%s/%s' % (asset_id, fname)))

    return render_template('analysis_detail.html',
                           analysis=analysis,
                           player=player,
                           report=payload,
                           keyframe_urls=keyframe_urls,
                           swing_cards=swing_cards,
                           action_types=ACTION_TYPES,
                           video_url=_video_url(analysis.视频路径))


@app.route('/action_analysis', methods=['GET'], endpoint='analysis_list')
def analysis_list():
    """动作分析记录列表，支持按选手/动作类型筛选。"""
    player_id = request.args.get('player_id', type=int)
    action_type = request.args.get('action_type', '')

    query = ActionAnalysis.query
    if player_id:
        query = query.filter_by(选手ID=player_id)
    if action_type:
        query = query.filter_by(动作类型=action_type)
    analyses = query.order_by(ActionAnalysis.分析时间.desc()).all()

    analyses_by_player = {}
    for item in analyses:
        bucket = analyses_by_player.setdefault(item.选手ID, {
            'player_name': (Player.query.get(item.选手ID).选手名称 if Player.query.get(item.选手ID) else '未知选手'),
            'analyses': []
        })
        bucket['analyses'].append(item)

    stats = {
        'total': len(analyses),
        'avg_score': round(sum(a.标准度评分 or 0 for a in analyses) / len(analyses), 1) if analyses else 0,
        'players': len(analyses_by_player),
        'best': max(analyses, key=lambda a: a.标准度评分 or 0) if analyses else None,
    }

    return render_template('analysis_list.html',
                           analyses_by_player=analyses_by_player,
                           analyses=analyses,
                           players=Player.query.order_by(Player.选手ID).all(),
                           action_types=ACTION_TYPES,
                           current_player=player_id,
                           current_action=action_type,
                           stats=stats,
                           get_rating_label=get_rating_label)


@app.route('/video_analysis', endpoint='video_analysis_page')
def video_analysis():
    """视频分析工作室：最近的分析视频与关键帧。"""
    recent = ActionAnalysis.query.order_by(ActionAnalysis.分析时间.desc()).limit(12).all()
    items = []
    for item in recent:
        payload = _analysis_payload(item)
        asset_id = payload.get('asset_id') or item.图表路径
        items.append({
            'analysis': item,
            'player': Player.query.get(item.选手ID),
            'score': payload.get('score'),
            'rating': payload.get('rating'),
            'video_url': _video_url(item.视频路径),
            'thumb': url_for('analysis_asset', filename='%s/contact.jpg' % asset_id) if asset_id else None,
        })
    return render_template('video_analysis.html', items=items)


@app.route('/video_analysis/<int:analysis_id>', endpoint='video_analysis_detail_page')
def video_analysis_detail(analysis_id):
    """视频分析详情直接复用分析详情页。"""
    return redirect(url_for('analysis_detail', analysis_id=analysis_id))


@app.route('/analysis/<int:analysis_id>/reanalyze', methods=['POST'])
def reanalyze_analysis(analysis_id):
    """用同一段视频换个分析对象重跑一次（不用重新上传）。"""
    analysis = ActionAnalysis.query.get_or_404(analysis_id)
    roi = (request.form.get('target_roi') or 'auto').strip()
    if roi not in {'auto', 'left', 'right', 'center'}:
        roi = 'auto'
    action_type = (request.form.get('action_type') or '').strip()
    if action_type not in ACTION_TYPES:
        action_type = analysis.动作类型

    abs_path = _video_abs_path(analysis.视频路径)
    if not abs_path:
        flash('原始视频文件已不存在，请重新上传后再分析', 'warning')
        return redirect(url_for('analysis_detail', analysis_id=analysis_id))

    try:
        result = _action_analyzer().analyze(
            abs_path, action_type=action_type, stride=2, max_frames=480, roi=roi
        )
    except Exception as exc:
        current_app.logger.error('重新分析失败: %s', exc, exc_info=True)
        flash('重新分析失败：%s' % exc, 'danger')
        return redirect(url_for('analysis_detail', analysis_id=analysis_id))

    if not result.get('ok'):
        flash(result.get('reason') or '未能识别到有效动作', 'warning')
        return redirect(url_for('analysis_detail', analysis_id=analysis_id))
    for _w in (result.get('warnings') or []):
        flash(_w, 'warning')

    try:
        analysis.动作类型 = action_type
        analysis.标准度评分 = float(result['score'])
        analysis.分析结果 = json.dumps(result, ensure_ascii=False)
        analysis.改进建议 = result.get('summary') or ''
        analysis.置信度 = float(result.get('confidence') or 0)
        analysis.图表路径 = result.get('asset_id') or ''
        analysis.分析时间 = datetime.now()
        db.session.commit()
        _best = result.get('best') or {}
        if result.get('n_swings'):
            flash('已重新分析：共识别 %d 个动作，平均 %.1f 分，最佳第 %s 板 %.1f 分（分析对象：%s）' % (
                result.get('n_swings') or 0, result['score'], _best.get('index'),
                float(_best.get('score') or 0),
                {'left': '左侧选手', 'right': '右侧选手', 'center': '画面中间'}.get(roi, '自动判断')), 'success')
        else:
            flash('已重新分析：%s 综合评分 %.1f 分（分析对象：%s）' % (
                action_type, result['score'],
                {'left': '左侧选手', 'right': '右侧选手', 'center': '画面中间'}.get(roi, '自动判断')), 'success')
    except Exception as exc:
        db.session.rollback()
        current_app.logger.error('保存重新分析结果失败: %s', exc, exc_info=True)
        flash('保存失败：%s' % exc, 'danger')

    return redirect(url_for('analysis_detail', analysis_id=analysis_id))


@app.route('/analysis/<int:analysis_id>/delete', methods=['POST'])
def delete_analysis(analysis_id):
    """删除一条分析记录。"""
    analysis = ActionAnalysis.query.get_or_404(analysis_id)
    db.session.delete(analysis)
    db.session.commit()
    flash('分析记录已删除', 'success')
    return redirect(url_for('analysis_list'))


def _build_analysis_workbook(analyses):
    """把分析记录导出成 Excel 报告。"""
    wb = Workbook()
    ws = wb.active
    ws.title = '动作分析汇总'
    headers = ['选手', '动作类型', '评分', '等级', '基准吻合度', '轨迹吻合度', '置信度', '分析时间', '主要问题']
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='1F2937')
        cell.alignment = Alignment(horizontal='center', vertical='center')

    for item in analyses:
        player = Player.query.get(item.选手ID)
        payload = _analysis_payload(item)
        issues = '；'.join(i.get('problem', '') for i in payload.get('issues', [])[:3])
        curve = payload.get('curve') or {}
        traj = payload.get('trajectory') or {}
        ws.append([
            player.选手名称 if player else '未知',
            item.动作类型,
            float(item.标准度评分 or 0),
            payload.get('rating', ''),
            ('%.0f%%' % curve['match']) if curve.get('match') is not None else '—',
            ('%.0f%%' % traj['match']) if traj.get('match') is not None else '—',
            round(float(item.置信度 or 0), 3),
            item.分析时间.strftime('%Y-%m-%d %H:%M') if item.分析时间 else '',
            issues,
        ])

    widths = [14, 14, 8, 10, 12, 12, 10, 18, 60]
    for idx, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.freeze_panes = 'A2'

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)
    return output


@app.route('/export/player/<int:player_id>')
def export_player_data(player_id):
    player = Player.query.get_or_404(player_id)
    analyses = ActionAnalysis.query.filter_by(选手ID=player_id).order_by(ActionAnalysis.分析时间.desc()).all()
    return send_file(
        _build_analysis_workbook(analyses),
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name='%s_动作分析.xlsx' % player.选手名称,
    )


@app.route('/export/all')
def export_all_data():
    analyses = ActionAnalysis.query.order_by(ActionAnalysis.分析时间.desc()).all()
    return send_file(
        _build_analysis_workbook(analyses),
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name='全部动作分析.xlsx',
    )

if __name__ == '__main__':
    port = int(os.environ.get('PORT', '5002'))
    app.run(host='127.0.0.1', port=port, debug=os.environ.get('FLASK_DEBUG') == '1', threaded=True)
