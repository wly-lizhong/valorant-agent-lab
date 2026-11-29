"""Bounded, opt-in evidence capture. Diagnostic state is never a policy input."""
from __future__ import annotations
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .dataset import sha256, write_json
from .scenario import noop

EVENT_LABELS = {
    'first_move_request': '首次请求移动', 'first_fire_request': '首次请求开枪',
    'shot': '实际射击', 'hit': '命中', 'kill': '击杀',
    'move_request_after_kill': '击杀后首次请求移动', 'translation_after_kill': '击杀后首次发生位移',
    'idle_2s': '连续两秒没有操作', 'periodic': '间隔采样', 'final': '回合结束',
}


class EpisodeDiagnostics:
    def __init__(self, directory, config, *, frame_limit=24, interval=40):
        if type(frame_limit) is not int or not 2 <= frame_limit <= 100:
            raise ValueError('Diagnostic frame limit must be in [2, 100]')
        if type(interval) is not int or interval < 1:
            raise ValueError('Diagnostic interval must be positive')
        self.directory, self.config = Path(directory), config
        self.period = config['action_repeat'] / config['physics_hz']
        self.frame_limit, self.interval = frame_limit, interval
        self.frames, self.events = [], []
        self.seen, self.idle, self.steps = set(), 0, 0
        self.last_kill = None
        self.move_after_kill = self.translation_after_kill = False
        self.transitions = self.action_changes = self.move_changes = self.yaw_reversals = 0
        self.previous = None
        self.last_direction = 0
        self.event_overflow = 0

    def _frame(self, pixels, index, events, timing):
        directory = self.directory / 'diagnostic-frames'
        directory.mkdir(exist_ok=True)
        path = directory / f'{len(self.frames):03d}.png'
        Image.fromarray(pixels).save(path)
        self.frames.append({'path': path.relative_to(self.directory).as_posix(),
            'sha256': sha256(path), 'observation_index': index,
            'simulation_seconds': index * self.period, 'timing': timing,
            'events': events, 'visible_target': None,
            'visibility_note': '待人工核对画面；敌人存在不等于进入视野。'})

    def record(self, index, before_frame, action, before, after, decision):
        if index != self.steps:
            raise ValueError('Diagnostic steps must be contiguous')
        self.steps += 1
        events = []
        moving = bool(np.any(action[:2] != 0))
        for name, condition in (('first_move_request', moving), ('first_fire_request', bool(action[6]))):
            if condition and name not in self.seen:
                self.seen.add(name); events.append(name)
        if self.last_kill is not None and index > self.last_kill:
            if moving and not self.move_after_kill:
                events.append('move_request_after_kill'); self.move_after_kill = True
            if (not self.translation_after_kill and 'position' in before and 'position' in after
                    and np.linalg.norm(np.asarray(after['position']) - np.asarray(before['position'])) > .001):
                events.append('translation_after_kill'); self.translation_after_kill = True
        for counter, name in (('shots', 'shot'), ('hits', 'hit'), ('kills', 'kill')):
            if after.get(counter, 0) > before.get(counter, 0):
                events.append(name)
        if 'kill' in events:
            self.last_kill = index
            self.move_after_kill = self.translation_after_kill = False
        self.idle = self.idle + 1 if np.array_equal(action, noop(self.config)) else 0
        if self.idle == max(1, int(round(2 / self.period))):
            events.append('idle_2s')
        if self.previous is not None:
            self.transitions += 1
            self.action_changes += int(not np.array_equal(action, self.previous))
            self.move_changes += int(not np.array_equal(action[:3], self.previous[:3]))
        direction = int(np.sign(self.config['yaw_bins'][int(action[3])]))
        if direction:
            self.yaw_reversals += int(self.last_direction != 0 and direction != self.last_direction)
            self.last_direction = direction
        self.previous = action.copy()
        for event in events:
            if len(self.events) < 200:
                self.events.append({'event': event, 'action_index': index,
                    'after_simulation_seconds': (index + 1) * self.period,
                    'action': action.tolist(),
                    'fire_probability': decision['head_probabilities'][6][1]})
            else:
                self.event_overflow += 1
        # Reserve one final image and at least half the capacity for event frames.
        periodic = index % self.interval == 0 and len(self.frames) < self.frame_limit // 2
        if len(self.frames) < self.frame_limit - 1 and (events or periodic):
            self._frame(before_frame, index, events or ['periodic'], 'pre_action')

    def finish(self, frame, final):
        self._frame(frame, self.steps, ['final'], 'post_action_final')
        summary = {'schema': 'valorant-gameplay-diagnostics-v1',
            'steps': self.steps, 'step_seconds': self.period,
            'events': self.events, 'events_omitted': self.event_overflow, 'frames': self.frames,
            'success': bool(final.get('is_success')), 'actual_shots': final.get('shots', 0),
            'actual_hits': final.get('hits', 0), 'actual_kills': final.get('kills', 0),
            'trailing_noop_steps': self.idle,
            'action_switch_fraction': self.action_changes / max(1, self.transitions),
            'movement_switch_fraction': self.move_changes / max(1, self.transitions),
            'yaw_reversals_per100steps': 100 * self.yaw_reversals / max(1, self.steps),
            'visibility_automatically_inferred': False,
            'note': '动作切换不等于不流畅，低切换也可能是停住。请结合画面与完整任务结果判断。'}
        write_json(self.directory / 'diagnostics.json', summary)
        write_json(self.directory / 'visibility-review.json', {
            'schema': 'valorant-visibility-review-v1', 'use': 'analysis_only_not_training_labels',
            'frames': [{'path': f['path'], 'sha256': f['sha256'], 'visible_target': None,
                        'aim_on_target': None, 'comment': ''} for f in self.frames]})
        return {'path': 'diagnostics.json', 'sha256': sha256(self.directory / 'diagnostics.json'),
                'frames': len(self.frames), 'visibility_review_required': True}


def render_diagnostics(report_path, output):
    """Offline Chinese evidence page; no remote assets or executable episode content."""
    report_path, output = Path(report_path).resolve(), Path(output).resolve()
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['split'] not in ('train', 'dev'):
        raise ValueError('Diagnostic review is limited to train/dev; keep validation/test sealed')
    if output.exists():
        raise FileExistsError('Previous diagnostic review is retained')
    if output.parent != report_path.parent:
        raise ValueError('Save the HTML beside report.json so relative evidence links remain portable')
    sections = []
    for index, episode in enumerate(report['episodes']):
        directory = (report_path.parent / episode.get('artifact_directory', f'episode-{index:04d}')).resolve()
        if not directory.is_relative_to(report_path.parent):
            raise ValueError('Diagnostic evidence escaped the report directory')
        path = directory / 'diagnostics.json'
        if not path.is_file():
            continue
        expected = episode.get('diagnostics', {}).get('sha256')
        if expected and sha256(path) != expected:
            raise ValueError('Diagnostic summary checksum mismatch')
        data = json.loads(path.read_text(encoding='utf-8'))
        timeline = ''.join('<tr><td>' + html.escape(f"{e['after_simulation_seconds']:.2f}")
            + '</td><td>' + html.escape(EVENT_LABELS.get(e['event'], e['event']))
            + '</td><td>' + html.escape(f"{e['fire_probability']:.3f}") + '</td></tr>' for e in data['events'])
        figures = []
        for frame in data['frames']:
            image = (directory / frame['path']).resolve()
            if not image.is_relative_to(directory) or sha256(image) != frame['sha256']:
                raise ValueError('Diagnostic image path/checksum mismatch')
            labels = '、'.join(EVENT_LABELS.get(e, e) for e in frame['events'])
            figures.append('<figure><img src="' + html.escape(image.relative_to(output.parent).as_posix(), quote=True)
                + '"><figcaption>' + html.escape(f"{frame['simulation_seconds']:.2f} 秒 · {labels} · {frame['timing']}")
                + '</figcaption></figure>')
        sections.append('<section><h2>' + html.escape(f"场景 {episode['engine_seed']} · {'完成' if data['success'] else '未完成'}")
            + '</h2><p>' + html.escape(f"实际射击 {data['actual_shots']}，命中 {data['actual_hits']}，击杀 {data['actual_kills']}；尾部未操作 {data['trailing_noop_steps']} 步")
            + '</p><details><summary>事件时间与开枪概率（动作执行后计时）</summary>'
            + '<table><tr><th>秒</th><th>事件</th><th>执行前开枪概率</th></tr>' + timeline
            + '</table></details><div class="frames">' + ''.join(figures) + '</div></section>')
    if not sections:
        raise ValueError('No diagnostic frames; re-evaluate a small selected set with --diagnostics')
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>游戏失败过程检查</title>'
    document += '<style>body{font:16px system-ui;max-width:1200px;margin:24px auto;background:#111923;color:#eee}section{border-top:1px solid #456;padding:12px}.frames{display:flex;flex-wrap:wrap}figure{margin:8px}img{width:384px;image-rendering:auto}figcaption{max-width:384px;font-size:13px}</style>'
    document += '<h1>游戏过程检查</h1><p>只读诊断。请核对敌人是否实际进入画面、瞄准是否正确，以及击杀后有没有继续移动。此页不生成训练标签。</p>'
    document += '<p>' + html.escape('数据分区：' + report['split'] + '；时钟：' + report['clock']) + '</p>'
    document += ''.join(sections) + '</html>'
    output.write_text(document, encoding='utf-8')
    return output
