#!/usr/bin/env python3
"""
test_score_constants.py — 점수 계산 코드 상수의 근거 기록

CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/test_score_constants.py -v
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator import (
    collision_fault,
    dynamics,
    metrics,
    route_departure,
    safe_distance,
    score_constants,
)
from evaluator.safety_score_engine import profile_fingerprint


def test_values_are_the_module_constants_used_in_computation():
    """snapshot 에 적힌 값 = 계산에 쓰인 값 — 복사본이 아니라 같은 상수다."""
    snap = score_constants.constants_snapshot()
    assert snap['M-03.reaction_time_s']['value'] == safe_distance.REACTION_TIME_S
    assert snap['M-03.friction']['value'] == safe_distance.FRICTION
    assert snap['M-04.horizon_s']['value'] == metrics.TTC_HORIZON_S
    assert snap['M-04.step_s']['value'] == metrics.TTC_STEP_S
    assert math.isclose(snap['M-04.ahead_angle_deg']['value'], 30.0)
    assert math.isclose(snap['M-04.behind_angle_deg']['value'], 150.0)
    assert snap['comfort.segment_s']['value'] == dynamics.COMFORT_SEGMENT_S
    assert snap['M-14.avoidance_window_m']['value'] == route_departure.AVOIDANCE_WINDOW_M
    assert snap['gate.stopped_speed_mps']['value'] == collision_fault.STOPPED_SPEED_MPS


def test_every_constant_carries_layer_source_validated():
    for c in score_constants.SCORE_CONSTANTS:
        assert c.layer in {'B', 'C', 'D'}, c.key
        assert c.source.strip(), c.key
        assert isinstance(c.validated, bool), c.key
    keys = [c.key for c in score_constants.SCORE_CONSTANTS]
    assert len(keys) == len(set(keys))


def test_changing_a_code_constant_changes_the_fingerprint(tmp_path, monkeypatch):
    """프로파일 파일이 같아도 코드 상수가 다르면 다른 채점 기준이다."""
    profile = tmp_path / 'profile.yaml'
    profile.write_text('metrics: {}', encoding='utf-8')
    before = profile_fingerprint(profile)
    changed = tuple(
        score_constants.ScoreConstant(c.key, 2.0, c.unit, c.layer, c.source)
        if c.key == 'M-03.reaction_time_s' else c
        for c in score_constants.SCORE_CONSTANTS)
    monkeypatch.setattr(score_constants, 'SCORE_CONSTANTS', changed)
    assert profile_fingerprint(profile) != before


def _fingerprint_after(tmp_path, monkeypatch, change):
    profile = tmp_path / 'profile.yaml'
    profile.write_text('metrics: {}', encoding='utf-8')
    before = profile_fingerprint(profile)
    monkeypatch.setattr(score_constants, 'SCORE_CONSTANTS', tuple(
        change(c) if c.key == 'M-03.reaction_time_s' else c
        for c in score_constants.SCORE_CONSTANTS))
    return before, profile_fingerprint(profile)


def test_changing_only_a_layer_changes_the_fingerprint(tmp_path, monkeypatch):
    """한 수치의 `layer` 만 바꿔도 다르다."""
    before, after = _fingerprint_after(tmp_path, monkeypatch, lambda c: score_constants.ScoreConstant(
        c.key, c.value, c.unit, 'D', c.source, c.validated))
    assert after != before


def test_changing_only_a_source_changes_the_fingerprint(tmp_path, monkeypatch):
    """세 필드도 내용이므로 `source` 가 바뀌면 fingerprint 가 바뀐다."""
    before, after = _fingerprint_after(tmp_path, monkeypatch, lambda c: score_constants.ScoreConstant(
        c.key, c.value, c.unit, c.layer, c.source + ' (수정)', c.validated))
    assert after != before


def test_changing_only_validated_changes_the_fingerprint(tmp_path, monkeypatch):
    before, after = _fingerprint_after(tmp_path, monkeypatch, lambda c: score_constants.ScoreConstant(
        c.key, c.value, c.unit, c.layer, c.source, not c.validated))
    assert after != before


def test_same_constants_give_the_same_fingerprint(tmp_path):
    """인수 조건 ② 앞 절 — 같은 내용이면 같다."""
    profile = tmp_path / 'profile.yaml'
    profile.write_text('metrics: {}', encoding='utf-8')
    assert profile_fingerprint(profile) == profile_fingerprint(profile)


def test_junction_heading_tolerance_is_recorded():
    """[2026-12-03] 교차로 방향 조건 허용각 — C 계층(PAVE 녹화로 확인)."""
    snap = score_constants.constants_snapshot()
    entry = snap['M-03.junction_heading_tolerance_deg']
    assert entry['value'] == safe_distance.JUNCTION_HEADING_TOLERANCE_DEG == 30.0
    assert entry['layer'] == 'C'
