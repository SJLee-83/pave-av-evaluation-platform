#!/usr/bin/env python3
"""
test_safety_score_engine.py — M-03 safe_distance_violation_ratio · M-14
route_departure_m · 승차감 항목 comfort [2026-09-26] 반영 시험

CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/test_safety_score_engine.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.dynamics import ComfortSegment
from evaluator.safety_score_engine import ScoreInputs, compute_safety_score


def _minimal_profile():
    """`policies/scoring_profile.yaml`(2026-09-22 임시 개정)의 최소 재현.
    실제 파일이 바뀌어도 이 시험이 흔들리지 않게 이 안에서만 정의한다.
    """
    return {
        'metrics': {
            'M-01_M-02': {
                'rule': {
                    'no_collision': 1.0,
                    'static_object_single': 0.5,
                    'static_object_multi': 0.0,
                    'pedestrian_or_cyclist_or_vehicle': 0.0,
                },
            },
            'M-03': {'mode': 'safe_distance_violation_ratio',
                     'no_lead_vehicle_score': 1.0},
            'M-04': {'threshold_s': 0.95, 'no_collision_predicted_score': 1.0},
            'comfort': {
                'min_lon_accel_mps2': -4.05, 'max_lon_accel_mps2': 2.40,
                'max_abs_lat_accel_mps2': 4.89, 'max_abs_yaw_rate_rps': 0.95,
                'max_abs_yaw_accel_rps2': 1.93, 'max_abs_lon_jerk_mps3': 4.13,
                'max_abs_mag_jerk_mps3': 8.37, 'no_segment_score': 1.0,
            },
            'M-14': {'m_max': 50, 'no_sample_score': 1.0},
        },
        'combine': {
            'gate': 'M-01_M-02',
            'weighted_average': {
                'M-03': 0.2, 'M-04': 0.2, 'comfort': 0.2, 'M-12': 0.2,
                'M-14': 0.2,
            },
        },
    }


def _inputs(**overrides):
    base = dict(
        safe_distance_violation_ratio=None,
        route_departure_m=None,
        min_ttc_s=None,
        comfort_segments=(),
        # M-12 가 없는 실행은 채점 불가(상태 C)라 산식에 오지 않는다 [2026-09-27].
        completion_rate=1.0,
        at_fault_collision_count=0,
        at_fault_static_collision_count=0,
    )
    base.update(overrides)
    return ScoreInputs(**base)


def test_m03_no_violation_scores_full_marks(tmp_path):
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')  # fingerprint 용
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(safe_distance_violation_ratio=0.0, completion_rate=1.0))
    assert result.subscores['M-03'] == pytest.approx(1.0)


def test_m03_full_violation_scores_zero(tmp_path):
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(safe_distance_violation_ratio=1.0, completion_rate=1.0))
    assert result.subscores['M-03'] == pytest.approx(0.0)


def test_m03_partial_violation_scores_proportionally(tmp_path):
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(safe_distance_violation_ratio=0.3, completion_rate=1.0))
    assert result.subscores['M-03'] == pytest.approx(0.7)


def test_m03_none_is_pass_not_missing(tmp_path):
    """앞차가 한 번도 없었던 실행 — 어길 대상이 없었으므로 통과(1.0)다.
    M-04 의 「충돌 예측 없음 = 통과」와 같은 처리 [2026-09-27 — 재정규화 제거].
    """
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(safe_distance_violation_ratio=None, completion_rate=1.0))
    assert result.subscores['M-03'] == pytest.approx(1.0)
    assert result.missing == ()


def test_m14_on_path_scores_full_marks(tmp_path):
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(route_departure_m=0.0, completion_rate=1.0))
    assert result.subscores['M-14'] == pytest.approx(1.0)


def test_m14_scales_with_m_max():
    """m_max=50 일 때 25m 이탈은 절반 점수다 (식 검증용 — 운영값은 5)."""
    from evaluator.safety_score_engine import _score_m14
    assert _score_m14({'m_max': 50}, 25.0) == pytest.approx(0.5)


def test_m14_beyond_m_max_is_clamped_to_zero():
    """SafeBench 코드판과 달리 이 결합식은 [0,1] 로 자른다(다른 서브스코어와
    범위를 맞추기 위해) — safety_score_engine.py 참고."""
    from evaluator.safety_score_engine import _score_m14
    assert _score_m14({'m_max': 50}, 999.0) == pytest.approx(0.0)


def test_m14_none_is_pass_not_missing(tmp_path):
    """표본이 전부 정적 장애물 회피 구간이었던 실행 — 판정할 표본이 없어
    통과(1.0)다 [2026-09-27 — 재정규화 제거]."""
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(route_departure_m=None, completion_rate=1.0))
    assert result.subscores['M-14'] == pytest.approx(1.0)
    assert result.missing == ()


def test_m12_none_is_not_scored(tmp_path):
    """경로·궤적 결손 실행은 채점 불가(상태 C)라 산식에 오면 안 된다 —
    오면 배선 오류로 알린다(`computation_failed`) [2026-09-27]."""
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    with pytest.raises(ValueError):
        compute_safety_score(_minimal_profile(), profile_path,
                             _inputs(completion_rate=None))


def test_weights_are_fixed_without_renormalisation(tmp_path):
    """판정 대상이 없는 지표가 있어도 가중치는 바뀌지 않는다 [2026-09-27].
    M-03·M-14·승차감이 전부 「대상 없음」(통과)이고 M-12 가 0.5 면
    (1 + 1 + 1 + 0.5 + 1) / 5 = 0.9 — 재정규화였다면 M-12 비중이 커졌다."""
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(completion_rate=0.5))
    assert result.missing == ()
    assert result.effective_weights == pytest.approx(
        {'M-03': 0.2, 'M-04': 0.2, 'comfort': 0.2, 'M-12': 0.2, 'M-14': 0.2})
    assert result.value == pytest.approx(0.9)


def test_m04_none_is_pass_not_missing(tmp_path):
    """3 s 안에 충돌 예측이 없었던 실행 — nuPlan 의 TTC `inf`(통과) 에 해당한다.
    결측으로 빼고 재정규화하지 않고 1.0 을 준다 [2026-09-25 결정].
    """
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(min_ttc_s=None, completion_rate=1.0))
    assert result.subscores['M-04'] == pytest.approx(1.0)
    assert 'M-04' not in result.missing


@pytest.mark.parametrize('ttc, expected', [
    (0.5, 0.0),
    (0.95, 0.0),   # 임계값 초과여야 통과 — 같으면 0
    (0.96, 1.0),
    (2.5, 1.0),
])
def test_m04_threshold_is_strictly_greater(tmp_path, ttc, expected):
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(min_ttc_s=ttc, completion_rate=1.0))
    assert result.subscores['M-04'] == pytest.approx(expected)


def test_total_counts_m04_pass_in_the_denominator(tmp_path):
    """승차감만 실패하고 나머지가 만점이면 M-04(통과)도 분모에 든다 — 결측
    제외였다면 3/4=0.75 인 것이 4/5 가 된다 [2026-09-26 — M-06·M-07 두 항이
    comfort 하나로 바뀌어 5/6 -> 4/5].
    """
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        _minimal_profile(), profile_path,
        _inputs(safe_distance_violation_ratio=0.0, min_ttc_s=None,
                comfort_segments=[_segment(min_lon_accel=-5.0)],
                completion_rate=1.0, route_departure_m=0.0))
    assert result.subscores['comfort'] == pytest.approx(0.0)
    assert result.value == pytest.approx(4 / 5, abs=1e-3)


# ============================================================== comfort [2026-09-26]

def _segment(**overrides):
    """여섯 값이 모두 넉넉히 기준 안인 1 s 구간. 하나씩 바꿔 판정을 본다."""
    base = dict(min_lon_accel=-1.0, max_lon_accel=1.0, max_abs_lat_accel=1.0,
                max_abs_yaw_rate=0.1, max_abs_yaw_accel=0.1,
                max_abs_lon_jerk=1.0, max_abs_mag_jerk=1.0)
    base.update(overrides)
    return ComfortSegment(**base)


def _score(**overrides):
    return compute_safety_score(_minimal_profile(), __file__, _inputs(**overrides))


def test_comfort_is_the_ratio_of_passing_segments():
    """Bench2Drive Segment Smoothness — 합격 구간 수 / 구간 수."""
    segments = [_segment()] * 3 + [_segment(max_abs_lon_jerk=5.0)]
    assert _score(comfort_segments=segments).subscores['comfort'] == pytest.approx(0.75)


def test_moderate_braking_passes():
    """★ 부호 버그 회귀. 감속 3.0(= a -3.0)은 nuPlan 하한 -4.05 안이다."""
    result = _score(comfort_segments=[_segment(min_lon_accel=-3.0)])
    assert result.subscores['comfort'] == 1.0


@pytest.mark.parametrize('field, value', [
    ('min_lon_accel', -4.05),       # 경계값 자체는 밖 — 엄격 부등호
    ('max_lon_accel', 2.40),
    ('max_abs_lat_accel', 4.89),
    ('max_abs_yaw_rate', 0.95),
    ('max_abs_yaw_accel', 1.93),
    ('max_abs_lon_jerk', 4.13),
    ('max_abs_mag_jerk', 8.37),     # ★ 크기 저크 — 종전에는 무효였던 기준
])
def test_each_of_the_six_checks_fails_the_segment(field, value):
    """여섯 판정 중 **하나만** 걸려도 그 구간은 불합격이다 (nuPlan `np.all`)."""
    result = _score(comfort_segments=[_segment(**{field: value})])
    assert result.subscores['comfort'] == 0.0


def test_comfort_without_segments_is_pass():
    """주행이 1 s 미만이면 판정할 구간이 없어 통과(1.0)다 [2026-09-27 —
    재정규화 제거]."""
    result = _score(comfort_segments=[])
    assert result.subscores['comfort'] == pytest.approx(1.0)
    assert result.missing == ()


def test_m14_profile_is_lane_relative():
    """운영 프로파일의 M-14 는 차로 기준 정규화다 [2026-12-03 — 종전 m_max 5 m].
    점수는 차로 기준 비율 r 로만 정해지고 미터 값은 쓰지 않는다."""
    import yaml

    from evaluator.safety_score_engine import _score_m14
    path = os.path.join(os.path.dirname(__file__), '..', '..', '..',
                        'policies', 'scoring_profile.yaml')
    with open(path, encoding='utf-8') as f:
        profile = yaml.safe_load(f)
    cfg = profile['metrics']['M-14']
    assert cfg['mode'] == 'lane_relative'
    assert 'm_max' not in cfg
    assert _score_m14(cfg, 3.4, 0.25) == pytest.approx(0.75)
    # 차체 전체가 차로 밖(r >= 1)이면 0 점 — 종전 5 m 는 2.83 m 에서 0.43 점이었다.
    assert _score_m14(cfg, 2.83, 1.0) == pytest.approx(0.0)
    assert _score_m14(cfg, 9.0, 3.2) == pytest.approx(0.0)
    assert _score_m14(cfg, None, None) == pytest.approx(1.0)


def test_m14_lane_relative_uses_ratio_not_metres(tmp_path):
    profile = _minimal_profile()
    profile['metrics']['M-14'] = {'mode': 'lane_relative', 'no_sample_score': 1.0}
    profile_path = tmp_path / 'profile.yaml'
    profile_path.write_text('placeholder', encoding='utf-8')
    result = compute_safety_score(
        profile, profile_path,
        _inputs(route_departure_m=1.13, route_departure_ratio=1.13 / 3.08))
    assert result.subscores['M-14'] == pytest.approx(1.0 - 1.13 / 3.08)


def test_profile_weights_follow_navsim_v2_with_ttc_share_split(tmp_path):
    """운영 프로파일의 가중치 [2026-09-27] — NAVSIM v2 Table 1(EP 5, LK·승차감 2) +
    TTC 몫 5 를 M-03·M-04 가 반씩(2.5, D). M-03 만 전부 위반(0점)이고 나머지
    만점이면 1 - 2.5/14."""
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', '..', '..',
                        'policies', 'scoring_profile.yaml')
    with open(path, encoding='utf-8') as f:
        profile = yaml.safe_load(f)
    assert profile['combine']['weighted_average'] == {
        'M-03': 2.5, 'M-04': 2.5, 'comfort': 2, 'M-12': 5, 'M-14': 2}
    result = compute_safety_score(
        profile, path,
        _inputs(safe_distance_violation_ratio=1.0, route_departure_m=0.0,
                min_ttc_s=None, completion_rate=1.0,
                comfort_segments=(ComfortSegment(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),)))
    assert result.subscores['M-03'] == pytest.approx(0.0)
    assert result.value == pytest.approx(1.0 - 2.5 / 14.0)


# ============================================================== 수치별 근거 [2026-09-26]

def _real_profile():
    import yaml
    path = os.path.join(os.path.dirname(__file__), '..', '..', '..',
                        'policies', 'scoring_profile.yaml')
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_every_number_in_the_real_profile_has_provenance():
    """snapshot 의 모든 수치가 layer·source·validated 를 갖는다."""
    from evaluator.safety_score_engine import provenance_errors
    assert provenance_errors(_real_profile()) == []


def test_provenance_errors_catch_missing_extra_and_bad_fields():
    from evaluator.safety_score_engine import provenance_errors
    profile = _minimal_profile()
    profile['provenance'] = {
        'weights': {'M-03': {'layer': 'A', 'source': 'x', 'validated': False},
                    'M-99': {'layer': 'B', 'source': 'x', 'validated': False}},
        'metrics': {'M-14': {'m_max': {'layer': 'B', 'source': '', 'validated': 'no'}}},
    }
    errors = provenance_errors(profile)
    assert '근거 없음: weights.M-04' in errors
    assert '근거 없음: M-04.threshold_s' in errors
    assert '수치 없음: weights.M-99' in errors
    assert any(e.startswith('layer 가 B·C·D 가 아님: weights.M-03') for e in errors)
    assert 'source 없음: M-14.m_max' in errors
    assert 'validated 가 bool 이 아님: M-14.m_max' in errors


def test_provenance_snapshot_carries_value_and_three_fields():
    from evaluator.safety_score_engine import provenance_snapshot
    snapshot = provenance_snapshot(_real_profile())
    assert snapshot['weights']['M-03'] == {
        'value': 2.5, 'layer': 'D', 'source': snapshot['weights']['M-03']['source'],
        'validated': False}
    # [2026-12-03] M-14 는 lane_relative 라 조정 수치가 no_sample_score 하나다.
    assert 'm_max' not in snapshot['normalization']['M-14']
    no_sample = snapshot['normalization']['M-14']['no_sample_score']
    assert no_sample['value'] == 1.0 and no_sample['layer'] == 'D'
    assert 'rule.static_object_single' in snapshot['normalization']['M-01_M-02']


def test_number_without_provenance_is_kept_with_null_fields():
    """근거가 빠져도 수치는 snapshot 에서 사라지지 않는다 — 재현성."""
    from evaluator.safety_score_engine import provenance_snapshot
    snapshot = provenance_snapshot(_minimal_profile())
    assert snapshot['weights']['M-04'] == {
        'value': 0.2, 'layer': None, 'source': None, 'validated': None}
