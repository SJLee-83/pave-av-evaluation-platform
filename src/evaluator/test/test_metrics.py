#!/usr/bin/env python3
"""
test_metrics.py — TC-U-02 합성 궤적 수계산 대조

[왜 이 테스트가 존재하는가]
  TTC 는 부호나 단위가 틀려도 **예외가 발생하지 않습니다.** 조금 큰 숫자가
  나올 뿐이고, 그 숫자로 심각 상충 판정이 내려집니다. 런타임에 잡을 방법이
  없으므로 여기서 잡습니다.

  누군가 "ego 도 GT 목록에 있는데 왜 굳이 빼지?" 하며 split_ego 를 걷어내면
  test_leaving_ego_in_targets_makes_gap_zero 가 그 결과를 보여 줍니다.

  기대값은 전부 손으로 셀 수 있는 형태로 적었습니다. 소수 대신 닫힌 식을
  남긴 것은 옮겨 적기 오류를 없애기 위해서입니다.

[사거리]
  "합성 궤적 수계산" 으로 검증하는 지표 가운데
  M-03(최소 이격)·M-04(최저 TTC) 를 덮습니다.

[실행]
  # CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/ -v

  # colcon 통합 실행
  colcon test --packages-select evaluator
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.metrics import (
    Box2D,
    ProximityAggregator,
    TrackedObject,
    Vec2,
    corners,
    gap,
    split_ego,
    time_to_collision,
    yaw_from_quaternion,
)

# TC-U-02 가 요구하는 일치 한계입니다. transforms 의 1e-9 보다 느슨한 이유는
# 인수 조건이 1e-6 이기 때문이고, 그보다 조이면 시험이 명세보다 엄격해집니다.
TOL = 1e-6

# fake_platform 이 쓰는 치수와 같게 둡니다 (tools/dev/fake_platform.py).
EGO_LENGTH = 4.7
EGO_WIDTH = 2.0
WALKER_SIDE = 0.6


def ego_at(x, y=0.0, yaw=0.0):
    return Box2D(Vec2(x, y), yaw, EGO_LENGTH, EGO_WIDTH)


def vehicle_at(x, y, yaw=0.0):
    return Box2D(Vec2(x, y), yaw, EGO_LENGTH, EGO_WIDTH)


def walker_at(x, y, yaw=0.0):
    return Box2D(Vec2(x, y), yaw, WALKER_SIDE, WALKER_SIDE)


# ============================================================== 꼭짓점

def test_axis_aligned_corners_span_half_extents():
    points = corners(ego_at(0.0))
    xs = sorted(p.x for p in points)
    ys = sorted(p.y for p in points)
    assert xs[0] == pytest.approx(-EGO_LENGTH / 2, abs=TOL)
    assert xs[-1] == pytest.approx(EGO_LENGTH / 2, abs=TOL)
    assert ys[0] == pytest.approx(-EGO_WIDTH / 2, abs=TOL)
    assert ys[-1] == pytest.approx(EGO_WIDTH / 2, abs=TOL)


def test_square_rotated_45_puts_corners_on_axes():
    """한 변 2 m 정사각형을 45 도 돌리면 꼭짓점이 축 위 sqrt(2) 에 옵니다."""
    box = Box2D(Vec2(0.0, 0.0), math.pi / 4, 2.0, 2.0)
    root2 = math.sqrt(2.0)
    expected = ((root2, 0.0), (0.0, root2), (-root2, 0.0), (0.0, -root2))
    for point in corners(box):
        assert any(
            point.x == pytest.approx(ex, abs=TOL)
            and point.y == pytest.approx(ey, abs=TOL)
            for ex, ey in expected
        ), f'예상 밖 꼭짓점 {point}'


# ============================================================== M-03 최소 이격

def test_gap_head_on_same_lane():
    """중심 20 m 간격, 둘 다 전장 4.7 m. 20 - 2.35 - 2.35 = 15.3"""
    assert gap(ego_at(0.0), vehicle_at(20.0, 0.0)) == pytest.approx(
        20.0 - EGO_LENGTH, abs=TOL)


def test_gap_lateral_pedestrian():
    """세로 3.0 m 떨어진 보행자. 3.0 - 1.0 - 0.3 = 1.7 (가로는 겹침)"""
    expected = 3.0 - EGO_WIDTH / 2 - WALKER_SIDE / 2
    assert expected == pytest.approx(1.7, abs=TOL)
    assert gap(ego_at(0.0), walker_at(0.0, 3.0)) == pytest.approx(
        expected, abs=TOL)


def test_gap_is_zero_when_overlapping():
    assert gap(ego_at(0.0), walker_at(1.0, 0.0)) == pytest.approx(0.0, abs=TOL)


def test_gap_is_zero_when_touching():
    """전장 절반 + 보행자 절반 = 2.65 m 지점이면 정확히 접촉입니다."""
    touching_x = EGO_LENGTH / 2 + WALKER_SIDE / 2
    assert gap(ego_at(0.0), walker_at(touching_x, 0.0)) == pytest.approx(
        0.0, abs=TOL)


def test_gap_diagonal_is_corner_to_corner():
    """가로·세로가 모두 어긋나면 모서리끼리의 거리입니다.

    ego 모서리 (2.35, 1.0), 보행자 모서리 (4.7, 2.7).
    sqrt(2.35^2 + 1.7^2) = sqrt(8.4125) = 2.9004310...
    """
    dx = 4.7 - EGO_LENGTH / 2
    dy = 2.7 - EGO_WIDTH / 2
    expected = math.hypot(dx, dy)
    assert expected == pytest.approx(2.9004310, abs=TOL)
    assert gap(ego_at(0.0), walker_at(5.0, 3.0)) == pytest.approx(
        expected, abs=TOL)


def test_gap_uses_ego_yaw():
    """ego 를 90 도 돌리면 전장이 세로로 눕습니다. 4.7 - 1.0 = 3.7"""
    expected = 4.7 - EGO_WIDTH / 2
    assert expected == pytest.approx(3.7, abs=TOL)
    assert gap(ego_at(0.0, 0.0, yaw=math.pi / 2),
               walker_at(5.0, 0.0)) == pytest.approx(expected, abs=TOL)


def test_gap_with_rotated_square():
    """45 도 돌린 한 변 2 m 정사각형의 꼭짓점은 x = sqrt(2) 에 있습니다.

    상대가 x 9~11 인 축정렬 사각형이므로 이격은 9 - sqrt(2) 입니다.
    """
    rotated = Box2D(Vec2(0.0, 0.0), math.pi / 4, 2.0, 2.0)
    other = Box2D(Vec2(10.0, 0.0), 0.0, 2.0, 2.0)
    assert gap(rotated, other) == pytest.approx(
        9.0 - math.sqrt(2.0), abs=TOL)


def test_gap_is_symmetric():
    a, b = ego_at(0.0), walker_at(5.0, 3.0)
    assert gap(a, b) == pytest.approx(gap(b, a), abs=TOL)


def test_square_gap_is_invariant_under_quarter_turn():
    """한 변이 같은 정사각형은 90 도 돌려도 같은 도형입니다."""
    upright = gap(ego_at(0.0), walker_at(6.0, 0.0))
    turned = gap(ego_at(0.0), walker_at(6.0, 0.0, yaw=math.pi / 2))
    assert upright == pytest.approx(turned, abs=TOL)


# ============================================================== M-04 최저 TTC

# nuPlan 방식: 예측 구간 3 s · 간격 0.1 s 에서 박스가 **처음 겹치는 격자 시각**.
# 겹침이 시작되는 정확한 시각이 격자 사이에 있으면 다음 격자가 답이다.

def test_ttc_head_on_is_first_grid_step_after_contact():
    """중심 거리 20 m, 차체 길이 4.7 m -> 15.3 m 를 좁혀야 닿는다.

    10 m/s 로 1.53 s 에 닿으므로 격자로는 1.6 s.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 0.0), Vec2(0.0, 0.0)) == pytest.approx(1.6, abs=TOL)


def test_ttc_uses_relative_velocity_for_a_moving_lead_vehicle():
    """앞차가 5 m/s 로 가면 상대속도 5 m/s -> 15.3 / 5 = 3.06 s > 3 s 구간 밖."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 0.0), Vec2(5.0, 0.0)) is None
    # 더 가까우면 구간 안: 10.3 m / 5 m/s = 2.06 s -> 2.1 s.
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(15.0, 0.0), Vec2(5.0, 0.0)) == pytest.approx(2.1, abs=TOL)


def test_ttc_crossing_vehicle_is_detected_by_box_overlap():
    """경로가 직각으로 교차하는 차량. 종전의 시선 방향 투영 식과 달리 **박스가
    실제로 겹치는 시각**을 잡는다.

    ego 는 +x 로 10 m/s, 대상은 (20, 10) 에서 -y 로 5 m/s (yaw -90°).
    x 방향 겹침은 t ∈ (1.665, 2.335), y 방향 겹침은 t ∈ (1.33, 2.67) -> 1.665 s
    이후 -> 격자로 1.7 s.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 10.0, yaw=-math.pi / 2),
        Vec2(0.0, -5.0)) == pytest.approx(1.7, abs=TOL)


def test_ttc_crossing_vehicle_that_arrives_late_is_none():
    """같은 교차 지점이라도 대상이 2 m/s 면 3.325 s 뒤에야 도착한다 -> 구간 밖."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 10.0, yaw=-math.pi / 2), Vec2(0.0, -2.0)) is None


def test_ttc_is_none_when_ego_is_stopped():
    """정지한 ego 는 TTC 를 재지 않는다 [nuPlan `stopped_speed_threshold`].

    앞차가 -10 m/s 로 다가와 상대속도는 0 이 아니지만 ego 속력이 0 이다.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(0.0, 0.0),
        vehicle_at(20.0, 0.0), Vec2(-10.0, 0.0)) is None


def test_ttc_ignores_a_vehicle_approaching_from_behind():
    """후방(ego heading 대비 150° 초과) 대상은 뺀다 [nuPlan `is_agent_behind`].

    뒤차가 15 m/s 로 ego(10 m/s)를 따라잡는 상황. 후방 필터가 없으면
    상대속도 5 m/s 로 5.3 m 를 좁혀 1.1 s 에 잡힌다.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(-10.0, 0.0), Vec2(15.0, 0.0)) is None


def test_ttc_keeps_a_lateral_target_that_crosses_the_path():
    """측면(30°~150°) 대상은 `lateral_targets=True`(기본값 — 교차로 안·차로
    걸침·차로 속성 없음)일 때 본다.

    대상은 (5, 4) 에서 -y 로 5 m/s (yaw -90°), ego 는 +x 로 10 m/s.
    ego 중심 x=2(t=0.2) 에서 x 겹침(|2-5|<3.35), y=3(|3-0|<3.35) 겹침이 처음
    함께 생긴다 -> 0.2 s.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(5.0, 4.0, yaw=-math.pi / 2),
        Vec2(0.0, -5.0)) == pytest.approx(0.2, abs=TOL)


def test_ttc_drops_a_lateral_target_when_ego_is_in_one_lane():
    """한 차로 안(교차로 아님)이면 측면 대상은 빼고 전방(30° 미만)만 본다
    [nuPlan `extract_tracks_info_excluding_collided_tracks` · 2026-09-26].
    위 시험과 같은 배치 — 대상 방위각 atan(4/5) = 38.7° 라 측면이다.
    """
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(5.0, 4.0, yaw=-math.pi / 2),
        Vec2(0.0, -5.0), lateral_targets=False) is None


def test_ttc_keeps_a_target_ahead_even_without_lateral_targets():
    """전방(30° 미만) 대상은 `lateral_targets` 와 무관하게 본다."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(10.0, 0.0), Vec2(0.0, 0.0),
        lateral_targets=False) == pytest.approx(
            time_to_collision(ego_at(0.0), Vec2(10.0, 0.0),
                              vehicle_at(10.0, 0.0), Vec2(0.0, 0.0)), abs=TOL)
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(10.0, 0.0), Vec2(0.0, 0.0),
        lateral_targets=False) is not None


def test_ttc_is_none_when_receding():
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 0.0), Vec2(15.0, 0.0)) is None


def test_ttc_is_none_when_relative_velocity_is_zero():
    """상대속도 0 은 무효다. 호출부가 속도 미확정 대상을 ego 와 같은 속도로 넘겨
    이 경로로 걸러 낸다."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(20.0, 0.0), Vec2(10.0, 0.0)) is None


def test_ttc_is_none_beyond_the_horizon():
    """중심 거리 60 m -> 55.3 m 를 10 m/s 로 좁히면 5.53 s. 3 s 구간 밖."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(60.0, 0.0), Vec2(0.0, 0.0)) is None


def test_ttc_is_none_when_already_touching():
    """접촉 tick 은 재지 않는다 — 과실 판정을 거친 충돌 이벤트가 처리한다
    (과실이면 `record_at_fault_collision` 이 0.0 을 확정) [2026-09-25]."""
    assert time_to_collision(
        ego_at(0.0), Vec2(10.0, 0.0),
        vehicle_at(4.0, 0.0), Vec2(0.0, 0.0)) is None


def test_at_fault_collision_fixes_min_ttc_at_zero():
    aggregator = ProximityAggregator()
    aggregator.update(ego_at(0.0), Vec2(10.0, 0.0),
                      [(vehicle_at(20.0, 0.0), Vec2(0.0, 0.0))])
    assert aggregator.min_ttc_s > 0.0
    aggregator.record_at_fault_collision()
    assert aggregator.min_ttc_s == pytest.approx(0.0, abs=TOL)
    assert aggregator.ttc_valid is True


def test_at_fault_collision_makes_ttc_valid_without_valid_ticks():
    aggregator = ProximityAggregator()
    assert aggregator.ttc_valid is False
    aggregator.record_at_fault_collision()
    assert aggregator.ttc_valid is True
    assert aggregator.ticks_with_valid_ttc == 0


# ============================================================== ego 분리

def tracked(object_id, box, velocity):
    return TrackedObject(object_id, box, velocity)


def test_split_ego_removes_ego_from_targets():
    objects = [
        tracked('ego', ego_at(0.0), Vec2(10.0, 0.0)),
        tracked('1000', walker_at(20.0, 0.0), Vec2(0.0, 0.0)),
    ]
    ego, targets = split_ego(objects, 'ego')
    assert ego is not None
    assert ego.object_id == 'ego'
    assert [t.object_id for t in targets] == ['1000']


def test_split_ego_returns_none_when_ego_is_absent():
    """디스커버리 직후 한두 tick 이 비는 것은 정상이라 예외가 아닙니다."""
    objects = [tracked('1000', walker_at(20.0, 0.0), Vec2(0.0, 0.0))]
    ego, targets = split_ego(objects, 'ego')
    assert ego is None
    assert [t.object_id for t in targets] == ['1000']


def test_split_ego_drops_every_duplicate():
    objects = [
        tracked('ego', ego_at(0.0), Vec2(10.0, 0.0)),
        tracked('ego', ego_at(0.0), Vec2(10.0, 0.0)),
        tracked('1000', walker_at(20.0, 0.0), Vec2(0.0, 0.0)),
    ]
    ego, targets = split_ego(objects, 'ego')
    assert ego is not None
    assert [t.object_id for t in targets] == ['1000']


def test_leaving_ego_in_targets_makes_gap_zero():
    """GT 명세가 경고한 함정을 시험으로 못 박습니다.

    ego 를 대상 목록에 남기면 ego-ego 거리 0 이 최소 이격이 되어
    모든 실행이 near-miss 로 채점됩니다.
    """
    ego_box = ego_at(0.0)
    assert gap(ego_box, ego_box) == pytest.approx(0.0, abs=TOL)


# ============================================================== 스트리밍 집계

def test_aggregator_over_approaching_trajectory():
    """ego 가 0 -> 5 -> 10 으로 가고 대상은 20 에 정지해 있습니다.

    이격 15.3 / 10.3 / 5.3, TTC(격자) 1.6 / 1.1 / 0.6.
    """
    aggregator = ProximityAggregator()
    target = (vehicle_at(20.0, 0.0), Vec2(0.0, 0.0))
    for x in (0.0, 5.0, 10.0):
        aggregator.update(ego_at(x), Vec2(10.0, 0.0), [target])

    assert aggregator.min_gap_m == pytest.approx(5.3, abs=TOL)
    assert aggregator.min_ttc_s == pytest.approx(0.6, abs=TOL)
    assert aggregator.ttc_valid is True
    assert aggregator.ticks == 3
    assert aggregator.ticks_with_target == 3
    assert aggregator.ticks_with_valid_ttc == 3


def test_aggregator_skips_ticks_without_targets():
    """M-03 결측 규칙. tick 수는 늘지만 이격은 오염되지 않습니다."""
    aggregator = ProximityAggregator()
    aggregator.update(ego_at(0.0), Vec2(10.0, 0.0),
                      [(vehicle_at(20.0, 0.0), Vec2(0.0, 0.0))])
    aggregator.update(ego_at(5.0), Vec2(10.0, 0.0), [])

    assert aggregator.ticks == 2
    assert aggregator.ticks_with_target == 1
    assert aggregator.min_gap_m == pytest.approx(15.3, abs=TOL)


def test_aggregator_reports_null_ttc_when_every_tick_is_invalid():
    """M-04 결측 규칙: null + ttc_valid false. 이격은 남습니다."""
    aggregator = ProximityAggregator()
    receding = (vehicle_at(20.0, 0.0), Vec2(15.0, 0.0))
    for x in (0.0, 1.0, 2.0):
        aggregator.update(ego_at(x), Vec2(10.0, 0.0), [receding])

    assert aggregator.min_ttc_s is None
    assert aggregator.ttc_valid is False
    assert aggregator.ticks_with_valid_ttc == 0
    assert aggregator.min_gap_m is not None


def test_aggregator_takes_minimum_across_targets_in_one_tick():
    """가까운 차량과 먼 차량이 같은 tick 에 있으면 가까운 쪽이 잡힙니다."""
    aggregator = ProximityAggregator()
    aggregator.update(
        ego_at(0.0), Vec2(10.0, 0.0),
        [
            (vehicle_at(20.0, 0.0), Vec2(0.0, 0.0)),
            (vehicle_at(10.0, 0.0), Vec2(0.0, 0.0)),
        ],
    )
    assert aggregator.min_gap_m == pytest.approx(5.3, abs=TOL)
    assert aggregator.min_ttc_s == pytest.approx(0.6, abs=TOL)


def test_aggregator_starts_empty():
    aggregator = ProximityAggregator()
    assert aggregator.min_gap_m is None
    assert aggregator.min_ttc_s is None
    assert aggregator.ttc_valid is False
    assert aggregator.ticks == 0


# ============================================================== 쿼터니언

@pytest.mark.parametrize('yaw', [0.0, math.pi / 6, math.pi / 2,
                                -math.pi / 3, 2.0])
def test_yaw_round_trips_through_quaternion(yaw):
    half = yaw / 2.0
    recovered = yaw_from_quaternion(0.0, 0.0, math.sin(half), math.cos(half))
    assert recovered == pytest.approx(yaw, abs=TOL)


def test_identity_quaternion_is_zero_yaw():
    assert yaw_from_quaternion(0.0, 0.0, 0.0, 1.0) == pytest.approx(
        0.0, abs=TOL)


def test_half_turn_quaternion_is_pi():
    assert abs(yaw_from_quaternion(0.0, 0.0, 1.0, 0.0)) == pytest.approx(
        math.pi, abs=TOL)
