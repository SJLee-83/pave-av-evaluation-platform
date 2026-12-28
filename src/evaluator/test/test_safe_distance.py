#!/usr/bin/env python3
"""
test_safe_distance.py — M-03 차량 종렬 거리(SSD 기준 이진 판정) 단위 시험

CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/test_safe_distance.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.metrics import Box2D, TrackedObject, Vec2
from evaluator.route import RouteProgress
from evaluator.safe_distance import (
    FALLBACK_LANE_HALF_WIDTH_M,
    LaneAttributes,
    SafeDistanceAggregator,
    find_lead_vehicle,
    lane_attributes_from,
    stopping_sight_distance_m,
)

TOL = 1e-6

EGO_LENGTH = 4.7
EGO_WIDTH = 2.0


def box_at(x, y=0.0, yaw=0.0):
    return Box2D(Vec2(x, y), yaw, EGO_LENGTH, EGO_WIDTH)


def vehicle(object_id, x, y=0.0):
    return TrackedObject(object_id, box_at(x, y), Vec2(0.0, 0.0), class_id='vehicle')


def straight_route(length=100.0):
    """(0,0) -> (length,0) 직선 경로."""
    return RouteProgress([Vec2(0.0, 0.0), Vec2(length, 0.0)])


def five_point_route():
    """x = 0, 10, 20, 30, 40 의 점 5개 직선 경로. 구간 i 는 x ∈ [10i, 10i+10]."""
    return RouteProgress([Vec2(float(x), 0.0) for x in range(0, 41, 10)])


def attributes(junction=(False,) * 5, width=(3.5,) * 5):
    return LaneAttributes(tuple(junction), tuple(width))


# ============================================================== SSD 공식

def test_ssd_is_zero_at_zero_speed():
    assert stopping_sight_distance_m(0.0) == pytest.approx(0.0, abs=TOL)


def test_ssd_matches_hand_calc_at_36kmh():
    """10 m/s == 36 km/h. SSD = 0.278*36*2.5 + 36^2/(254*0.35).

    속도를 m/s 로 바로 주고 기대값은 km/h 로 손계산한다 — 시험 안에서 단위를
    변환하지 않는다(단위 변환 금지 규칙).
    """
    speed_ms = 10.0
    expected = 0.278 * 36.0 * 2.5 + 36.0 ** 2 / (254 * 0.35)
    assert stopping_sight_distance_m(speed_ms) == pytest.approx(expected, rel=1e-6)


def test_ssd_increases_with_speed():
    assert stopping_sight_distance_m(20.0) > stopping_sight_distance_m(10.0)


# ============================================================== 앞차 선별

def test_find_lead_vehicle_picks_nearest_ahead_in_lane():
    route = straight_route()
    ego = box_at(10.0)
    near = vehicle('near', 20.0)
    far = vehicle('far', 30.0)
    lead = find_lead_vehicle(route, ego, [far, near])
    assert lead.object_id == 'near'


def test_find_lead_vehicle_ignores_vehicle_behind():
    route = straight_route()
    ego = box_at(10.0)
    behind = vehicle('behind', 5.0)
    lead = find_lead_vehicle(route, ego, [behind])
    assert lead is None


def test_find_lead_vehicle_ignores_different_lane():
    """속성이 없으면 대체값(FALLBACK_LANE_HALF_WIDTH_M) 밖의 차량은 앞차가 아니다."""
    route = straight_route()
    ego = box_at(10.0)
    other_lane = vehicle('other_lane', 20.0, y=FALLBACK_LANE_HALF_WIDTH_M + 1.0)
    lead = find_lead_vehicle(route, ego, [other_lane])
    assert lead is None


def test_find_lead_vehicle_accepts_within_lane_offset():
    route = straight_route()
    ego = box_at(10.0)
    same_lane = vehicle('same_lane', 20.0, y=FALLBACK_LANE_HALF_WIDTH_M - 0.1)
    lead = find_lead_vehicle(route, ego, [same_lane])
    assert lead.object_id == 'same_lane'


# ============================================================== 점별 차로 폭

def test_narrow_lane_width_excludes_vehicle_the_fallback_would_accept():
    """차로 폭 3.0m(절반 1.5m)면 1.6m 떨어진 차는 옆 차로다 — 대체값 1.75m 로는
    같은 차로로 잡히던 차다."""
    route = five_point_route()
    ego = box_at(5.0)
    beside = vehicle('beside', 25.0, y=1.6)
    narrow = attributes(width=(3.0,) * 5)
    assert find_lead_vehicle(route, ego, [beside]) is not None
    assert find_lead_vehicle(route, ego, [beside], narrow) is None


def test_wide_lane_width_accepts_vehicle_the_fallback_would_reject():
    route = five_point_route()
    ego = box_at(5.0)
    offset_lead = vehicle('offset', 25.0, y=1.9)
    wide = attributes(width=(4.0,) * 5)
    assert find_lead_vehicle(route, ego, [offset_lead]) is None
    assert find_lead_vehicle(route, ego, [offset_lead], wide).object_id == 'offset'


def test_lane_width_is_taken_from_the_segment_start_point():
    """x=25 는 구간 2(점 2 ~ 점 3)에 투영된다 — 폭은 점 2 의 값(4.0m)이지
    점 3 의 값(3.0m)이 아니다."""
    route = five_point_route()
    ego = box_at(5.0)
    offset_lead = vehicle('offset', 25.0, y=1.9)
    widths = attributes(width=(3.0, 3.0, 4.0, 3.0, 3.0))
    assert find_lead_vehicle(route, ego, [offset_lead], widths).object_id == 'offset'


def test_attributes_not_matching_route_fall_back_to_constant():
    """점 개수가 경로와 다르면 속성을 쓰지 않고 대체값으로 계산한다."""
    route = five_point_route()
    ego = box_at(5.0)
    beside = vehicle('beside', 25.0, y=1.6)
    wrong_count = LaneAttributes((False,) * 4, (3.0,) * 4)
    assert not wrong_count.matches(route)
    assert find_lead_vehicle(route, ego, [beside], wrong_count) is not None


@pytest.mark.parametrize('junction, width', [
    ((False, False), (3.5,)),          # 개수 불일치
    ((), ()),                          # 비어 있음
    ((False, False), (3.5, 0.0)),      # 폭 0
    ((False, False), (3.5, float('nan'))),
])
def test_lane_attributes_rejects_malformed_arrays(junction, width):
    with pytest.raises(ValueError):
        LaneAttributes(junction, width)


# ============================================================== 교차로 방향 조건 [2026-12-03]
# 종전에는 자차나 앞차가 교차로 구간이면 tick 을 판정하지 않았다. 녹화
# 22회를 지도 정답과 대조해 「교차로에서는 경로와 같은 방향인 차만 앞차 후보」로
# 바꿨다(safe_distance.py 머리말).

import math  # noqa: E402

from evaluator.safe_distance import (  # noqa: E402
    JUNCTION_HEADING_TOLERANCE_DEG,
    judged_lead_vehicle,
)


def heading_vehicle(object_id, x, yaw_deg, y=0.0):
    return TrackedObject(object_id, box_at(x, y, math.radians(yaw_deg)),
                         Vec2(0.0, 0.0), class_id='vehicle')


def lead_tick(aggregator, route, attrs, ego_x=5.0, lead_x=25.0, lead_yaw_deg=0.0):
    """정지한 자차(SSD 0) 앞에 같은 차로 앞차 하나. 판정되면 안전 tick 이다."""
    ego = TrackedObject('ego', box_at(ego_x), Vec2(0.0, 0.0), class_id='vehicle')
    aggregator.update(route, ego, [heading_vehicle('lead', lead_x, lead_yaw_deg)], attrs)


def test_tick_is_judged_when_neither_is_in_a_junction():
    aggregator = SafeDistanceAggregator()
    lead_tick(aggregator, five_point_route(), attributes())
    assert aggregator.ticks_with_lead == 1


def test_same_direction_lead_in_junction_is_judged():
    """교차로 구간이어도 경로와 같은 방향으로 가는 앞차는 판정한다 — 종전에는
    버렸다(Town04 합류부 3,967 tick 이 모두 정답이었다)."""
    junction_at_ego = attributes(junction=(True, False, False, False, False))
    junction_at_lead = attributes(junction=(False, False, False, True, False))
    for attrs in (junction_at_ego, junction_at_lead):
        aggregator = SafeDistanceAggregator()
        lead_tick(aggregator, five_point_route(), attrs)
        assert aggregator.ticks_with_lead == 1


@pytest.mark.parametrize('yaw_deg', [90.0, -90.0, 180.0, 45.0])
def test_crossing_or_oncoming_vehicle_in_junction_is_not_a_lead(yaw_deg):
    """교차로 구간에서 방향이 다른 차(가로지르는 차·마주 오는 차)는 앞차가
    아니다 — Town02 교차로에서 수직 거리만으로 고른 107 tick 이 전부 이런 오답."""
    aggregator = SafeDistanceAggregator()
    lead_tick(aggregator, five_point_route(),
              attributes(junction=(False, False, True, False, False)), lead_yaw_deg=yaw_deg)
    assert aggregator.ticks_with_lead == 0
    assert aggregator.violation_ratio is None


def test_heading_tolerance_boundary():
    route = five_point_route()
    ego = box_at(5.0)
    attrs = attributes(junction=(False, False, True, False, False))
    inside = heading_vehicle('in', 25.0, JUNCTION_HEADING_TOLERANCE_DEG - 1.0)
    outside = heading_vehicle('out', 25.0, JUNCTION_HEADING_TOLERANCE_DEG + 1.0)
    assert find_lead_vehicle(route, ego, [inside], attrs) is not None
    assert find_lead_vehicle(route, ego, [outside], attrs) is None


def test_heading_is_not_checked_outside_junctions():
    """교차로가 아닌 구간은 종전 규칙 그대로다 — 방향을 보지 않는다."""
    aggregator = SafeDistanceAggregator()
    lead_tick(aggregator, five_point_route(), attributes(), lead_yaw_deg=90.0)
    assert aggregator.ticks_with_lead == 1


def test_crossing_vehicle_is_skipped_for_the_same_direction_one_behind_it():
    """교차로에서 가로지르는 차가 더 가까워도, 그 뒤의 같은 방향 차가 앞차다."""
    route = five_point_route()
    ego = TrackedObject('ego', box_at(5.0), Vec2(0.0, 0.0), class_id='vehicle')
    crossing = heading_vehicle('crossing', 22.0, 90.0)   # 구간 2 — 교차로
    follower = heading_vehicle('follower', 35.0, 0.0)    # 구간 3
    attrs = attributes(junction=(False, False, True, False, False))
    lead = judged_lead_vehicle(route, ego, [crossing, follower], attrs)
    assert lead.object_id == 'follower'


def test_heading_is_ignored_without_usable_attributes():
    """속성이 없으면 교차로를 알 수 없어 방향 조건도 없다(대체 동작)."""
    aggregator = SafeDistanceAggregator()
    lead_tick(aggregator, five_point_route(), None, lead_yaw_deg=90.0)
    assert aggregator.ticks_with_lead == 1


def test_heading_wraps_around_pi():
    """경로 방향 179°, 차 -179° 는 2° 차이다 — 각도 감싸기."""
    route = RouteProgress([Vec2(40.0 - 10.0 * i, 0.0) for i in range(5)])   # -x 방향
    ego = box_at(35.0, 0.0, math.pi)
    attrs = attributes(junction=(True,) * 5)
    lead = heading_vehicle('lead', 15.0, -179.0)
    assert find_lead_vehicle(route, ego, [lead], attrs) is not None


def test_find_lead_vehicle_returns_none_when_no_vehicles():
    route = straight_route()
    ego = box_at(10.0)
    assert find_lead_vehicle(route, ego, []) is None


# ============================================================== 집계기

def test_aggregator_ratio_is_none_without_any_lead_tick():
    aggregator = SafeDistanceAggregator()
    route = straight_route()
    ego = TrackedObject('ego', box_at(10.0), Vec2(10.0, 0.0), class_id='vehicle')
    aggregator.update(route, ego, [])  # 앞차 없음
    assert aggregator.ticks_with_lead == 0
    assert aggregator.violation_ratio is None


def test_aggregator_counts_safe_tick_when_gap_meets_ssd():
    aggregator = SafeDistanceAggregator()
    route = straight_route()
    # 정지 상태(0 m/s)라 SSD = 0. 어떤 양수 간격도 안전 판정이다.
    ego = TrackedObject('ego', box_at(0.0), Vec2(0.0, 0.0), class_id='vehicle')
    lead = vehicle('lead', 10.0)
    aggregator.update(route, ego, [lead])
    assert aggregator.ticks_with_lead == 1
    assert aggregator.violation_ratio == pytest.approx(0.0, abs=TOL)


def test_aggregator_counts_violation_tick_when_gap_below_ssd():
    aggregator = SafeDistanceAggregator()
    route = straight_route()
    # 30 m/s(약 108 km/h)로 달리면 SSD 가 수십 m 인데 앞차와는 3m 만 떨어져 있다.
    fast = Vec2(30.0, 0.0)
    ego = TrackedObject('ego', box_at(0.0), fast, class_id='vehicle')
    lead = vehicle('lead', 3.0)
    aggregator.update(route, ego, [lead])
    assert aggregator.ticks_with_lead == 1
    assert aggregator.violation_ratio == pytest.approx(1.0, abs=TOL)


def test_aggregator_ratio_across_multiple_ticks():
    aggregator = SafeDistanceAggregator()
    route = straight_route()
    slow_safe = TrackedObject('ego', box_at(0.0), Vec2(0.0, 0.0), class_id='vehicle')
    fast_unsafe = TrackedObject(
        'ego', box_at(0.0), Vec2(30.0, 0.0), class_id='vehicle')
    lead = vehicle('lead', 3.0)

    aggregator.update(route, slow_safe, [lead])   # 안전
    aggregator.update(route, fast_unsafe, [lead])  # 위반
    aggregator.update(route, slow_safe, [lead])   # 안전

    assert aggregator.ticks_with_lead == 3
    assert aggregator.violation_ratio == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_aggregator_skips_ticks_without_lead_vehicle():
    aggregator = SafeDistanceAggregator()
    route = straight_route()
    ego = TrackedObject('ego', box_at(0.0), Vec2(0.0, 0.0), class_id='vehicle')
    lead = vehicle('lead', 10.0)

    aggregator.update(route, ego, [])      # 앞차 없음 — 집계 안 함
    aggregator.update(route, ego, [lead])  # 안전

    assert aggregator.ticks_with_lead == 1
    assert aggregator.violation_ratio == pytest.approx(0.0, abs=TOL)


# ============================================================== 브릿지 메시지 → 속성

def test_lane_attributes_from_message_arrays():
    """`GlobalPathAttributes` 의 두 배열(bool[] · float32[])을 그대로 옮긴다."""
    attributes = lane_attributes_from([False, True, False], [3.5, 3.2, 3.0])
    assert attributes == LaneAttributes((False, True, False), (3.5, 3.2, 3.0))


@pytest.mark.parametrize('is_junction, widths', [
    ([False, True], [3.5]),          # 길이 불일치
    ([], []),                        # 빈 배열
    ([False, False], [3.5, 0.0]),    # 폭 0
])
def test_lane_attributes_from_rejects_contract_violations(is_junction, widths):
    """규약을 어긴 값은 None — 호출부가 속성 부재(대체값 + flags)로 다룬다."""
    assert lane_attributes_from(is_junction, widths) is None
