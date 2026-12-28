#!/usr/bin/env python3
"""
test_collision_fault.py — 충돌 유형 분류·과실 판정 단위 시험 [nuPlan 규칙]

CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/test_collision_fault.py -v
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.collision_fault import (
    STOPPED_SPEED_MPS,
    CollisionType,
    classify_collision,
    ego_spans_lanes,
    is_at_fault,
    is_static_opponent,
)
from evaluator.metrics import Box2D, TrackedObject, Vec2
from evaluator.route import RouteProgress
from evaluator.safe_distance import LaneAttributes

LENGTH = 4.7
WIDTH = 2.0


def obj(object_id, x, y=0.0, yaw=0.0, vx=0.0, vy=0.0):
    return TrackedObject(object_id, Box2D(Vec2(x, y), yaw, LENGTH, WIDTH),
                         Vec2(vx, vy), class_id='vehicle')


def moving_ego():
    """원점, +x 방향, 10 m/s."""
    return obj('ego', 0.0, vx=10.0)


# ============================================================== 유형 분류

def test_stopped_ego_is_not_at_fault():
    ego = obj('ego', 0.0, vx=STOPPED_SPEED_MPS)   # 경계값 포함 (≤)
    other = obj('car', 4.5, vx=5.0)
    kind = classify_collision(ego, True, other, True)
    assert kind is CollisionType.STOPPED_EGO
    assert not is_at_fault(kind)


def test_stopped_ego_wins_over_stopped_track():
    """분류 순서 — ego 정지가 먼저다 (nuPlan 과 같은 순서)."""
    ego = obj('ego', 0.0)
    other = obj('car', 4.5)
    assert classify_collision(ego, True, other, True) is CollisionType.STOPPED_EGO


def test_hitting_a_stopped_vehicle_is_at_fault():
    kind = classify_collision(moving_ego(), True, obj('car', 4.5), True)
    assert kind is CollisionType.STOPPED_TRACK
    assert is_at_fault(kind)


def test_object_missing_from_gt_is_a_stopped_track():
    """콘·박스·지형은 GT objects 에 없다 — target=None 은 정지 상대다."""
    kind = classify_collision(moving_ego(), True, None, False)
    assert kind is CollisionType.STOPPED_TRACK
    assert is_at_fault(kind)


def test_rear_end_by_another_vehicle_is_not_at_fault():
    behind = obj('car', -4.5, vx=15.0)
    kind = classify_collision(moving_ego(), True, behind, True)
    assert kind is CollisionType.ACTIVE_REAR
    assert not is_at_fault(kind)


def test_front_bumper_hit_is_at_fault():
    ahead = obj('car', 4.6, vx=5.0)   # 앞 범퍼(x=2.35)가 상대 뒤끝(x=2.25)을 넘음
    kind = classify_collision(moving_ego(), True, ahead, True)
    assert kind is CollisionType.ACTIVE_FRONT
    assert is_at_fault(kind)


def test_side_contact_is_lateral_and_at_fault_for_now():
    """옆에서 나란히 붙은 차 — 앞 범퍼 선분에 닿지 않는다. 측면 충돌은
    차로 정보가 없어 임시로 과실이다."""
    # x 를 1 m 뒤로 — 같은 x 면 앞 범퍼 끝(2.35, ±1)이 옆 차 앞 모서리에 닿아
    # 정면으로 분류된다. 중심 방향 약 118° 라 후방(150° 초과)도 아니다.
    beside = obj('car', -1.0, y=1.9, vx=10.0, vy=-0.5)
    kind = classify_collision(moving_ego(), True, beside, True)
    assert kind is CollisionType.ACTIVE_LATERAL
    assert is_at_fault(kind)


def test_rear_check_uses_heading_not_world_axis():
    """ego 가 +y 를 향하면 -y 쪽 차가 후방이다."""
    ego = obj('ego', 0.0, yaw=math.pi / 2, vy=10.0)
    behind = obj('car', 0.0, y=-4.5, yaw=math.pi / 2, vy=15.0)
    assert classify_collision(ego, True, behind, True) is CollisionType.ACTIVE_REAR


# ============================================================== 속도 미확정 · ego 부재

def test_unknown_ego_velocity_is_not_read_as_stopped():
    """미확정 속도는 자리 채움 0 이다 — 정지로 읽으면 과실이 빠진다."""
    ego = obj('ego', 0.0)            # 자리 채움 0
    kind = classify_collision(ego, False, obj('car', 4.5), True)
    assert kind is CollisionType.STOPPED_TRACK


def test_unknown_target_velocity_is_not_read_as_stopped():
    behind = obj('car', -4.5)        # 자리 채움 0, 실제로는 달려와 추돌
    kind = classify_collision(moving_ego(), True, behind, False)
    assert kind is CollisionType.ACTIVE_REAR


def test_missing_ego_is_unknown_and_at_fault():
    """ego 가 GT 에 없어 분류할 수 없으면 과실 판정 도입 전과 같은 결과."""
    kind = classify_collision(None, False, obj('car', 4.5), True)
    assert kind is CollisionType.UNKNOWN
    assert is_at_fault(kind)


@pytest.mark.parametrize('kind, expected', [
    (CollisionType.STOPPED_EGO, False),
    (CollisionType.STOPPED_TRACK, True),
    (CollisionType.ACTIVE_REAR, False),
    (CollisionType.ACTIVE_FRONT, True),
    (CollisionType.ACTIVE_LATERAL, True),   # 차로 판단 불가(None) — 종전대로
    (CollisionType.UNKNOWN, True),
])
def test_fault_table(kind, expected):
    assert is_at_fault(kind) is expected


# ============================================================== 정적 상대 판정 [2026-09-26]

def test_terrain_is_static():
    """지형(건물·벽)은 other_actor 가 None 이라 브릿지가 id 0 으로 채운다."""
    assert is_static_opponent(0, in_gt=False, class_id=None)


def test_opponent_missing_from_gt_is_static():
    """GT 에 싣지 않는 물체는 정적으로 본다(종전 규칙 유지)."""
    assert is_static_opponent(42, in_gt=False, class_id=None)


def test_cone_in_gt_with_static_class_is_static():
    """★ 회귀. 콘·박스는 9/22 부터 GT 에 있고 9/26 부터 class_id 가 static 이다.
    종전 규칙(「GT 에 있으면 비정적」)은 이것을 차량·보행자 충돌로 세어
    M-01·M-02 게이트를 0.5 가 아니라 0.0 으로 만들었다."""
    assert is_static_opponent(42, in_gt=True, class_id='static')


@pytest.mark.parametrize('class_id', ['vehicle', 'pedestrian', ''])
def test_agents_in_gt_are_not_static(class_id):
    """GT 의 차량·보행자(그리고 class_id 가 비어 있는 옛 메시지)는 비정적."""
    assert not is_static_opponent(42, in_gt=True, class_id=class_id)


# ============================================================== 측면 충돌 · 차로 걸침 [2026-09-26]

LANE = 3.5


def straight_road(junction=False):
    """+x 방향 직선 경로 200 m, 차로 폭 3.5 m."""
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(100.0, 0.0), Vec2(200.0, 0.0)])
    lanes = LaneAttributes((False, junction, False), (LANE, LANE, LANE))
    return route, lanes


def ego_box(y):
    return Box2D(Vec2(50.0, y), 0.0, LENGTH, WIDTH)


def test_signed_offset_left_is_positive():
    route, _ = straight_road()
    assert route.signed_offset(Vec2(50.0, 1.2)) == (pytest.approx(1.2), 0)
    assert route.signed_offset(Vec2(150.0, -0.7)) == (pytest.approx(-0.7), 1)


def test_inside_route_lane_does_not_span():
    route, lanes = straight_road()
    assert ego_spans_lanes(ego_box(0.0), route, lanes) is False


def test_on_the_center_line_spans_two_lanes():
    """차로 경계(y = 1.75)에 걸친 ego — 차로 변경 중."""
    route, lanes = straight_road()
    assert ego_spans_lanes(ego_box(1.75), route, lanes) is True


def test_fully_in_the_adjacent_lane_does_not_span():
    """옆 차로 안에 완전히 들어가 있으면 한 차로다 (nuPlan 도 같은 차로로 본다)."""
    route, lanes = straight_road()
    assert ego_spans_lanes(ego_box(LANE), route, lanes) is False


def test_junction_segment_is_undecidable():
    route, lanes = straight_road(junction=True)
    assert ego_spans_lanes(ego_box(0.0), route, lanes) is None


@pytest.mark.parametrize('spans, expected', [
    (False, False),   # 한 차로 안 → 무과실 (nuPlan)
    (True, True),     # 걸침 → 과실
    (None, True),     # 판단 불가 → 종전대로 과실
])
def test_lateral_fault_follows_lane_span(spans, expected):
    assert is_at_fault(CollisionType.ACTIVE_LATERAL, spans) is expected


def test_lane_span_does_not_change_other_types():
    assert is_at_fault(CollisionType.ACTIVE_FRONT, False) is True
    assert is_at_fault(CollisionType.ACTIVE_REAR, True) is False


# ============================================================== 보행자 충돌 [2026-09-27]

def pedestrian(x, y=0.0, vx=0.0, vy=0.0):
    return TrackedObject('walker', Box2D(Vec2(x, y), 0.0, 0.6, 0.6),
                         Vec2(vx, vy), class_id='pedestrian')


def test_pedestrian_side_contact_is_at_fault_even_inside_one_lane():
    """★ 한 차로 안(걸침 아님)에서 옆면에 닿은 보행자 — 차량이면 무과실이지만
    보행자는 과실이다. 실측: 30 km/h 무제동, 앞 범퍼 0.5 m 뒤 옆면 접촉."""
    ego = moving_ego()
    walker = pedestrian(1.9, -0.9 - 0.3, vy=1.4)   # 앞 범퍼(2.35 m)보다 뒤, 오른쪽 옆면
    kind = classify_collision(ego, True, walker, True)
    assert kind is CollisionType.ACTIVE_LATERAL
    assert not is_at_fault(kind, False)                  # 차량 규칙이라면 무과실
    assert is_at_fault(kind, False, pedestrian=True)     # 보행자는 과실


@pytest.mark.parametrize('kind', [
    CollisionType.ACTIVE_REAR, CollisionType.ACTIVE_LATERAL,
    CollisionType.ACTIVE_FRONT, CollisionType.STOPPED_TRACK,
    CollisionType.UNKNOWN,
])
def test_pedestrian_is_at_fault_regardless_of_direction(kind):
    assert is_at_fault(kind, False, pedestrian=True)


def test_pedestrian_hitting_a_stopped_ego_is_not_at_fault():
    """자차가 멈춰 있을 때 받힌 것은 보행자여도 무과실이다."""
    ego = obj('ego', 0.0)
    walker = pedestrian(1.9, -1.2, vy=1.4)
    kind = classify_collision(ego, True, walker, True)
    assert kind is CollisionType.STOPPED_EGO
    assert not is_at_fault(kind, pedestrian=True)


def test_vehicle_side_contact_inside_one_lane_stays_not_at_fault():
    """차량 사이 측면 충돌 규칙은 그대로다 (nuPlan)."""
    assert not is_at_fault(CollisionType.ACTIVE_LATERAL, False, pedestrian=False)
