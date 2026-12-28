#!/usr/bin/env python3
"""
test_route_departure.py — M-14 노선이탈 단위 시험

CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/test_route_departure.py -v
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.metrics import Vec2
from evaluator.route import RouteProgress
from evaluator.route_departure import AVOIDANCE_WINDOW_M, RouteDepartureAggregator

TOL = 1e-6


def straight_route(length=100.0):
    return RouteProgress([Vec2(0.0, 0.0), Vec2(length, 0.0)])


def test_max_offset_is_none_without_any_sample():
    aggregator = RouteDepartureAggregator()
    assert aggregator.max_offset_m is None


def test_on_path_gives_zero_not_none():
    aggregator = RouteDepartureAggregator()
    route = straight_route()
    aggregator.update(route, Vec2(10.0, 0.0))
    assert aggregator.max_offset_m == pytest.approx(0.0, abs=TOL)


def test_tracks_running_maximum():
    aggregator = RouteDepartureAggregator()
    route = straight_route()
    aggregator.update(route, Vec2(10.0, 1.0))   # 1m 이탈
    aggregator.update(route, Vec2(20.0, 3.0))   # 3m 이탈 — 새 최댓값
    aggregator.update(route, Vec2(30.0, 2.0))   # 2m 이탈 — 최댓값 유지
    assert aggregator.max_offset_m == pytest.approx(3.0, abs=TOL)


def test_offset_is_unsigned_distance():
    """경로 왼쪽·오른쪽 모두 같은 크기면 같은 이탈량이다 — 부호는 없다."""
    aggregator = RouteDepartureAggregator()
    route = straight_route()
    aggregator.update(route, Vec2(10.0, -4.0))
    assert aggregator.max_offset_m == pytest.approx(4.0, abs=TOL)


# ------------------------------------------------ 회피 구간 제외 [2026-09-26]

def test_window_is_carla_leaderboard_50m():
    """CARLA Leaderboard 2.1 `route_obstacles.py` 의 `_trigger_distance`·
    `_end_distance` 와 같은 값이다."""
    assert AVOIDANCE_WINDOW_M == 50.0


def test_departure_near_static_obstacle_is_excluded():
    """콘 앞뒤 50 m 안의 이탈(중앙선 넘는 회피)은 최댓값에 들지 않는다."""
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    aggregator.update(route, Vec2(120.0, 3.4))   # 콘 30 m 앞 — 회피 중
    aggregator.update(route, Vec2(190.0, 2.0))   # 콘 40 m 뒤 — 복귀 중
    aggregator.update(route, Vec2(250.0, 0.5))   # 콘 100 m 뒤 — 구간 밖
    assert aggregator.max_offset_m == pytest.approx(0.5, abs=TOL)
    assert aggregator.excluded_samples == 2


def test_window_edges_are_inclusive():
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    aggregator.update(route, Vec2(100.0, 3.0))   # 정확히 50 m 앞 — 뺀다
    aggregator.update(route, Vec2(99.0, 1.0))    # 51 m 앞 — 센다
    assert aggregator.max_offset_m == pytest.approx(1.0, abs=TOL)


def test_departure_outside_window_still_counts():
    """회피 구간 밖에서 벗어난 것은 그대로 감점 대상이다."""
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    aggregator.update(route, Vec2(20.0, 4.0))
    aggregator.update(route, Vec2(150.0, 3.4))
    assert aggregator.max_offset_m == pytest.approx(4.0, abs=TOL)


def test_several_obstacles_union_of_windows():
    aggregator = RouteDepartureAggregator()
    route = straight_route(400.0)
    aggregator.note_obstacle('170', route, Vec2(100.0, 0.0))
    aggregator.note_obstacle('171', route, Vec2(300.0, 0.0))
    aggregator.update(route, Vec2(120.0, 3.0))   # 첫 콘 구간
    aggregator.update(route, Vec2(200.0, 1.5))   # 두 구간 사이
    aggregator.update(route, Vec2(280.0, 3.0))   # 둘째 콘 구간
    assert aggregator.max_offset_m == pytest.approx(1.5, abs=TOL)


def test_obstacle_seen_after_samples_still_excludes():
    """GT 에 콘이 늦게 보여도 그 앞의 표본까지 소급해 뺀다."""
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.update(route, Vec2(130.0, 3.0))
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    assert aggregator.max_offset_m is None


def test_all_samples_excluded_is_none_not_zero():
    """구간 밖 표본이 없으면 결측이다 — 0.0 은 「경로 위」라는 측정값이다."""
    aggregator = RouteDepartureAggregator()
    route = straight_route(100.0)
    aggregator.note_obstacle('170', route, Vec2(40.0, 0.0))
    aggregator.update(route, Vec2(10.0, 0.0))
    aggregator.update(route, Vec2(60.0, 3.0))
    assert aggregator.max_offset_m is None


def test_obstacle_registered_once_per_id():
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    aggregator.note_obstacle('170', route, Vec2(10.0, 0.0))   # 같은 id 재수신
    aggregator.update(route, Vec2(20.0, 2.0))
    assert aggregator.max_offset_m == pytest.approx(2.0, abs=TOL)


# ------------------------------------------------ 경로 밖 표본 제외 [2026-12-03]

def test_sample_behind_route_start_is_not_a_departure():
    """출발 위치가 경로 첫 점보다 뒤면 그 앞뒤 거리는 이탈이 아니다 — 녹화
    18회 모두 0.34 m 가 M-14 최댓값으로 잡히던 결함."""
    aggregator = RouteDepartureAggregator()
    route = straight_route()
    aggregator.update(route, Vec2(-0.34, 0.003))   # 시작점 0.34 m 뒤
    aggregator.update(route, Vec2(10.0, 0.009))
    assert aggregator.max_offset_m == pytest.approx(0.009, abs=TOL)
    assert aggregator.beyond_ends_samples == 1


def test_sample_past_route_end_is_not_a_departure():
    aggregator = RouteDepartureAggregator()
    route = straight_route(100.0)
    aggregator.update(route, Vec2(103.0, 0.0))
    aggregator.update(route, Vec2(90.0, 0.2))
    assert aggregator.max_offset_m == pytest.approx(0.2, abs=TOL)


def test_only_beyond_end_samples_is_none():
    aggregator = RouteDepartureAggregator()
    aggregator.update(straight_route(), Vec2(-1.0, 0.0))
    assert aggregator.max_offset_m is None
    assert aggregator.departure_ratio(None) is None


# ------------------------------------------------ 차로 기준 정규화 [2026-12-03]

from evaluator.safe_distance import FALLBACK_LANE_HALF_WIDTH_M, LaneAttributes  # noqa: E402


def test_ratio_is_one_when_whole_body_leaves_the_lane():
    """3.5 m 차로 · 차 폭 2.163 m: 중심이 2.8315 m 벗어나면 차체 전체가 차로 밖."""
    aggregator = RouteDepartureAggregator()
    route = straight_route()
    aggregator.note_ego_width(2.163)
    aggregator.update(route, Vec2(50.0, 1.75 + 2.163 / 2))
    lanes = LaneAttributes((False, False), (3.5, 3.5))
    assert aggregator.departure_ratio(lanes) == pytest.approx(1.0, abs=TOL)


def test_ratio_uses_the_lane_width_of_each_sample():
    """구간마다 차로 폭이 다르면 그 지점의 폭으로 나눈다 (Town02 4.0 m)."""
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(50.0, 0.0), Vec2(100.0, 0.0)])
    lanes = LaneAttributes((False, False, False), (3.5, 4.0, 4.0))
    aggregator = RouteDepartureAggregator()
    aggregator.note_ego_width(2.0)
    aggregator.update(route, Vec2(20.0, 1.0))   # 3.5 m 구간: 1.0 / 2.75
    aggregator.update(route, Vec2(70.0, 1.2))   # 4.0 m 구간: 1.2 / 3.0
    assert aggregator.departure_ratio(lanes) == pytest.approx(1.2 / 3.0, abs=TOL)


def test_ratio_falls_back_without_lane_attributes():
    aggregator = RouteDepartureAggregator()
    aggregator.note_ego_width(2.0)
    aggregator.update(straight_route(), Vec2(10.0, 1.0))
    assert aggregator.departure_ratio(None) == pytest.approx(
        1.0 / (FALLBACK_LANE_HALF_WIDTH_M + 1.0), abs=TOL)


def test_ratio_respects_avoidance_window():
    aggregator = RouteDepartureAggregator()
    route = straight_route(300.0)
    aggregator.note_ego_width(2.0)
    aggregator.note_obstacle('170', route, Vec2(150.0, 0.0))
    aggregator.update(route, Vec2(140.0, 3.0))   # 회피 구간 — 뺀다
    aggregator.update(route, Vec2(20.0, 0.5))
    assert aggregator.departure_ratio(None) == pytest.approx(0.5 / 2.75, abs=TOL)


def test_ego_width_first_value_is_kept():
    aggregator = RouteDepartureAggregator()
    aggregator.note_ego_width(2.163)
    aggregator.note_ego_width(5.0)
    aggregator.update(straight_route(), Vec2(10.0, 2.8315))
    lanes = LaneAttributes((False, False), (3.5, 3.5))
    assert aggregator.departure_ratio(lanes) == pytest.approx(1.0, abs=1e-4)
