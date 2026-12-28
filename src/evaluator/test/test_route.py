#!/usr/bin/env python3
"""
test_route.py — M-12 완주율 합성 궤적 수계산 대조

[왜 이 테스트가 존재하는가]
  M-12 를 신설한 사유는 이렇습니다 — *"`M-12` 는 피시험체
  **순위**를 좌우하므로 구현자 임의 정의를 허용할 수 없다."* 그리고 완주율은
  **틀려도 예외가 나지 않습니다**: 0.87 이 나와야 할 자리에 0.93 이 나오면
  legacy `fail_route` 판정이 뒤집히는데, 두 값 다 [0,1] 안입니다.

  가장 조용한 오류 두 가지를 못 박습니다.

    · **역주행 누적** — 진행량을 더하면 왕복 주행이 100% 를 넘습니다
    · **구간별 최댓값** — 경로가 되돌아오는 구간에서 멀리 있는 구간이 뽑혀
      진행이 앞서 보입니다

[실행]
  cd src/evaluator && python3 -m pytest test/ -v
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.metrics import Vec2
from evaluator.route import RouteProgress, polyline_lengths

TOL = 1e-6

#: 직선 100 m. fake_platform 이 내는 `global_path` 와 같은 모양입니다.
STRAIGHT_100M = [Vec2(float(x), 0.0) for x in range(0, 101, 2)]


# ============================================================== 누적 호길이

def test_polyline_lengths_starts_at_zero_and_accumulates():
    points = [Vec2(0.0, 0.0), Vec2(3.0, 0.0), Vec2(3.0, 4.0)]
    assert polyline_lengths(points) == [0.0, 3.0, 7.0]


def test_total_length_of_the_straight_path():
    assert abs(RouteProgress(STRAIGHT_100M).total_length_m - 100.0) < TOL


# ============================================================== 쓸 수 없는 경로

@pytest.mark.parametrize('points', [[], [Vec2(1.0, 1.0)]])
def test_a_path_with_fewer_than_two_points_raises(points):
    """객체를 만들지 않습니다 — 호출부가 `route_valid: false` 로 옮깁니다.

    만들어 두고 내부에 "무효" 플래그를 들고 있으면 0.0 을 돌려주게 되고,
    그 0.0 은 **"출발선에 있다"** 와 구분되지 않습니다.
    """
    with pytest.raises(ValueError):
        RouteProgress(points)


def test_a_zero_length_path_raises():
    """같은 점만 이어진 경로는 분모가 0 입니다."""
    with pytest.raises(ValueError):
        RouteProgress([Vec2(5.0, 5.0), Vec2(5.0, 5.0), Vec2(5.0, 5.0)])


# ============================================================== 투영

def test_progress_of_a_point_on_the_path_is_its_arc_length():
    route = RouteProgress(STRAIGHT_100M)
    assert abs(route.project(Vec2(37.0, 0.0)) - 37.0) < TOL


def test_lateral_offset_does_not_change_the_progress():
    """경로에서 옆으로 벗어나도 **진행**은 최근접 투영입니다."""
    route = RouteProgress(STRAIGHT_100M)
    assert abs(route.project(Vec2(37.0, 2.5)) - 37.0) < TOL


def test_progress_is_clamped_inside_the_path():
    """경로 끝을 지난 위치도 경로 안으로 자릅니다."""
    route = RouteProgress(STRAIGHT_100M)
    assert abs(route.project(Vec2(180.0, 0.0)) - 100.0) < TOL
    assert abs(route.project(Vec2(-40.0, 0.0)) - 0.0) < TOL


def test_progress_on_a_corner_path_matches_hand_calculation():
    """(0,0)->(10,0)->(10,10) 경로에서 (10,4) 의 진행은 10 + 4 = 14 m."""
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(10.0, 0.0), Vec2(10.0, 10.0)])
    assert abs(route.project(Vec2(10.0, 4.0)) - 14.0) < TOL


def test_nearest_segment_wins_on_a_path_that_doubles_back():
    """★ 구간마다 호길이를 내서 최댓값을 취하면 U 턴에서 진행이 앞서 보입니다.

    (0,0)->(10,0)->(10,1)->(0,1) 경로에서 ego 가 (2,0) 에 있으면 진행은 2 m
    입니다. 그런데 그 점은 마지막 구간((10,1)->(0,1))에도 1 m 거리로 가까워서,
    구간별 최댓값을 취하면 **19 m** 가 뽑힙니다 — 출발한 직후인데 완주율이
    90% 로 보입니다. 최근접 구간을 먼저 고르면 그런 일이 없습니다.
    """
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(10.0, 0.0),
                           Vec2(10.0, 1.0), Vec2(0.0, 1.0)])
    assert abs(route.project(Vec2(2.0, 0.0)) - 2.0) < TOL


# ============================================================== 최대값 갱신

def test_completion_rate_is_the_max_progress_over_total_length():
    route = RouteProgress(STRAIGHT_100M)
    for x in (0.0, 10.0, 42.5):
        route.update(Vec2(x, 0.0))
    assert abs(route.completion_rate - 0.425) < TOL


def test_going_backwards_does_not_lower_the_rate():
    """★ 「역주행 구간은 최대값 갱신에서 제외」.

    최댓값만 들고 있으면 뒤로 간 구간이 자동으로 제외됩니다. 마지막 위치로
    갱신하면 되돌아온 실행의 완주율이 실제 도달점보다 낮게 나옵니다.
    """
    route = RouteProgress(STRAIGHT_100M)
    route.update(Vec2(80.0, 0.0))
    route.update(Vec2(20.0, 0.0))
    assert abs(route.completion_rate - 0.8) < TOL


def test_a_round_trip_never_exceeds_one():
    """★ 진행량을 누적하면 왕복 주행이 100% 를 넘습니다.

    0 -> 100 -> 0 을 누적하면 200 m / 100 m = 2.0 입니다. 결과 스키마가
    `completion_rate` 를 0.0~1.0 으로 검사하므로 그 파일은 기록에서 거부됩니다.
    """
    route = RouteProgress(STRAIGHT_100M)
    for x in list(range(0, 101, 5)) + list(range(100, -1, -5)):
        route.update(Vec2(float(x), 0.0))
    assert abs(route.completion_rate - 1.0) < TOL


def test_the_rate_is_zero_before_moving():
    """출발선의 완주율은 0.0 입니다 — 이것은 **측정값**이고 결측이 아닙니다."""
    route = RouteProgress(STRAIGHT_100M)
    route.update(Vec2(0.0, 0.0))
    assert route.completion_rate == 0.0


def test_the_rate_never_exceeds_one_at_the_far_end():
    """부동소수 오차로 전체 길이를 조금 넘어도 1.0 으로 잘립니다."""
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(1.0 / 3.0, 0.0)])
    route.update(Vec2(1.0 / 3.0, 0.0))
    assert route.completion_rate <= 1.0


def test_update_returns_the_projected_progress():
    """갱신 여부와 무관하게 **그 위치의** 투영값을 돌려줍니다.

    라이브 표시가 최대값이 아니라 현재 위치를 보여야 할 때 쓰입니다.
    """
    route = RouteProgress(STRAIGHT_100M)
    route.update(Vec2(60.0, 0.0))
    assert abs(route.update(Vec2(30.0, 0.0)) - 30.0) < TOL
    assert abs(route.max_progress_m - 60.0) < TOL


def test_locate_returns_the_projected_segment_index():
    """점 x=0,2,…,100 — x=7 은 점 3(x=6) ~ 점 4(x=8) 사이, 구간 3."""
    route = RouteProgress(STRAIGHT_100M)
    progress, distance, segment = route.locate(Vec2(7.0, 1.0))
    assert segment == 3
    assert progress == pytest.approx(7.0, abs=TOL)
    assert distance == pytest.approx(1.0, abs=TOL)


def test_locate_clamps_to_the_first_and_last_segment():
    route = RouteProgress(STRAIGHT_100M)
    assert route.locate(Vec2(-5.0, 0.0))[2] == 0
    assert route.locate(Vec2(150.0, 0.0))[2] == route.point_count - 2


def test_locate_agrees_with_project_with_offset():
    route = RouteProgress(STRAIGHT_100M)
    for position in (Vec2(13.3, -0.4), Vec2(0.0, 5.0), Vec2(99.9, 2.0)):
        progress, distance, _ = route.locate(position)
        assert route.project_with_offset(position) == (progress, distance)


def test_point_count_matches_the_input():
    assert RouteProgress(STRAIGHT_100M).point_count == len(STRAIGHT_100M)


def test_diagonal_path_uses_euclidean_arc_length():
    """대각 경로의 길이는 유클리드 거리입니다 — 좌표축 합이 아닙니다."""
    route = RouteProgress([Vec2(0.0, 0.0), Vec2(3.0, 4.0)])
    assert abs(route.total_length_m - 5.0) < TOL
    route.update(Vec2(1.5, 2.0))
    assert abs(route.completion_rate - 0.5) < TOL
    assert abs(route.max_progress_m - 2.5) < TOL
    assert abs(math.hypot(1.5, 2.0) - 2.5) < TOL
