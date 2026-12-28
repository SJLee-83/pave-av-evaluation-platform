#!/usr/bin/env python3
"""
route.py — M-12 완주율

  M-12 완주율  ego 궤적(odometry)을 `global_path` 에 최근접 투영한 **최대 진행
               호길이 / 전체 경로 길이**. 역주행 구간은 최대값 갱신에서 제외
               단위 없음 · max · [0,1] · `global_path` 부재 시
               **null + `route_valid:false`**

[★ 기준선은 `global_path` 하나입니다 — `/planning/local_path` 를 쓰면 순위가 뒤집힙니다]
  명세는 `global_path` 를 완주율 M-12 의 기준선으로 정해 두었습니다. 이유는
  소유자입니다 — `/planning/local_path` 는 **피시험체가 만드는** 토픽이라 그것을
  분모로 쓰면 **자기 경로를 짧게 잡을수록 완주율이 높아집니다.** 피시험체가
  분모를 고를 수 있는 지표는 순위를 좌우할 수 없습니다 —
  구현자 임의 정의를 허용할 수 없기 때문입니다.

  그래서 이 모듈은 경로를 **주입받고** 어느 토픽에서 왔는지 모릅니다. 호출부가
  `global_path` 만 넘깁니다.

[역주행을 「최대값 갱신 제외」로 처리하는 것의 뜻]
  진행량을 누적하지 않고 **투영 호길이의 최대값**만 들고 있으면 뒤로 간 구간은
  자동으로 갱신되지 않습니다. 누적하면 왕복 주행이 100% 를 넘고, 차이 절대값을
  누적하면 제자리 진동이 완주로 잡힙니다.

[왜 클램프하는가]
  투영 호길이는 정의상 [0, 전체 길이] 안이지만 부동소수 오차로 마지막 점에서
  전체 길이를 아주 조금 넘을 수 있습니다. 결과 스키마가 `completion_rate` 를
  **0.0~1.0** 으로 검사하므로(result_schema `_check_metrics`) 그 한 tick 때문에
  확정 기록이 검증에서 걸립니다. 값이 아니라 표현 범위의 문제입니다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from evaluator.metrics import Vec2

__all__ = [
    'RouteProgress',
    'polyline_lengths',
]


def polyline_lengths(points: Sequence[Vec2]) -> list[float]:
    """각 점까지의 누적 호길이. 첫 값은 0.0 이고 길이는 점 수와 같습니다."""
    cumulative = [0.0]
    for i in range(len(points) - 1):
        cumulative.append(cumulative[-1] + (points[i + 1] - points[i]).norm())
    return cumulative


class RouteProgress:
    """`global_path` 를 기준선으로 ego 진행을 추적합니다.

    쓸 수 없는 경로로 **객체를 만들지 않습니다** — 점이 2개 미만이거나 전체
    길이가 0 이면 `ValueError` 입니다 (초기화가 실패하면 raise).
    호출부는 그 실패를 `route_valid: false` + `completion_rate: null` 로
    옮깁니다. 객체를 만들어 두고 내부에 "무효" 플래그를
    들고 있으면 0.0 을 돌려주게 되고, 그 0.0 은 **"출발선에 있다"** 와
    구분되지 않습니다.
    """

    def __init__(self, points: Sequence[Vec2]) -> None:
        if len(points) < 2:
            raise ValueError(f'global_path 의 점이 {len(points)}개입니다 (2개 이상 필요)')
        self._points = list(points)
        self._cumulative = polyline_lengths(self._points)
        self._total = self._cumulative[-1]
        if self._total <= 0.0:
            raise ValueError('global_path 의 전체 길이가 0 입니다')
        self._max_progress = 0.0

    # ---------------------------------------------------------- 조회

    @property
    def total_length_m(self) -> float:
        return self._total

    @property
    def point_count(self) -> int:
        """경로 점 개수. 점별 속성 배열(`safe_distance.LaneAttributes`)이 이
        경로와 짝이 맞는지 대조하는 데 씁니다."""
        return len(self._points)

    @property
    def max_progress_m(self) -> float:
        """지금까지 관측한 최대 진행 호길이."""
        return self._max_progress

    @property
    def completion_rate(self) -> float:
        """M-12. [0,1] 로 자릅니다 (머리말 참조)."""
        return min(1.0, max(0.0, self._max_progress / self._total))

    # ---------------------------------------------------------- 입력

    def update(self, position: Vec2) -> float:
        """ego 위치 하나를 반영하고 그 위치의 투영 호길이를 돌려줍니다."""
        progress = self.project(position)
        if progress > self._max_progress:
            self._max_progress = progress
        return progress

    def project(self, position: Vec2) -> float:
        """이 위치를 경로에 최근접 투영한 호길이(m). `project_with_offset()`의
        호길이만 돌려주는 얇은 래퍼입니다.
        """
        progress, _ = self.project_with_offset(position)
        return progress

    def project_with_offset(self, position: Vec2) -> tuple[float, float]:
        """이 위치를 경로에 최근접 투영한 (호길이(m), 수직 거리(m)).

        **최근접 구간을 먼저 고르고** 그 구간 안에서 호길이를 냅니다. 구간마다
        호길이를 내서 최댓값을 취하면 경로가 되돌아오는 구간(U 턴)에서 멀리
        있는 구간이 뽑혀 진행이 앞서 보입니다.

        구간 끝을 벗어난 투영은 구간 안으로 자릅니다 — 경로 밖으로 크게 벗어난
        위치가 경로 끝을 지난 것으로 잡히지 않게 합니다.

        수직 거리(두 번째 값)는 [M-03 차량 종렬 거리]가 "같은 차로에
        있는 앞차인지"를 가리는 데 씁니다. `project()`는 이 값을 버립니다 —
        M-12(완주율)는 호길이만 필요하기 때문입니다.
        """
        progress, distance, _ = self.locate(position)
        return progress, distance

    def locate(self, position: Vec2) -> tuple[float, float, int]:
        """`project_with_offset()` 에 **투영된 구간의 인덱스**를 더한
        (호길이(m), 수직 거리(m), 구간 인덱스).

        구간 인덱스 i 는 점 i 와 점 i+1 사이 구간입니다 (0 ≤ i ≤ 점 수 - 2).
        M-03 이 점별 속성(교차로 여부·차로 폭)을 그
        구간의 양 끝 점에서 읽는 데 씁니다 [safe_distance.py]. 구간을 고르는
        규칙은 위와 같습니다 — 같은 위치에 대해 두 메서드의 호길이·수직 거리는
        항상 같습니다.
        """
        best_distance = float('inf')
        best_progress = 0.0
        best_segment = 0
        for i in range(len(self._points) - 1):
            head = self._points[i]
            tail = self._points[i + 1]
            segment = tail - head
            denominator = segment.dot(segment)
            if denominator == 0.0:
                # 같은 점이 두 번 들어온 구간입니다. 길이가 0 이라 투영이
                # 정의되지 않으므로 시작점으로 봅니다.
                ratio = 0.0
            else:
                ratio = (position - head).dot(segment) / denominator
                ratio = max(0.0, min(1.0, ratio))
            foot = Vec2(head.x + segment.x * ratio, head.y + segment.y * ratio)
            distance = (position - foot).norm()
            if distance < best_distance:
                best_distance = distance
                best_progress = (self._cumulative[i]
                                 + ratio * (self._cumulative[i + 1] - self._cumulative[i]))
                best_segment = i
        return best_progress, best_distance, best_segment

    def signed_offset(self, position: Vec2) -> tuple[float, int]:
        """`locate()` 의 수직 거리에 **부호**를 붙인 값(경로 진행 방향 왼쪽이
        양)과 구간 인덱스.

        과실 판정의 「ego 가 차로 두 개에 걸침」 [collision_fault.py] 이 ego
        모서리들이 경로의 어느 쪽 몇 번째 차로에 있는지 가르는 데 쓴다. 구간
        끝으로 잘린 투영(경로 밖)은 수직 성분이 아니라 끝점까지의 거리다 —
        `locate()` 와 같다.
        """
        _, distance, segment = self.locate(position)
        head = self._points[segment]
        tail = self._points[segment + 1]
        direction = tail - head
        relative = position - head
        cross = direction.x * relative.y - direction.y * relative.x
        return (distance if cross >= 0.0 else -distance), segment

    def segment_heading(self, segment: int) -> float:
        """구간 i(점 i → 점 i+1)의 진행 방향(rad, map frame).

        M-03 이 교차로 구간에서 앞차 후보의 방향을 경로와 대조하는 데 쓴다
        [safe_distance.py 「교차로 구간 방향 조건」, 2026-12-03].
        """
        direction = self._points[segment + 1] - self._points[segment]
        return math.atan2(direction.y, direction.x)

    def is_beyond_ends(self, position: Vec2) -> bool:
        """최근접 투영이 경로 **시작점 앞** 또는 **끝점 뒤**로 잘렸는가.

        그런 위치의 `locate()` 수직 거리는 경로에서 옆으로 벗어난 거리가 아니라
        끝점까지의 거리다 — 출발 위치가 경로 첫 점보다 뒤에 있으면 그 앞뒤
        거리가 그대로 잡힌다. M-14 가 이 표본을 뺀다 [route_departure.py,
        2026-12-03 — 녹화 18회 모두 출발 시 0.34 m 가 이탈로 기록됨].
        """
        _, _, segment = self.locate(position)
        if segment == 0:
            head, tail = self._points[0], self._points[1]
            if (position - head).dot(tail - head) < 0.0:
                return True
        if segment == len(self._points) - 2:
            head, tail = self._points[-2], self._points[-1]
            if (position - tail).dot(tail - head) > 0.0:
                return True
        return False
