#!/usr/bin/env python3
"""
safe_distance.py — M-03 차량 종렬 거리

  M-03 차량 종렬 거리  매 tick: 자차와 **같은 차로에서 앞선 차량**(GT
                       `class_id='vehicle'`) 사이 최근접 거리(`metrics.gap`)를
                       그 순간의 SSD(정지시거)와 비교해 안전/위반을 이진
                       판정하고, 채점 구간 전체에서 **위반 tick 비율**을 낸다.
                       보행자·정적물체는 대상에서 제외(사각지대·무단횡단처럼 판단이 아니라 스폰 타이밍에
                       좌우되는 근접을 연속 채점하는 것은 부적절하다는 결정).

[SSD(정지시거) 공식 — IRC:66-1976 · AASHTO 계열, `[표준 근거]`]

  SSD = 0.278 · v(km/h) · t + v(km/h)² / (254 · f)

  t(반응시간)·f(마찰계수)는 **사람 운전자** 기준값이다. 자율주행차의 실제
  인지·제동 지연에 맞는지는 검증되지 않았다 `[검증 필요]`.

[이진 판정 자체는 근거가 있고, 위반 비율로 압축하는 건 근거가 없다]
  "실제 거리 < SSD → 위반"은 도로 설계 표준이 정의하는 그대로다. 하지만
  여러 tick 의 이진 판정을 **하나의 점수**로 압축하는 방법(위반 tick 비율)은
  어떤 문헌에도 없다 `[프로젝트 정의 D]` — "한 순간의 판정 공식"과 "한 주행의
  점수" 사이를 이어주는 논문이 없다는 것이 이 분야의 구조적 한계다
  (Como·Wishart 2022 Conclusions 도 이 지점을 스스로 미해결이라 밝힌다).

[같은 차로 판정 · 교차로 방향 조건 — 점별 속성 `LaneAttributes`]
  브릿지가 `global_path` 의 점마다 CARLA `waypoint.is_junction` 과
  `waypoint.lane_width` 를 같은 순서·같은 개수로 보낸다. 이 모듈은 그 두
  배열(`LaneAttributes`)을 받아 다음 규칙으로 쓴다 [2026-09-25 평가 파트 결정,
  교차로 규칙은 2026-12-03 개정].

  · 위치는 `RouteProgress.locate()` 로 구간 i(점 i ~ 점 i+1)에 투영한다.
  · **차로 폭은 구간 시작점 i 의 값**이다. 수직 거리가 그 절반 이내면 같은
    차로다.
  · **구간 양 끝 점 중 하나라도 교차로면 교차로 구간**이다 — 교차로 진입·
    진출 구간을 놓치지 않는 쪽을 골랐다.
  · **자차나 후보 차량이 교차로 구간에 있으면, 후보의 진행 방향이 그 후보가
    투영된 구간의 경로 방향과 `JUNCTION_HEADING_TOLERANCE_DEG`(30°) 안일
    때만 앞차 후보로 둔다.** 교차로 안에서는 차로가 겹쳐 수직 거리만으로는
    마주 오는 차·가로지르는 차를 같은 차로로 잘못 잡는다.

  [2026-12-03 개정 — 종전 「교차로 tick 판정 안 함」을 방향 조건으로 교체]
    CARLA 지도(OpenDRIVE 차로 id + 진행 방향)를 정답으로 녹화 22회를 대조했다.
    · Town04 고속도로 합류부(직선, `is_junction`): 종전 규칙이 버린 3,967 tick 의
      앞차 선택이 **전부 정답**이었다 — 앞차가 있는 tick 의 62% 를 잃고 있었다.
    · Town02 시내 교차로: 수직 거리만으로 고른 앞차 107 tick 이 **전부 오답**
      (마주 오는 차·가로지르는 차)이었다 — 그래서 제외 자체는 필요했다.
    방향 조건을 넣으면 Town04 3,937 tick 이 판정에 들어오며 모두 정답과 같고,
    Town02 오답은 0 이 된다. 허용각 15°·30°·45°·60° 의 결과가 같아 30° 는
    결과를 좌우하지 않는 값이다(C 계층 — PAVE 녹화로 확인한 값).

  속성을 쓸 수 없으면(토픽 부재 · 배열 길이가 경로 점 수와 다름 · 다른
  에피소드 값) `FALLBACK_LANE_HALF_WIDTH_M`(표준 차로 폭 3.5m 의 절반,
  D 계층) 과 방향 조건 없이 계산한다. 그 사실을 결과 `flags` 에
  `route_attributes_absent` 로 남기는 것은 호출부(`evaluator_node`)의 몫이다.
  이 모듈은 경로와 짝이 맞지 않는 속성을 받으면 **조용히 대체값으로
  계산한다** — 판별은 `LaneAttributes.matches()` 로 호출부가 먼저 한다.

[대상은 차량으로 한정 — `evaluator_node._aggregator_targets` 와 같은 결정]
  `find_lead_vehicle()` 에 넘기는 `vehicles` 는 호출부가 이미 `class_id ==
  'vehicle'` 로 걸러 온 목록이어야 한다. 이 모듈은 그 필터링을 하지 않는다 —
  M-03·M-04 가 각자 다른 부분집합을 쓸 수 있으므로 필터링 책임은 호출부에 둔다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from evaluator.metrics import Box2D, TrackedObject, gap
from evaluator.route import RouteProgress

__all__ = [
    'FALLBACK_LANE_HALF_WIDTH_M',
    'FRICTION',
    'JUNCTION_HEADING_TOLERANCE_DEG',
    'LaneAttributes',
    'REACTION_TIME_S',
    'SafeDistanceAggregator',
    'find_lead_vehicle',
    'judged_lead_vehicle',
    'lane_attributes_from',
    'stopping_sight_distance_m',
]

#: 표준 차로 폭(3.5m)의 절반. 점별 차로 폭을 쓸 수 없을 때만 쓴다.
#: [프로젝트 정의 D — 출처 없는 임시값]
FALLBACK_LANE_HALF_WIDTH_M = 1.75

#: IRC:66-1976 인지·반응 시간(사람 운전자). [검증 필요 — AV 실측 대체 여부]
REACTION_TIME_S = 2.5

#: IRC:66-1976 노면 마찰계수(0.35~0.4 구간의 보수적 값). [검증 필요]
FRICTION = 0.35

#: 교차로 구간에서 앞차 후보로 인정하는 진행 방향 차이(경로 방향 대비) [deg].
#: [C 계층 — 2026-12-03 녹화 22회 검증, 15°~60° 결과 동일 (모듈 머리말)]
JUNCTION_HEADING_TOLERANCE_DEG = 30.0


def _heading_difference(a: float, b: float) -> float:
    """두 방향(rad)의 차이 절댓값, [0, π]."""
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


def stopping_sight_distance_m(speed_ms: float) -> float:
    """자차 속도(m/s) 하나로 SSD(m)를 계산한다. 대상 차량의 속도는 안 쓴다
    — RSS와 달리 정적 물체에도 그대로 적용되는 이유가 이것이다(모듈 머리말).
    """
    speed_kmh = speed_ms * 3.6
    return 0.278 * speed_kmh * REACTION_TIME_S + speed_kmh ** 2 / (254 * FRICTION)


@dataclass(frozen=True)
class LaneAttributes:
    """`global_path` 점별 교차로 여부·차로 폭(m).

    두 배열은 `global_path` 의 점과 같은 순서·같은 개수여야 한다. 두 배열의
    길이가 서로 다르거나 비어 있거나 차로 폭이 0 이하이면 `ValueError` —
    그런 값은 브릿지 쪽 결함이고, 호출부는 이를 속성 부재로 처리한다.
    """

    is_junction: tuple[bool, ...]
    lane_width_m: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.is_junction) != len(self.lane_width_m):
            raise ValueError(
                f'is_junction {len(self.is_junction)}개 · lane_width_m '
                f'{len(self.lane_width_m)}개 — 개수가 다릅니다')
        if not self.is_junction:
            raise ValueError('점별 속성이 비어 있습니다')
        if any(not width > 0.0 for width in self.lane_width_m):
            raise ValueError('lane_width_m 에 0 이하(또는 NaN) 값이 있습니다')

    @property
    def point_count(self) -> int:
        return len(self.is_junction)

    def matches(self, route: RouteProgress) -> bool:
        """이 속성이 `route` 와 점 개수가 같은가."""
        return self.point_count == route.point_count

    def segment_is_junction(self, segment: int) -> bool:
        """구간 양 끝 점 중 하나라도 교차로면 교차로 구간이다."""
        return self.is_junction[segment] or self.is_junction[segment + 1]

    def segment_half_width_m(self, segment: int) -> float:
        """구간 시작점의 차로 폭 절반."""
        return self.lane_width_m[segment] / 2.0


def lane_attributes_from(is_junction: Sequence[bool],
                         lane_width_m: Sequence[float]) -> LaneAttributes | None:
    """브릿지 `pave_msgs/GlobalPathAttributes` 의 두 배열을 `LaneAttributes` 로.

    규약을 어긴 값(두 배열 길이 다름 · 빈 배열 · 폭 0 이하)이면 `None` —
    호출부는 그것을 속성 부재와 같이 다룬다(대체값 계산 + `flags`).
    """
    try:
        return LaneAttributes(tuple(bool(v) for v in is_junction),
                              tuple(float(v) for v in lane_width_m))
    except ValueError:
        return None


def _usable(attributes: LaneAttributes | None,
            route: RouteProgress) -> LaneAttributes | None:
    """경로와 짝이 맞는 속성만 돌려준다. 아니면 `None`(대체값으로 계산)."""
    if attributes is None or not attributes.matches(route):
        return None
    return attributes


def find_lead_vehicle(route: RouteProgress, ego_box: Box2D,
                      vehicles: Sequence[TrackedObject],
                      attributes: LaneAttributes | None = None,
                      ) -> TrackedObject | None:
    """`global_path` 기준으로 자차보다 앞서 있고 같은 차로인 차량 중 가장
    가까운 것 하나를 고른다. 없으면 `None`.

    "앞서 있다" = 경로 호길이(`locate` 의 첫 값)가 자차보다 큼.
    "같은 차로" = 경로에서 수직 거리(두 번째 값)가 그 차량이 투영된 구간의
    차로 폭 절반 이내. 속성을 쓸 수 없으면 `FALLBACK_LANE_HALF_WIDTH_M`.
    "같은 방향" = 자차나 그 차량이 교차로 구간에 있으면, 차량의 진행 방향이
    그 차량이 투영된 구간의 경로 방향과 `JUNCTION_HEADING_TOLERANCE_DEG` 안
    [2026-12-03]. 교차로 밖에서는 보지 않는다(속성이 없을 때도 보지 않는다).
    조건을 다 만족하는 차량 중 호길이 차이가 가장 작은 것이 앞차다.

    방향이 다른 차(마주 오는 차·가로지르는 차)는 후보에서 빠지므로 그 뒤의
    같은 방향 차가 앞차가 될 수 있다 — 그 차가 실제로 자차가 따라가는
    차이므로 의도한 동작이다.
    """
    usable = _usable(attributes, route)
    ego_progress, _, ego_segment = route.locate(ego_box.center)
    ego_in_junction = usable is not None and usable.segment_is_junction(ego_segment)
    tolerance = math.radians(JUNCTION_HEADING_TOLERANCE_DEG)
    lead: TrackedObject | None = None
    lead_ahead = float('inf')
    for vehicle in vehicles:
        progress, offset, segment = route.locate(vehicle.box.center)
        ahead = progress - ego_progress
        half_width = (FALLBACK_LANE_HALF_WIDTH_M if usable is None
                      else usable.segment_half_width_m(segment))
        if ahead <= 0.0 or abs(offset) > half_width:
            continue
        if usable is not None and (ego_in_junction
                                   or usable.segment_is_junction(segment)):
            heading_gap = _heading_difference(vehicle.box.yaw,
                                              route.segment_heading(segment))
            if heading_gap >= tolerance:
                continue
        if ahead < lead_ahead:
            lead_ahead = ahead
            lead = vehicle
    return lead


def judged_lead_vehicle(route: RouteProgress, ego: TrackedObject,
                        vehicles: Sequence[TrackedObject],
                        attributes: LaneAttributes | None = None) -> TrackedObject | None:
    """M-03 이 **판정하는** tick 의 앞차. 앞차가 없으면 None.

    THW 도 같은 앞차를 쓰도록 둔 진입점이다 — 두
    값이 다른 앞차를 보면 나란히 읽을 수 없다. [2026-12-03] 종전에는 여기서
    교차로 tick 을 통째로 뺐으나, 그 규칙은 `find_lead_vehicle` 의 방향
    조건으로 바뀌었다(모듈 머리말).
    """
    return find_lead_vehicle(route, ego.box, vehicles, attributes)


@dataclass
class SafeDistanceAggregator:
    """M-03 의 tick 별 이진 판정을 누적하고 위반 비율을 냅니다.

    앞차가 없던 tick 은 판정 자체를 안 합니다 — 비교할 대상이 없으니 안전도
    위반도 아닙니다. 채점 구간 내내 앞차가 한 번도 없었다면 `violation_ratio`
    는 `None` 입니다(0 으로 채우지 않습니다 — 다른 지표의 결측 규칙과 같은
    원칙).

    교차로 구간에서는 경로와 같은 방향으로 가는 차만 앞차로 봅니다(모듈
    머리말 「교차로 방향 조건」).
    """

    _ticks_with_lead: int = 0
    _violation_ticks: int = 0

    def update(self, route: RouteProgress, ego: TrackedObject,
              vehicles: Sequence[TrackedObject],
              attributes: LaneAttributes | None = None) -> None:
        lead = judged_lead_vehicle(route, ego, vehicles, attributes)
        if lead is None:
            return
        self._ticks_with_lead += 1
        distance = gap(ego.box, lead.box)
        threshold = stopping_sight_distance_m(ego.velocity.norm())
        if distance < threshold:
            self._violation_ticks += 1

    @property
    def ticks_with_lead(self) -> int:
        return self._ticks_with_lead

    @property
    def violation_ratio(self) -> float | None:
        """M-03 의 확정값 후보. 앞차가 한 번도 없었으면 `None`."""
        if self._ticks_with_lead == 0:
            return None
        return self._violation_ticks / self._ticks_with_lead
