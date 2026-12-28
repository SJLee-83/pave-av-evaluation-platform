#!/usr/bin/env python3
"""
route_departure.py — M-14 노선이탈

  M-14 노선이탈  ego 궤적(odometry)을 `global_path` 에 최근접 투영했을 때의
                수직 거리(`route.RouteProgress.project_with_offset` 의 두
                번째 값) 중 채점 구간 전체의 최댓값. `global_path` 부재 시
                null. m · max · ≥0

[M-03 에서 분리한 이유]
  자차-차량 관계(M-03 차량 종렬 거리)와 자차-도로 관계(M-14 노선이탈)는
  서로 다른 대상이라 하나의 지표로 묶지 않는다 —
  2026-09-23 결정.

[값 자체는 미터다 — 점수화는 여기서 안 한다]
  명세의 원칙("지표 값은 측정 결과이며 그 자체가 Safety Evaluation
  Result 가 아니다")을 M-03 과 다르게 따른다. M-03 은 SSD 비교가 정의
  자체에 들어있어 위반 비율을 값으로 내지만, M-14 는 순수 거리(m)만 내고
  점수화(g=1-min(r,1))는 `safety_score_engine.py` 의 몫이다. 점수에 쓰는
  차로 기준 비율 r 은 `departure_ratio()` 가 낸다 [2026-12-03, 아래 클래스].

[결측이 0 이 아닌 이유]
  odometry 표본이 한 번도 없었던 채점 구간(수신 결손 등)의 `max_offset_m`
  은 `None` 이다. `0.0` 은 "경로 위에 정확히 있었다"는 **정상적인 측정
  결과**라 결손과 같은 값이 되면 둘을 영원히 구분할 수 없다 — 다른 지표의
  결측 규칙과 같은 원칙이다.

[회피 구간 제외 — 2026-09-26]
  정적 장애물(GT `class_id='static'`, 콘·박스) 앞뒤 `AVOIDANCE_WINDOW_M`
  (50 m) 안의 표본은 최댓값에서 뺀다. 시나리오는 직선 왕복 2차로라 콘을 피하면
  중앙선을 넘을 수밖에 없고, 그 이탈을 감점하면 정상 회피가 실제 이탈과
  같은 값이 된다.

  근거는 CARLA Leaderboard 2.1 이다 — scenario_runner(leaderboard-2.1)
  `route_obstacles.py` 의 `AccidentTwoWays`·`ParkedObstacleTwoWays` 는
  장애물 50 m 안(`_trigger_distance`)에서 `SwitchWrongDirectionTest(False)`
  로 역주행 판정을 끄고, 장애물 50 m 앞 지점(`_end_distance`)을 지나면 다시
  켠다. 도로교통법 제13조제4항제2호(장애로 우측 통행이 불가하면 중앙이나
  좌측 통행 가능)와도 방향이 같다. 50 m 의 근거는 원 코드에 없다.

  CARLA 의 「진입 후 5 s 대기」는 옮기지 않는다 — 그 5 s 는 반대 차로 흐름을
  멈추는 동작(`ChangeOppositeBehavior`)과 묶여 있고, PAVE 에는 그 동작이 없다.

  구간은 **호길이**로 잡는다. 장애물과 ego 를 같은 `global_path` 에 투영해
  `|s_ego - s_obs| <= 50` 이면 뺀다. 장애물이 여럿이면 각 구간의 합집합이다.
  표본을 모두 모아 두었다가 확정할 때 거른다 — 장애물이 GT 에 처음 보인
  tick 보다 앞선 표본도 그 구간 안이면 빠져야 하기 때문이다.

  구간 밖 표본이 하나도 없으면 `None` 이다(아래 결측 규칙과 같다). 장애물
  하나만 있는 짧은 경로(`obstacle_only`)는 경로 전체가 구간 안이라 M-14 가
  결측으로 빠진다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evaluator.metrics import Vec2
from evaluator.route import RouteProgress
from evaluator.safe_distance import FALLBACK_LANE_HALF_WIDTH_M, LaneAttributes

__all__ = ['AVOIDANCE_WINDOW_M', 'RouteDepartureAggregator']

#: 정적 장애물 앞뒤로 M-14 에서 빼는 호길이 [m] — CARLA Leaderboard 2.1
#: `route_obstacles.py` 의 `_trigger_distance`·`_end_distance` (위 머리말).
AVOIDANCE_WINDOW_M = 50.0


@dataclass(frozen=True)
class _Sample:
    progress: float      # 투영 호길이 (m)
    offset: float        # 경로에서의 수직 거리 (m)
    segment: int         # 투영된 구간 인덱스 — 그 지점의 차로 폭을 읽는다
    beyond_ends: bool    # 투영이 경로 시작점 앞·끝점 뒤로 잘렸는가


@dataclass
class RouteDepartureAggregator:
    """odometry 표본마다 경로에서 수직으로 얼마나 떨어졌는지 재고, 정적
    장애물 회피 구간을 뺀 나머지의 최댓값을 남깁니다.

    [경로 밖 표본 제외 — 2026-12-03]
      투영이 경로 시작점 앞·끝점 뒤로 잘린 표본은 뺀다
      (`RouteProgress.is_beyond_ends`). 그 위치의 「수직 거리」는 옆으로
      벗어난 거리가 아니라 끝점까지의 앞뒤 거리다. 녹화 18회(Town04) 모두
      출발 위치가 경로 첫 점보다 0.34 m 뒤라 그 값이 주행과 무관하게 M-14
      최댓값이 됐다(실제 주행 중 최대 이탈 0.009 m).

    [차로 기준 정규화 — 2026-12-03]
      `departure_ratio()` 는 표본마다 `수직 거리 / (차로 폭/2 + 차 폭/2)` 의
      최댓값이다. 분모는 ego 중심이 그만큼 벗어나면 **차체 전체가 차로 밖**에
      있게 되는 거리다(3.5 m 차로·차 폭 2.163 m → 2.83 m, 4.0 m 차로 →
      3.08 m). 종전 고정값 5 m(SafeBench RF x_max — 평균 거리 기준을 최댓값에
      적용)는 차가 옆 차로로 완전히 넘어가도 0.43 점이 남아 관대했다.
    """

    _samples: list[_Sample] = field(default_factory=list)
    #: 정적 장애물 id → 경로 위 호길이. 정적이라 처음 본 값과 같다.
    _obstacles: dict[str, float] = field(default_factory=dict)
    #: ego 차 폭 (m). GT 에서 ego 를 처음 본 값이다.
    _ego_width_m: float | None = None

    def update(self, route: RouteProgress, position: Vec2) -> None:
        progress, offset, segment = route.locate(position)
        self._samples.append(
            _Sample(progress, offset, segment, route.is_beyond_ends(position)))

    def note_obstacle(self, object_id: str, route: RouteProgress,
                      position: Vec2) -> None:
        """정적 장애물 하나를 회피 구간의 중심으로 등록합니다."""
        if object_id not in self._obstacles:
            self._obstacles[object_id] = route.project_with_offset(position)[0]

    def note_ego_width(self, width_m: float) -> None:
        """ego 차 폭을 기록합니다 (처음 본 값). 차로 기준 정규화의 분모에 쓴다."""
        if self._ego_width_m is None and width_m > 0.0:
            self._ego_width_m = width_m

    def _in_avoidance(self, progress: float) -> bool:
        return any(abs(progress - s) <= AVOIDANCE_WINDOW_M
                   for s in self._obstacles.values())

    def _kept(self) -> list[_Sample]:
        return [s for s in self._samples
                if not s.beyond_ends and not self._in_avoidance(s.progress)]

    @property
    def excluded_samples(self) -> int:
        """회피 구간이라 뺀 표본 수."""
        return sum(1 for s in self._samples if self._in_avoidance(s.progress))

    @property
    def beyond_ends_samples(self) -> int:
        """투영이 경로 시작점 앞·끝점 뒤라 뺀 표본 수."""
        return sum(1 for s in self._samples if s.beyond_ends)

    @property
    def max_offset_m(self) -> float | None:
        """M-14 결과 값(m). 쓸 표본이 없으면 `None`."""
        offsets = [s.offset for s in self._kept()]
        return max(offsets) if offsets else None

    def departure_ratio(self, lanes: LaneAttributes | None) -> float | None:
        """M-14 점수에 쓰는 값 — 표본별 `수직 거리 / (차로 폭/2 + 차 폭/2)`
        의 최댓값. 1 이상이면 차체 전체가 차로 밖에 나간 적이 있다.

        `lanes` 는 경로와 짝이 맞는 점별 속성이다(호출부가 `matches()` 로
        고른다). 없으면 `FALLBACK_LANE_HALF_WIDTH_M` 을 쓴다. 차 폭을 모르면
        차로 폭 절반만으로 나눈다 — 더 엄격한 쪽이다.

        쓸 표본이 없으면 `None` 이다(`max_offset_m` 과 같은 결측 규칙).
        """
        kept = self._kept()
        if not kept:
            return None
        half_ego = (self._ego_width_m or 0.0) / 2.0
        worst = 0.0
        for s in kept:
            half_lane = (FALLBACK_LANE_HALF_WIDTH_M if lanes is None
                         else lanes.segment_half_width_m(s.segment))
            worst = max(worst, s.offset / (half_lane + half_ego))
        return worst
