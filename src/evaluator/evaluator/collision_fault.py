#!/usr/bin/env python3
"""
collision_fault.py — 충돌 유형 분류와 ego 과실 판정 [M-01·M-02·M-04]

[기준]  nuPlan devkit
        `no_ego_at_fault_collisions.py`(`_get_collision_type`) ·
        `idm/utils.py`(`is_track_stopped`·`is_agent_behind`)

[왜 필요한가]
  과실 판정이 없으면 **다른 차가 ego 를 친 충돌도** M-01·M-02 곱셈 항을 0 으로
  만들어 총점이 0 이 된다. nuPlan 은 과실 충돌만 감점한다. 이 모듈은 충돌
  한 건을 nuPlan 과 같은 순서로 분류하고 과실 여부를 돌려준다.

[분류 순서 — 처음 맞는 것이 유형이다]
  1. ego 속력 ≤ 0.05 m/s                    → ego 정지 충돌      · 무과실
  2. 상대 속력 ≤ 0.05 m/s, 또는 정적 상대     → 정지 상대 충돌   · 과실
     (정적 상대 = 지형 · GT 에 없는 상대 · GT `class_id='static'`(콘·박스) —
     `is_static_opponent`. nuPlan 도 Agent 가 아닌 물체는 항상 정지로 본다)
  3. 상대가 ego 후방(heading 대비 150° 초과)   → 후방 충돌          · 무과실
  4. ego 앞 범퍼 선분이 상대 박스와 닿음        → 정면 충돌          · 과실
  5. 그 밖                                     → 측면 충돌          · 아래

[측면 충돌 — ego 가 차로 두 개에 걸쳤을 때만 과실 · 2026-09-26]
  nuPlan(`classify_at_fault_collisions`)은 측면 충돌을 **ego 네 모서리가 같은
  (또는 이어진) 차로에 있지 않을 때만** 과실로 본다 — 차로 변경 중이거나
  주행 가능 영역 밖. PAVE 는 `global_path` 점별 차로 폭으로
  「걸침」 을 가린다(`ego_spans_lanes`):

  · 모서리마다 경로에 투영한 **부호 있는** 수직 거리 d 와 그 구간의 차로 폭
    w 로 차로 번호 round(d / w) 를 낸다(0 = 경로 차로, ±1 = 옆 차로). 네
    번호가 다르면 걸침 → 과실, 같으면 한 차로 안 → 무과실.
  · 옆 차로의 폭은 경로 차로와 같다고 본다 `[프로젝트 정의]` — 옆 차로 폭은
    받지 않는다.
  · 판단 불가 → **과실(종전과 같음)**: 차로 속성이 없거나(`route_attributes_absent`)
    · ego 가 GT 에 없거나 · 모서리가 교차로 구간에 있을 때.
    nuPlan 은 교차로 안에서 차선 연결부(lane connector)로 가리지만 PAVE 는
    그 정보가 없다.
  · 「주행 가능 영역 밖」 은 도로 경계 정보가 없어 가리지 못한다 — 도로 밖이라도
    네 모서리가 같은 번호면 무과실로 나온다.

[보행자 충돌 — 자차가 움직이면 방향과 상관없이 과실 · 2026-09-27]
  상대가 GT `class_id='pedestrian'` 이면 유형이 무엇이든 과실이다 — 단, 1번
  (ego 정지)은 그대로 무과실이다. 횡단 보행자는 원래 옆에서 들어오므로, 위
  측면 규칙(차로 걸침일 때만 과실)을 그대로 쓰면 자차가 한 차로 안에서 제동
  없이 보행자를 쳐도 옆면에 닿았다는 이유로 무과실이 된다(실측: 30 km/h
  무제동 충돌이 앞 범퍼보다 0.5 m 뒤 옆면 접촉으로 무과실 · 84 점). nuPlan 에
  없는 규칙이다 `[프로젝트 정의]`. 유형(`collision_type`)은 그대로 두고 과실
  여부만 바꾼다 — 이벤트의 유형 어휘는 바뀌지 않는다.
  **자전거는 가리지 못한다** — CARLA 자전거는 `vehicle.*` 블루프린트라 GT
  `class_id` 가 `'vehicle'` 이다(브릿지 `_actor_class_id`).

[nuPlan 과 다른 점]
  · 후방 판정 기준점이 nuPlan 은 ego 후축, 여기는 박스 중심이다 (GT 에 후축이
    없다 — `metrics._is_behind` 와 같은 사정).
  · **속도 미확정**(`velocity_known=False`) 은 nuPlan 에 없는 경우다. 그 속도는
    자리 채움 0 이라 정지로 읽으면 안 된다 — 미확정이면 1·2번 검사를 건너뛴다.
    ego 가 GT 에 없어 분류할 수 없는 충돌은 `UNKNOWN` · 과실로 둔다(과실
    판정 도입 전과 같은 결과).
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING

from evaluator.metrics import Box2D, TrackedObject, _is_behind, _overlaps, corners

if TYPE_CHECKING:
    from evaluator.route import RouteProgress
    from evaluator.safe_distance import LaneAttributes

__all__ = [
    'STATIC_CLASS_ID',
    'STOPPED_SPEED_MPS',
    'PEDESTRIAN_CLASS_ID',
    'CollisionType',
    'classify_collision',
    'ego_spans_lanes',
    'is_at_fault',
    'is_static_opponent',
]

#: 정적 장애물의 GT `class_id` [브릿지 `_actor_class_id`].
STATIC_CLASS_ID = 'static'

#: 보행자의 GT `class_id` [브릿지 `_actor_class_id`].
PEDESTRIAN_CLASS_ID = 'pedestrian'


def is_static_opponent(other_actor_id: int, in_gt: bool,
                       class_id: str | None) -> bool:
    """충돌 상대가 **정적 물체**인가 — M-01·M-02 게이트의 「정적 물체 충돌」.

    셋 중 하나면 정적이다 [2026-09-26 — 종전 규칙은 앞의 둘뿐이었다].

    · `other_actor_id == 0` — 지형(건물·벽). CARLA 충돌 센서의 `other_actor`
      가 None 이라 브릿지가 0 으로 채운다
    · GT objects 에 없는 상대 — 브릿지가 싣지 않는 물체
    · GT `class_id == 'static'` — 시나리오가 놓은 콘·박스. 브릿지가 9/22
      (`79d6b09`)부터 GT 에 싣고 9/26(`f40a02f`)부터 `static` 으로 표시한다.
      종전 규칙은 「GT 에 있으면 비정적」이라 콘 충돌을 **차량·보행자 충돌**로
      세어 게이트가 0.5 가 아니라 0.0 이 됐다
    """
    return (other_actor_id == 0 or not in_gt
            or class_id == STATIC_CLASS_ID)

#: 충돌 분류의 정지 속력(m/s) [nuPlan `_get_collision_type` ·
#: `is_track_stopped` 의 기본값 5e-02]. TTC 의 ego 정지 기준(5e-3,
#: `metrics._STOPPED_SPEED_MPS`)과 다른 값이다 — nuPlan 도 두 값을 따로 쓴다.
STOPPED_SPEED_MPS = 5e-2


class CollisionType(str, Enum):
    """충돌 유형. 값은 `/evaluation/events` 의 `collision_type` 에 그대로 실린다."""

    STOPPED_EGO = 'stopped_ego'
    STOPPED_TRACK = 'stopped_track'
    ACTIVE_REAR = 'active_rear'
    ACTIVE_FRONT = 'active_front'
    ACTIVE_LATERAL = 'active_lateral'
    UNKNOWN = 'unknown'


#: 언제나 과실인 유형. `UNKNOWN` 은 과실 판정 도입 전과 같은 결과를 내기
#: 위한 보수적 처리다. `ACTIVE_LATERAL` 은 차로 걸침에 따라 갈린다(머리말).
_AT_FAULT = frozenset({
    CollisionType.STOPPED_TRACK,
    CollisionType.ACTIVE_FRONT,
    CollisionType.UNKNOWN,
})


def classify_collision(ego: TrackedObject | None, ego_velocity_known: bool,
                       target: TrackedObject | None,
                       target_velocity_known: bool) -> CollisionType:
    """충돌 한 건의 유형.

    `target` 이 None 이면 GT objects 에 없는 상대(정적 물체·지형)다.
    `ego` 가 None 이면(충돌 직전 GT 에 ego 가 없었다) 분류할 수 없다.
    """
    if ego is None:
        return CollisionType.UNKNOWN
    if ego_velocity_known and ego.velocity.norm() <= STOPPED_SPEED_MPS:
        return CollisionType.STOPPED_EGO
    if target is None:
        return CollisionType.STOPPED_TRACK
    if target_velocity_known and target.velocity.norm() <= STOPPED_SPEED_MPS:
        return CollisionType.STOPPED_TRACK
    if _is_behind(ego.box, target.box):
        return CollisionType.ACTIVE_REAR
    front_left, front_right, _, _ = corners(ego.box)
    if _overlaps([front_left, front_right], corners(target.box)):
        return CollisionType.ACTIVE_FRONT
    return CollisionType.ACTIVE_LATERAL


def ego_spans_lanes(ego_box: Box2D, route: RouteProgress,
                    lanes: LaneAttributes) -> bool | None:
    """ego 가 차로 두 개 이상에 걸쳐 있는가. 가릴 수 없으면 `None`.

    모서리마다 차로 번호 round(d / w) 를 내서(머리말) 둘 이상이면 `True`.
    모서리 하나라도 교차로 구간에 있으면 `None` 이다.
    """
    bands = set()
    for corner in corners(ego_box):
        offset, segment = route.signed_offset(corner)
        if lanes.segment_is_junction(segment):
            return None
        width = lanes.lane_width_m[segment]
        bands.add(math.floor(offset / width + 0.5))
    return len(bands) > 1


def is_at_fault(collision_type: CollisionType,
                spans_lanes: bool | None = None,
                *, pedestrian: bool = False) -> bool:
    """ego 과실 충돌인가. 과실 충돌만 M-01·M-02 를 감점하고 M-04 를 0 으로 만든다.

    측면 충돌은 `spans_lanes`(`ego_spans_lanes()`)가 `False` 일 때만 무과실이다
    — `None`(판단 불가)은 종전대로 과실로 둔다.

    `pedestrian` 이 참이면(상대가 보행자) ego 정지 충돌만 무과실이고 나머지는
    유형과 상관없이 과실이다 [머리말 「보행자 충돌」].
    """
    if pedestrian:
        return collision_type is not CollisionType.STOPPED_EGO
    if collision_type is CollisionType.ACTIVE_LATERAL:
        return spans_lanes is not False
    return collision_type in _AT_FAULT
