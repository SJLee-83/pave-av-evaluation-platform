#!/usr/bin/env python3
"""
score_constants.py — 점수에 영향을 주는 **코드 상수**와 그 근거

[왜 있나 — 2026-09-26]
  명세는 snapshot 의 **모든 수치**가 `layer`·`source`·`validated` 를
  동반하라고 한다. `scoring_profile.yaml` 의 수치는 그 파일의 `provenance` 가
  맡지만, 지표 계산 모듈에 상수로 박힌 수치(SSD 반응시간 · 승차감 창 · M-14 회피
  구간 · TTC 예측 구간 등)는 그 파일 밖이라 snapshot 에 남지 않았다.

  상수를 프로파일로 옮기지 않고(계산 경로 무변경) **여기서 모듈의 상수를 직접
  import 해** 값과 근거를 함께 묶는다. 값이 계산에 쓰이는 바로 그 객체라서
  snapshot 에 적힌 값과 실제 계산이 어긋날 수 없다.

[fingerprint 에도 들어간다]
  `safety_score_engine.profile_fingerprint()` 가 프로파일 파일 바이트에 이
  상수들의 값·근거(layer·source·validated)를 더해 해시한다. 상수만 바꿔도
  fingerprint 가 바뀌어야 「같은 fingerprint = 같은 채점 기준」이
  성립하고, 근거만 바꿔도 바뀌어야 인수 조건 ②가 성립한다.

[여기 없는 것]
  점수에 들어가지 않는 지표(M-05 등)의 상수와, 단위 환산 계수(SSD 식의 0.278 ·
  254)는 넣지 않는다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from evaluator import collision_fault, dynamics, metrics, route_departure, safe_distance

__all__ = ['SCORE_CONSTANTS', 'ScoreConstant', 'constants_digest', 'constants_snapshot']

NUPLAN_DEVKIT = 'nuPlan devkit'


@dataclass(frozen=True)
class ScoreConstant:
    key: str
    value: float
    unit: str
    layer: str        # B · C · D
    source: str
    validated: bool = False


SCORE_CONSTANTS: tuple[ScoreConstant, ...] = (
    # M-03 차량 종렬 거리 (safe_distance.py)
    ScoreConstant('M-03.reaction_time_s', safe_distance.REACTION_TIME_S, 's', 'B',
                  'IRC:66-1976 인지·반응 시간(사람 운전자) — AV 적용 미검증'),
    ScoreConstant('M-03.friction', safe_distance.FRICTION, '-', 'B',
                  'IRC:66-1976 노면 마찰계수(0.35~0.4 의 보수값) — AV 적용 미검증'),
    ScoreConstant('M-03.fallback_lane_half_width_m', safe_distance.FALLBACK_LANE_HALF_WIDTH_M,
                  'm', 'D', '팀 결정 — 차로 속성 부재 시 표준 차로 폭 3.5 m 의 절반'),
    ScoreConstant('M-03.junction_heading_tolerance_deg',
                  safe_distance.JUNCTION_HEADING_TOLERANCE_DEG, 'deg', 'C',
                  '2026-12-03 PAVE 녹화 22회(Town04·Town02) — CARLA 지도 차로 정답 대비 '
                  '교차로 앞차 선택, 허용각 15°~60° 결과 동일'),
    # M-04 최저 TTC (metrics.py)
    ScoreConstant('M-04.horizon_s', metrics.TTC_HORIZON_S, 's', 'B',
                  f'{NUPLAN_DEVKIT} time_to_collision_within_bound.py'),
    ScoreConstant('M-04.step_s', metrics.TTC_STEP_S, 's', 'B',
                  f'{NUPLAN_DEVKIT} time_to_collision_within_bound.py'),
    ScoreConstant('M-04.ego_stopped_speed_mps', metrics._STOPPED_SPEED_MPS, 'm/s', 'B',
                  f'{NUPLAN_DEVKIT} stopped_speed_threshold'),
    ScoreConstant('M-04.ahead_angle_deg', math.degrees(metrics._AHEAD_ANGLE_RAD), 'deg', 'B',
                  f'{NUPLAN_DEVKIT} idm/utils.py is_agent_ahead'),
    ScoreConstant('M-04.behind_angle_deg', math.degrees(metrics._BEHIND_ANGLE_RAD), 'deg', 'B',
                  f'{NUPLAN_DEVKIT} idm/utils.py is_agent_behind'),
    # 승차감 (dynamics.py)
    ScoreConstant('comfort.accel_smooth_window_s', dynamics.ACCEL_SMOOTH_WINDOW_S, 's', 'B',
                  f'{NUPLAN_DEVKIT} extract_ego_acceleration 창 8 표본 @10 Hz 의 시간 폭'),
    ScoreConstant('comfort.jerk_deriv_window_s', dynamics.JERK_DERIV_WINDOW_S, 's', 'B',
                  f'{NUPLAN_DEVKIT} extract_ego_jerk 창 15 표본 @10 Hz 의 시간 폭'),
    ScoreConstant('comfort.yaw_deriv_window_s', dynamics.YAW_DERIV_WINDOW_S, 's', 'B',
                  f'{NUPLAN_DEVKIT} approximate_derivatives 기본 창 5 표본 @10 Hz 의 시간 폭'),
    ScoreConstant('comfort.savgol_poly_order', dynamics.SAVGOL_POLY_ORDER, '-', 'B',
                  f'{NUPLAN_DEVKIT} poly_order=2'),
    ScoreConstant('comfort.yaw_accel_poly_order', dynamics.YAW_ACCEL_POLY_ORDER, '-', 'B',
                  f'{NUPLAN_DEVKIT} ego_yaw_acceleration poly_order=3'),
    ScoreConstant('comfort.segment_s', dynamics.COMFORT_SEGMENT_S, 's', 'B',
                  'Bench2Drive (NeurIPS 2024 D&B) Segment Smoothness 20 timestep @20 Hz'),
    # M-14 노선이탈 (route_departure.py)
    ScoreConstant('M-14.avoidance_window_m', route_departure.AVOIDANCE_WINDOW_M, 'm', 'B',
                  'CARLA Leaderboard 2.1 scenario_runner route_obstacles.py '
                  '_trigger_distance·_end_distance'),
    # M-01·M-02 게이트 과실 판정 (collision_fault.py)
    ScoreConstant('gate.stopped_speed_mps', collision_fault.STOPPED_SPEED_MPS, 'm/s', 'B',
                  f'{NUPLAN_DEVKIT} no_ego_at_fault_collisions.py _get_collision_type'),
)


def constants_snapshot() -> dict[str, dict[str, Any]]:
    """snapshot 의 `constants` 섹션 — 키마다 value·unit·layer·source·validated."""
    return {c.key: {'value': c.value, 'unit': c.unit, 'layer': c.layer,
                    'source': c.source, 'validated': c.validated}
            for c in SCORE_CONSTANTS}


def constants_digest() -> bytes:
    """fingerprint 에 섞을 바이트 — snapshot 의 `constants` 섹션 **전체**.

    값뿐 아니라 unit·layer·source·validated 도 넣는다 [「세
    필드도 내용이므로 `layer` 나 `source` 가 바뀌면 fingerprint 가 바뀐다」, 인수
    조건 ②]. 종전(2026-09-26)에는 값만 해시해 근거만 바꾼 두 Run 이 같은
    fingerprint 를 가졌다.
    """
    payload = constants_snapshot()
    return json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
