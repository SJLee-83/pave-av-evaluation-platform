#!/usr/bin/env python3
"""
metrics.py — M-03 최소 이격 · M-04 최저 TTC 의 **유일한** 계산 지점

[설계 원칙]
  이 모듈은 `rclpy` 도 `vision_msgs` 도 import 하지 않습니다.
  ROS 메시지가 아니라 **평범한 float 를 담은 자료형을 받고 float 를 돌려줍니다.**

  이유 1: 채점자가 피시험체 코드를 재사용하면 채점이 아닙니다. 판단제어도
  TTC 를 쓰지만 평가는 별도로 구현합니다.

  이유 2: TTC 는 부호나 단위가 틀려도 **예외가 나지 않습니다.** 조금 큰 숫자가
  나올 뿐입니다. CARLA 도 ROS 도 없이 pytest 로 못 박아 두는 것이 유일한
  방어선입니다. test_metrics.py 가 그 역할을 합니다.

  evaluator_node.py 가 Detection3DArray -> TrackedObject 추출을 담당하고,
  이 모듈은 순수 계산만 담당합니다.

  M-03 최소 이격  min over ticks of dist(ego bbox, target bbox) 최근접점
                  ego bbox 원천 = /carla/ground_truth/objects 의 ego 엔트리
                  평가는 ego actor id 를 대상 목록에서 **제외**한다
  M-04 최저 TTC   매 tick nuPlan 방식 — ego·대상 박스를 등속 이동시켜 처음 겹치는
                  시각(예측 구간 3 s, 간격 0.1 s). 겹침이 없으면 무효,
                  전 tick 무효면 null + ttc_valid=false (time_to_collision 참조).
                  이미 맞닿은 tick 은 재지 않고, ego 과실 충돌이면 0.0 으로
                  확정한다 (record_at_fault_collision · collision_fault.py)

  기하 원시함수(`corners`·`polygon_gap`·`point_polygon_gap`)는 이 모듈이
  단일 원천입니다. M-13 의 점유 판정(`pet.py`)도 여기서 가져다 씁니다 —
  거리 계산이 두 벌이 되면 같은 장면에서 두 지표가 다른 답을 냅니다.

[ego 를 빼는 것이 왜 중요한가]
  ego 는 GT 목록에 **포함되어** 옵니다. ego 치수(bbox)를 얻을
  다른 경로가 없기 때문입니다 — 상태 토픽에는 bbox 필드가 없습니다.
  대상 목록에 ego 를 남기면 ego-ego 거리 0 이 최소 이격이 되어
  **모든 실행이 near-miss 로 채점됩니다.** 예외는 나지 않습니다.
  split_ego() 를 거치지 않고 GT 목록을 그대로 넘기지 마세요.

[명세가 정하지 않은 것 — 팀 확인 대상]
  1. M-03 을 2D 로 재는지 3D 로 재는지. 지면 투영 2D 를 씁니다 (Box2D 참조).
  2. M-04 의 박스 이동 방식(yaw 고정·속도 벡터 등속)과 대상 위치 필터 유무
     (time_to_collision 참조).

  3번(ego id 의 원천)이 여기 있었습니다. **ego 예약 라벨**이
  정했으므로 더는 공백이 아닙니다 (split_ego 참조).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    'Vec2',
    'Box2D',
    'TrackedObject',
    'yaw_from_quaternion',
    'corners',
    'polygon_gap',
    'point_in_convex_polygon',
    'point_polygon_gap',
    'gap',
    'time_to_collision',
    'split_ego',
    'ProximityAggregator',
]


# ============================================================== 자료형

@dataclass(frozen=True)
class Vec2:
    """지면 투영 2차원 벡터. 좌표계는 map frame."""

    x: float
    y: float

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y

    def norm(self) -> float:
        return math.hypot(self.x, self.y)


@dataclass(frozen=True)
class Box2D:
    """지면에 투영한 방향 있는 바운딩 박스.

    length 는 차체 전방(x), width 는 측방(y) 입니다. BoundingBox3D.size 의
    x·y 성분과 같습니다. 높이(z)는 쓰지 않습니다.

    [합리적 가정] M-03 은 "dist(ego bbox, target bbox) 최근접점"
    이라고만 하고 2D 인지 3D 인지 정하지 않습니다. 지면 투영 2D 를 씁니다.
    3D 로 재면 전고 1.4 m 차량과 1.8 m 보행자 사이에 수직 성분이 섞여
    이격이 실제보다 크게 나오고, SSM 계열 지표의 통상 정의(지면 평면)와도
    어긋납니다.
    """

    center: Vec2
    yaw: float
    length: float
    width: float


@dataclass(frozen=True)
class TrackedObject:
    """GT 목록의 한 항목. object_id 는 Detection3D.id 를 그대로 옮긴 값.

    `class_id` 는 브릿지가 `Detection3D.results[0].hypothesis.class_id` 로
    이미 발행하는 값('vehicle'·'pedestrian'·'static')을 그대로 옮긴 것입니다
    [M-03·M-04를 차량으로 한정하기 위해 신설]. 기본값 `''`은 이
    필드가 아직 안 채워진 자리(테스트 등)를 나타내며, 어떤 실제 GT 항목도
    이 값을 갖지 않습니다.
    """

    object_id: str
    box: Box2D
    velocity: Vec2
    class_id: str = ''


# ============================================================== 변환

def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """쿼터니언에서 z축 회전각(rad)만 뽑습니다. 결과 범위는 (-pi, pi]."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def corners(box: Box2D) -> tuple[Vec2, Vec2, Vec2, Vec2]:
    """박스의 네 꼭짓점을 map frame 좌표로 돌려줍니다."""
    half_l = box.length / 2.0
    half_w = box.width / 2.0
    cos_y = math.cos(box.yaw)
    sin_y = math.sin(box.yaw)
    offsets = ((half_l, half_w), (half_l, -half_w),
               (-half_l, -half_w), (-half_l, half_w))
    points = [
        Vec2(box.center.x + dx * cos_y - dy * sin_y,
             box.center.y + dx * sin_y + dy * cos_y)
        for dx, dy in offsets
    ]
    return points[0], points[1], points[2], points[3]


# ============================================================== 기하

def _project(polygon: Sequence[Vec2], axis: Vec2) -> tuple[float, float]:
    values = [p.dot(axis) for p in polygon]
    return min(values), max(values)


def _overlaps(a: Sequence[Vec2], b: Sequence[Vec2]) -> bool:
    """분리축 정리(SAT). 맞닿은 경우는 겹친 것으로 봅니다 (이격 0)."""
    for polygon in (a, b):
        count = len(polygon)
        for i in range(count):
            head = polygon[i]
            tail = polygon[(i + 1) % count]
            axis = Vec2(-(tail.y - head.y), tail.x - head.x)
            a_min, a_max = _project(a, axis)
            b_min, b_max = _project(b, axis)
            if a_max < b_min or b_max < a_min:
                return False
    return True


def _point_to_segment(point: Vec2, head: Vec2, tail: Vec2) -> float:
    segment = tail - head
    denominator = segment.dot(segment)
    if denominator == 0.0:
        return (point - head).norm()
    t = (point - head).dot(segment) / denominator
    t = max(0.0, min(1.0, t))
    foot = Vec2(head.x + segment.x * t, head.y + segment.y * t)
    return (point - foot).norm()


def polygon_gap(a: Sequence[Vec2], b: Sequence[Vec2]) -> float:
    """볼록 다각형 두 개의 최근접점 거리. 겹치거나 맞닿으면 0.0.

    떨어져 있는 볼록 다각형 사이의 최단 거리는 반드시 한쪽 꼭짓점과 다른 쪽
    변 위에서 나옵니다. 그래서 꼭짓점 x 변 조합만 훑으면 정확한 값이 나옵니다.
    """
    if _overlaps(a, b):
        return 0.0
    shortest = math.inf
    for source, target in ((a, b), (b, a)):
        count = len(target)
        for point in source:
            for i in range(count):
                distance = _point_to_segment(
                    point, target[i], target[(i + 1) % count])
                if distance < shortest:
                    shortest = distance
    return shortest


def point_in_convex_polygon(point: Vec2, polygon: Sequence[Vec2]) -> bool:
    """볼록 다각형의 내부·경계에 점이 있는가.

    각 변에 대한 외적의 부호가 **한 방향으로만** 나오면 내부입니다. 경계 위의
    점은 그 변에서 외적이 0 이라 부호가 섞이지 않으므로 내부로 봅니다 —
    `polygon_gap` 이 "맞닿은 경우는 겹친 것" 으로 정한 것과 같은 규약입니다.

    꼭짓점 순서(시계·반시계)에 의존하지 않습니다. `corners()` 의 순서가 바뀌어도
    답이 같아야 하는데, 한쪽 부호만 검사하면 순서가 뒤집힌 순간 **모든 점이
    바깥으로** 판정되고 예외는 나지 않습니다.
    """
    positive = False
    negative = False
    count = len(polygon)
    for i in range(count):
        head = polygon[i]
        tail = polygon[(i + 1) % count]
        edge = tail - head
        cross = edge.x * (point.y - head.y) - edge.y * (point.x - head.x)
        if cross > 0.0:
            positive = True
        elif cross < 0.0:
            negative = True
    return not (positive and negative)


def point_polygon_gap(point: Vec2, polygon: Sequence[Vec2]) -> float:
    """점과 볼록 다각형의 최근접 거리(m). 내부·경계면 0.0.

    `polygon_gap` 의 점 버전입니다. M-13 의 점유 판정이 "bbox 와 원 영역의
    교차" 인데, 원과 다각형이 교차하는 조건은 **원 중심에서
    다각형까지의 거리 <= 반지름** 입니다 — 원을 다각형으로 근사하면 반지름이
    조용히 줄어듭니다.
    """
    if point_in_convex_polygon(point, polygon):
        return 0.0
    count = len(polygon)
    shortest = math.inf
    for i in range(count):
        distance = _point_to_segment(point, polygon[i], polygon[(i + 1) % count])
        if distance < shortest:
            shortest = distance
    return shortest


def gap(ego: Box2D, target: Box2D) -> float:
    """M-03 의 tick 값. 두 박스 최근접점 사이 거리(m)."""
    return polygon_gap(corners(ego), corners(target))


# ============================================================== TTC (nuPlan 방식)

#: 예측 구간(s)과 시간 간격(s) [nuPlan devkit]. 값·근거는 snapshot 의
#: `constants` 로 남고 fingerprint 에 들어간다 [score_constants.py].
TTC_HORIZON_S = 3.0
TTC_STEP_S = 0.1

#: 상대속도가 이 값 이하면 두 박스가 함께 움직이는 것으로 본다.
_RELATIVE_SPEED_EPS = 1e-9

#: ego 속력(m/s)이 이 값 이하면 정지로 보고 TTC 를 재지 않는다 [nuPlan
#: `stopped_speed_threshold` 와 같은 값].
_STOPPED_SPEED_MPS = 5e-3

#: ego heading 대비 이 각을 넘는 대상은 후방으로 보고 TTC 에서 뺀다 [nuPlan
#: `is_agent_behind` 의 `angle_tolerance` 150°].
_BEHIND_ANGLE_RAD = math.radians(150.0)


def _is_behind(ego: Box2D, target: Box2D) -> bool:
    """대상이 ego 후방인가 — ego 중심에서 대상 중심으로 향하는 벡터가 ego
    heading 과 이루는 각이 150° 를 넘으면 후방입니다 [nuPlan `is_agent_behind`].

    nuPlan 은 기준점이 후축이고 여기서는 박스 중심입니다 (GT 에 후축이 없습니다).
    두 중심이 일치하면 방향이 정의되지 않으므로 후방이 아닌 것으로 봅니다.
    """
    offset = target.center - ego.center
    distance = offset.norm()
    if distance == 0.0:
        return False
    cos_angle = (offset.x * math.cos(ego.yaw)
                 + offset.y * math.sin(ego.yaw)) / distance
    return math.acos(max(-1.0, min(1.0, cos_angle))) > _BEHIND_ANGLE_RAD


#: ego heading 대비 이 각 미만이면 전방 대상 [nuPlan `is_agent_ahead` 의
#: `angle_tolerance` 30°].
_AHEAD_ANGLE_RAD = math.radians(30.0)


def _relative_angle(ego: Box2D, target: Box2D) -> float | None:
    """ego heading 과 (ego 중심 → 대상 중심) 벡터가 이루는 각(rad). 두 중심이
    일치하면 None."""
    offset = target.center - ego.center
    distance = offset.norm()
    if distance == 0.0:
        return None
    cos_angle = (offset.x * math.cos(ego.yaw)
                 + offset.y * math.sin(ego.yaw)) / distance
    return math.acos(max(-1.0, min(1.0, cos_angle)))


def _is_ahead(ego: Box2D, target: Box2D) -> bool:
    """대상이 ego 전방(30° 미만)인가 [nuPlan `is_agent_ahead`]. 기준점은
    `_is_behind` 와 같이 박스 중심이다."""
    angle = _relative_angle(ego, target)
    return angle is not None and angle < _AHEAD_ANGLE_RAD


def time_to_collision(ego: Box2D, ego_velocity: Vec2,
                      target: Box2D, target_velocity: Vec2,
                      *, lateral_targets: bool = True,
                      horizon_s: float = TTC_HORIZON_S,
                      step_s: float = TTC_STEP_S) -> float | None:
    """M-04 의 tick 값(s). `horizon_s` 안에 박스가 겹치지 않으면 None (무효 tick).

    [nuPlan 방식 — `time_to_collision_within_bound.py`]
      ego·대상 박스를 각자의 현재 속도로 등속 직진시키며 `step_s` 간격으로
      겹침(SAT)을 검사하고, **처음 겹치는 시각**을 TTC 로 삼습니다. 시선 방향 접근
      속도로 `gap / closing` 을 나누던 종전 식과 달리 박스 형상과 진행 방향이
      반영돼, 경로가 교차하는 상황도 겹침이 생기면 잡힙니다.

    [구현상 선택 — 명세가 정하지 않은 것]
      1. 박스의 방향(yaw)은 예측 구간 내내 현재 값으로 고정합니다. 속도 벡터만
         등속으로 이동시킵니다.
      2. 두 박스가 같은 방향으로 각자 평행이동하므로 겹침 여부는 "대상을 고정하고
         ego 를 상대속도만큼 이동"한 것과 같습니다. 그렇게 계산합니다.
      3. 대상 선택은 nuPlan `extract_tracks_info_excluding_collided_tracks` 와
         같습니다 — 전방(ego heading 대비 30° 미만)은 언제나 보고, 그 밖의 대상
         (측면)은 `lateral_targets` 가 참일 때만 봅니다. 후방(150° 초과)은 언제나
         뺍니다. `lateral_targets` 는 호출부가 「ego 가 교차로 안이거나 차로 두 개에
         걸침」 으로 정합니다 [2026-09-26 · `evaluator_node._lateral_targets_allowed`].
         기본값 True 는 차로 정보가 없을 때의 종전 동작(측면 항상 포함)입니다.
      4. t=0 에 이미 겹쳐 있으면(접촉) None 입니다. 접촉은 충돌 이벤트가 과실
         판정을 거쳐 처리합니다 — **과실 충돌이면** 집계기가 M-04 를 0.0 으로
         확정하고(`ProximityAggregator.record_at_fault_collision`), 충돌한 대상은
         이후 tick 에서 빠집니다 [collision_fault.py · nuPlan 과 같은 처리].
         [2026-09-25 변경] 종전에는 여기서 0.0 을 줬는데, 그러면 **다른 차가
         ego 를 친 무과실 접촉**도 M-04 를 0 으로 만든다. GT 박스 겹침만으로는
         과실을 가릴 수 없고 충돌 이벤트와 GT 는 서로 다른 스트림이라 순서가
         보장되지 않으므로, 접촉 tick 의 판정을 충돌 이벤트 쪽으로 넘겼다.
      5. ego 속력이 `_STOPPED_SPEED_MPS`(5e-3 m/s) 이하이면 None 입니다 — 정지한
         ego 는 접근의 원인이 ego 의 주행이 아니므로 TTC 를 재지 않습니다
         [nuPlan `stopped_speed_threshold`].

    상대속도가 0 이면 None 입니다. 호출부는 속도가 미확정인 대상을 ego 와 같은
    속도로 넘겨 이 경로로 무효 처리합니다 [`evaluator_node._aggregator_targets`].
    """
    if ego_velocity.norm() <= _STOPPED_SPEED_MPS:
        return None
    if _is_behind(ego, target):
        return None
    if not lateral_targets and not _is_ahead(ego, target):
        return None

    relative = ego_velocity - target_velocity
    relative_speed = relative.norm()
    if relative_speed <= _RELATIVE_SPEED_EPS:
        return None

    # 원 근사로 먼 대상을 먼저 거른다. 반지름 합 + 예측 구간 내 상대 이동거리보다
    # 멀면 어느 시각에도 겹칠 수 없다 — 정확한 배제이고 근사가 아니다.
    reach = (math.hypot(ego.length, ego.width) / 2.0
             + math.hypot(target.length, target.width) / 2.0
             + relative_speed * horizon_s)
    if (target.center - ego.center).norm() > reach:
        return None

    ego_corners = corners(ego)
    target_corners = corners(target)
    if _overlaps(ego_corners, target_corners):
        return None  # 접촉 — 충돌 이벤트가 과실 판정을 거쳐 처리한다 (4번)
    for k in range(1, round(horizon_s / step_s) + 1):
        t = k * step_s
        shifted = [Vec2(p.x + relative.x * t, p.y + relative.y * t)
                   for p in ego_corners]
        if _overlaps(shifted, target_corners):
            return t
    return None


# ============================================================== ego 분리

def split_ego(objects: Iterable[TrackedObject],
              ego_id: str) -> tuple[TrackedObject | None, list[TrackedObject]]:
    """GT 목록을 (ego, 대상들) 로 가릅니다.

    ego_id 와 일치하는 항목은 **어떤 경우에도** 대상 목록에 남지 않습니다.
    중복으로 들어와도 전부 걸러냅니다.

    ego 가 목록에 없으면 첫 값이 None 입니다. 호출부는 그 tick 을 건너뜁니다.
    예외를 던지지 않는 이유는 디스커버리 직후 한두 tick 이 비는 것이
    정상이기 때문입니다.

    [ego_id 의 원천 — 예약 라벨이 정했습니다]
    `/carla/ground_truth/objects` 의 `Detection3D.id` 는 ego 가 아닌 액터에는
    CARLA actor id 를 문자열로 적은 값(`str(actor.id)`)이고 **ego 에는 예약 라벨
    `"ego"`** 입니다. actor id 는 정수라 문자열로 적어도 그 라벨과 충돌하지
    않으며, 값을 채우는 주체는 GT 를 발행하는 브릿지 한 곳입니다.

    그래서 호출부는 상수 하나를 넘깁니다 — 평가 노드가 ego 의 actor id 를 알아야
    할 이유가 없어졌고, 그 때문에 있던 `vehicle_info` 구독도 걷혔습니다.
    인자로 받는 형태는 그대로 둡니다: 라벨을 이 모듈에 하드코딩하면 ego 라벨 규약이 다른 두 곳에 적히게 됩니다.

    **ego 를 구간 내내 한 번도 가르지 못한 Run** 을 어떻게 다루는지는
    정해진 규칙이 있습니다 — 「정상 지연」(그 tick 만 건너뛴다)과 「영구 부재」
    (상태 C · `evaluator_input_incomplete`)를 가르는 것은 **호출부의 책임**이고,
    이 함수는 한 스냅숏의 사실만 돌려줍니다.
    """
    ego: TrackedObject | None = None
    targets: list[TrackedObject] = []
    for item in objects:
        if item.object_id == ego_id:
            if ego is None:
                ego = item
            continue
        targets.append(item)
    return ego, targets


# ============================================================== 스트리밍 집계

class ProximityAggregator:
    """M-03·M-04 를 tick 마다 갱신하고 종료 시 확정합니다.

    전 프레임을 들고 있지 않습니다. 20 Hz x 수 분이면 프레임 수가 수천이고, 그것을 전부
    메모리에 쌓을 이유가 없습니다. 프레임별 값이 필요하면 frames.jsonl
    (FR-DAT-006) 이 담당합니다.

    한 tick 에 대상이 여럿이면 그 tick 값은 대상들 중 최솟값입니다.
    최소 이격과 최저 TTC 가 서로 다른 대상에서 나올 수 있는데, 둘은 별개
    지표이므로 정상입니다.
    """

    def __init__(self) -> None:
        self._min_gap: float | None = None
        self._min_ttc: float | None = None
        self._ticks = 0
        self._ticks_with_target = 0
        self._ticks_with_valid_ttc = 0
        self._at_fault_collision = False

    def update(self, ego: Box2D, ego_velocity: Vec2,
               targets: Sequence[tuple[Box2D, Vec2]],
               *, lateral_targets: bool = True) -> None:
        """한 tick 을 반영합니다. targets 는 split_ego 를 거친 것이어야 합니다.
        `lateral_targets` 는 `time_to_collision()` 3번 — M-04 에만 쓰고 M-03
        최소 이격에는 쓰지 않습니다."""
        self._ticks += 1
        if not targets:
            # M-03 결측 규칙: 대상 부재 tick 은 집계에서 제외합니다.
            return
        self._ticks_with_target += 1
        tick_has_valid_ttc = False
        for target_box, target_velocity in targets:
            distance = gap(ego, target_box)
            if self._min_gap is None or distance < self._min_gap:
                self._min_gap = distance
            ttc = time_to_collision(
                ego, ego_velocity, target_box, target_velocity,
                lateral_targets=lateral_targets)
            if ttc is None:
                continue
            tick_has_valid_ttc = True
            if self._min_ttc is None or ttc < self._min_ttc:
                self._min_ttc = ttc
        if tick_has_valid_ttc:
            self._ticks_with_valid_ttc += 1

    def record_at_fault_collision(self) -> None:
        """ego 과실 충돌이 있었다 — M-04 를 0.0 으로 확정합니다 [nuPlan: 과실
        충돌 시각의 TTC 는 0]. 접촉 tick 의 TTC 는 `time_to_collision()` 이
        내지 않으므로(그 4번) 과실 충돌의 0.0 은 이 경로로만 들어옵니다.
        """
        self._min_ttc = 0.0
        self._at_fault_collision = True

    @property
    def min_gap_m(self) -> float | None:
        """M-03. 대상이 한 번도 없었으면 None."""
        return self._min_gap

    @property
    def min_ttc_s(self) -> float | None:
        """M-04. 유효 tick 이 하나도 없었으면 None."""
        return self._min_ttc

    @property
    def ttc_valid(self) -> bool:
        """result.json 의 metrics.ttc_valid. 과실 충돌로 0.0 이
        확정됐으면 유효한 tick 이 없어도 참입니다."""
        return self._ticks_with_valid_ttc > 0 or self._at_fault_collision

    @property
    def ticks(self) -> int:
        return self._ticks

    @property
    def ticks_with_target(self) -> int:
        return self._ticks_with_target

    @property
    def ticks_with_valid_ttc(self) -> int:
        return self._ticks_with_valid_ttc
