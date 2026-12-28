#!/usr/bin/env python3
"""
dynamics.py — M-05 정지 거리 · M-06 최대 감속도 · M-07 최대 저크

아래는 정해진 기준을 옮긴 것이고 수치를 새로 만들지 않습니다.

  M-05 정지 거리   **에피소드 내 최초** 제동 개시 tick 의 ego 위치 -> **그 뒤 최초**
                   v<0.1 도달 위치의 경로 거리 [프로젝트 정의: 표준 정의 아님]
                   m · 단일 · >=0 · 미정지·제동 없음 = **null**(0 으로 채우지 않는다)
  M-06 최대 감속도 종방향 가속 a(t)의 최소값 절대치. a는 v 중앙차분을
                   Savitzky-Golay 평활(2차, 0.7 s 창)한 값 [nuPlan devkit]
                   m/s^2 · max · 0~12
  M-07 최대 저크   평활한 종방향 a 를 Savitzky-Golay 미분(2차, 1.4 s 창)한
                   값의 최대 절대값 [nuPlan devkit]
                   m/s^3 · max · 0~50

[nuPlan 을 따르는 부분 — 2026-09-26]
  nuPlan devkit(`state_extractors.py` 의 `extract_ego_acceleration`·
  `extract_ego_jerk`)은 가속도를 `savgol_filter(창 8, 2차)` 로 평활하고, 저크는
  그 평활한 가속도를 `savgol_filter(창 15, 2차, 1계 미분)` 로 냅니다. 창은
  **표본 개수**이고 nuPlan 은 10 Hz(DB 20 Hz · `subsample_ratio` 0.5)입니다.
  창 8 은 7 간격 = 0.7 s, 창 15 는 14 간격 = 1.4 s 를 덮습니다. PAVE 는
  20 Hz(`fixed_delta_seconds` 0.05)라 표본 개수를 그대로 쓰면 덮는 시간이
  절반이 되므로 **시간**을 맞춥니다 — 20 Hz 에서 15 개·29 개입니다
  (`ACCEL_SMOOTH_WINDOW_S`·`JERK_DERIV_WINDOW_S`).

  nuPlan 과 다른 점: nuPlan 의 가속도는 시뮬레이터 차량 상태의 값이고, 여기는
  GT 위치에서 만든 속도의 중앙차분입니다(CARLA 가속도도 서버에서 속도의 한
  tick 차분이라 성격은 같습니다). 기준점도 nuPlan 은 후축, 여기는 박스 중심입니다.

  판정(임계 비교)은 여전히 이 모듈 밖입니다 — `safety_score_engine.py`.

[Safety Score 의 승차감 항목 `comfort` — 2026-09-26]
  Score 는 M-06·M-07 을 개별로 넣지 않고 **승차감 항목 하나**로 넣습니다.
  nuPlan `ego_is_comfortable` 의 6 판정(종방향 가속 · 횡가속 · 요레이트 ·
  요가속 · 종방향 저크 · 가속도 크기 저크)을 Bench2Drive(NeurIPS 2024 D&B,
  p.7~8)처럼 **1 초 구간**마다 매기고 합격 구간 비율을 씁니다. 이 모듈은
  구간마다 여섯 값의 **최악값**(`ComfortSegment`)만 내고, 임계 비교와 비율은
  Score 쪽이 합니다. 여섯 값은 결과 키로 나가지 않습니다 — M-06·M-07 의
  결과 키(`max_decel_ms2`·`max_jerk_ms3`)는 그대로입니다.

  구간 규칙 [프로젝트 정의 — D]: 연속 구간(`_runs`) 전체를 먼저 평활·미분한
  뒤 앞에서부터 `COMFORT_SEGMENT_S`(1 s = 20 Hz 에서 20 표본)씩 자르고, 끝에
  남는 짧은 조각은 버립니다. Bench2Drive 코드는 구간을 먼저 자르고 그 안에서
  평활하지만, 그러면 모든 구간 경계가 평활 창의 가장자리가 됩니다.

[판정 기준을 만들지 않습니다]
  M-06·M-07 의 「판정 기준」 칸은 *"문헌 구간 매핑은 Score 산식 소관"* 이고
  근거 계층이 **`B-lit` 단독**입니다. 그래서 이 모듈에는 **임계가 없습니다** —
  0~12 · 0~50 은 「유효 범위」이고 판정선이 아니므로 여기서 clip 하거나
  넘었다고 표시하지 않습니다. 값을 그대로 냅니다.

[★ 속도 미확정을 0 으로 읽으면 거짓 감속도·저크가 나옵니다 — 이 모듈의 존재 이유]
  ego 속도는 GT 스냅숏의 중심 차분입니다 [gt_extract.py]. 첫 관측·같은 stamp·
  시각 역행에서는 **미확정**이고 그 자리의 `Vec2(0, 0)` 은 자리 채움입니다.
  그 0 을 실측으로 읽으면

    · 자리 채움 0 **뒤에 실제 속도**가 오면서 한 tick 만에 8 m/s 가 붙은 것처럼
      보여 **거짓 가속도**가, 그것을 미분해 **거짓 저크**가 나옵니다
    · M-05 의 `v<0.1` 이 그 tick 에서 성립해 **정지하지 않았는데 정지 거리**가 납니다

  둘 다 **예외가 나지 않고 값이 유효 범위 안**입니다. 그래서 이 모듈은 표본마다
  `velocity_known` 을 함께 받고, **미확정 표본을 구간 경계로** 씁니다 (`_runs`).
  호출부는 `TrackedSnapshot.velocity_unknown`(= frames.jsonl 의
  `extras.velocity_unknown`)을 그대로 넘깁니다.

[왜 표본을 쌓는가 — `ProximityAggregator` 와 다른 판단]
  `ProximityAggregator` 는 최소/최대만 들고 있습니다. 그쪽은 tick 당
  대상 수만큼 값이 생기지만, 여기는 **tick 당 ego 하나**이고 가속도·저크가
  창 단위 평활·미분이라 앞뒤 표본이 함께 필요합니다. 20 Hz x 60 s = 1,200
  표본이며 표본 하나가 float 일곱 개입니다. 프레임 본문은 쌓지 않습니다.

[중앙차분의 유효 조건]
  a[i] = (v[i+1] - v[i-1]) / (t[i+1] - t[i-1]) 이므로 **앞뒤 표본이 둘 다** 있어야
  합니다. 그래서 구간의 양 끝 tick 에는 a 가 없습니다 — 전진 차분으로 메우지
  않습니다. 두 연산자를 섞으면 구간 끝에서만 다른 정의의 값이 나오고 그것이
  최댓값이 되는 일이 생깁니다.

[tick 을 함께 받는 이유]
  표본 사이가 **연속한 tick 인지**를 시각 차이로 판정하면 허용 오차 상수가
  하나 생깁니다. tick 그리드는 호출부가 이미 들고 있으므로(`tick_sim_times`)
  그 색인을 받아 `tick[i+1] == tick[i] + 1` 로 판정합니다 — 상수가 없습니다.
  ego 를 GT 목록에서 못 찾은 tick 은 표본이 아예 없으므로 그 자리가 구멍으로
  드러납니다.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from evaluator.metrics import Vec2

__all__ = [
    'STOP_SPEED_MS',
    'ACCEL_SMOOTH_WINDOW_S',
    'JERK_DERIV_WINDOW_S',
    'SAVGOL_POLY_ORDER',
    'YAW_DERIV_WINDOW_S',
    'YAW_ACCEL_POLY_ORDER',
    'COMFORT_SEGMENT_S',
    'EgoSample',
    'ComfortSegment',
    'savitzky_golay',
    'window_samples',
    'central_difference',
    'DynamicsAggregator',
]


# ============================================================== 상수

#: M-05 의 「v<0.1 도달」. 정지 판정선이며 이 모듈 밖에서
#: 쓰이지 않습니다. 임계를 새로 만든 것이 아니라 정해진 기준의 숫자입니다.
STOP_SPEED_MS = 0.1

#: 가속도 평활 창의 **시간 폭**(s). nuPlan `extract_ego_acceleration` 의 창 8
#: 표본 x 10 Hz = 7 간격 = 0.7 s [머리말]. 표본 개수는 `window_samples()` 가
#: 표본 간격에서 냅니다 — 20 Hz 에서 15 개.
ACCEL_SMOOTH_WINDOW_S = 0.7

#: 저크 미분 창의 시간 폭(s). nuPlan `extract_ego_jerk` 의 창 15 표본 x 10 Hz
#: = 14 간격 = 1.4 s. 20 Hz 에서 29 개.
JERK_DERIV_WINDOW_S = 1.4

#: 두 창의 다항식 차수. nuPlan 둘 다 `poly_order=2`.
SAVGOL_POLY_ORDER = 2

#: 요레이트·요가속 미분 창의 시간 폭(s). nuPlan `extract_ego_yaw_rate` 는 창
#: 인자(15)를 받지만 `approximate_derivatives` 에 넘기지 않아 **기본값 5**
#: 표본(10 Hz, 4 간격 = 0.4 s)이 쓰입니다. 20 Hz 에서 9 개.
YAW_DERIV_WINDOW_S = 0.4

#: 요가속(2계 미분)의 다항식 차수. nuPlan `ego_yaw_acceleration` 이
#: `poly_order=3` 을 넘깁니다. 요레이트는 2.
YAW_ACCEL_POLY_ORDER = 3

#: 승차감 판정 구간의 시간 폭(s). Bench2Drive 의 "timestep interval n = 20"
#: 은 CARLA 20 Hz(`leaderboard_evaluator.py` `frame_rate = 20.0`)에서 매 tick
#: 기록한 표본 20 개 = 1 s 입니다.
COMFORT_SEGMENT_S = 1.0


# ============================================================== 자료형

@dataclass(frozen=True)
class EgoSample:
    """한 tick 의 ego 운동 표본.

    `speed` 와 `longitudinal` 을 따로 두는 이유는 두 지표가 서로 다른 값을
    요구하기 때문입니다.

      · M-05 의 `v<0.1` = **속력**. 정지는 방향과 무관합니다
      · M-06 의 a = **종방향** 속도의 중앙차분 ("종방향 가속")

    후진 중이면 `longitudinal` 이 음수이고 `speed` 는 양수입니다. 한 값으로
    합치면 후진 감속이 가속으로 뒤집히거나 정지 판정이 어긋납니다.

    `velocity` 는 map frame 속도 벡터 그대로입니다. M-07 판정의 **가속도 크기**
    (nuPlan `acceleration_coordinate='magnitude'`)가 종·횡 성분을 모두 요구하고,
    크기는 좌표계와 무관하므로 헤딩으로 돌리지 않습니다.

    `yaw` 는 GT 박스의 헤딩(rad, map frame)입니다. 승차감 항목의 횡가속(가속도를
    헤딩의 좌측 법선에 투영)·요레이트·요가속이 씁니다.

    `velocity_known` 이 False 인 표본의 `speed`·`longitudinal`·`velocity` 는
    **자리 채움**이며 값으로 읽으면 안 됩니다 (머리말 ★).
    """

    tick: int
    sim_time: float
    position: Vec2
    speed: float
    longitudinal: float
    velocity: Vec2
    yaw: float
    velocity_known: bool


@dataclass(frozen=True)
class ComfortSegment:
    """승차감 판정 구간 하나(1 s)의 여섯 값 최악값. 임계는 Score 쪽에 있습니다.

    종방향 가속만 부호 있는 구간 `(-4.05, 2.40)` 이라 최솟값·최댓값을 둘 다
    들고, 나머지 다섯은 대칭 구간이라 절대값 최댓값 하나씩입니다.
    """

    min_lon_accel: float
    max_lon_accel: float
    max_abs_lat_accel: float
    max_abs_yaw_rate: float
    max_abs_yaw_accel: float
    max_abs_lon_jerk: float
    max_abs_mag_jerk: float


# ============================================================== 신호 처리

def window_samples(window_s: float, step_s: float) -> int:
    """시간 폭 `window_s` 를 덮는 표본 개수. 간격 수 + 1 입니다.

    20 Hz(0.05 s)에서 0.7 s -> 15, 1.4 s -> 29 입니다. 최소 1.
    """
    if step_s <= 0.0:
        return 1
    return max(round(window_s / step_s) + 1, 1)


def savitzky_golay(values: list[float], step_s: float, window: int,
                   poly_order: int, deriv: int = 0) -> list[float]:
    """Savitzky-Golay 평활(`deriv=0`) 또는 미분. 입력과 같은 길이를 돌려줍니다.

    scipy `savgol_filter(mode='interp')`(nuPlan 이 부르는 기본 모드)와 같은
    정의입니다 — 표본마다 창 안의 점들에 `poly_order` 차 다항식을 최소제곱으로
    맞추고 그 점에서의 값(또는 `deriv` 계 미분)을 냅니다. 가운데 점은 창을
    좌우 대칭으로 두고, 양 끝 `window // 2` 개는 **첫(마지막) 창 하나**에 맞춘
    다항식을 씁니다. scipy 를 쓰지 않는 이유: 이 패키지의 단위 시험은 CARLA 도
    ROS 도 없이 돌아야 하고 scipy 는 ROS 의존이 아니어서 환경마다
    있고 없습니다.

    nuPlan 처럼 창이 표본보다 길면 `min(window, len)` 으로 줄입니다. 그 결과
    창이 차수 이하가 되면(표본 1~2개) 차수를 `창 - 1` 로 낮춥니다 — 그 점들을
    정확히 지나는 다항식이라 평활은 **입력 그대로**, 1계 미분은 두 점의 기울기
    입니다. nuPlan 은 이 경우 예외를 던지지만, 여기서 예외를 내면 짧은 구간
    하나가 에피소드 전체의 M-06 을 지웁니다.

    짝수 창은 가운데가 없어 창이 한 칸 뒤로 치우칩니다. 20 Hz 에서 두 창은
    15·29 로 홀수라 해당하지 않습니다.
    """
    count = len(values)
    if count == 0:
        return []
    window = max(1, min(int(window), count))
    order = min(int(poly_order), window - 1)
    half = window // 2
    scale = math.factorial(deriv) / (step_s ** deriv) if deriv else 1.0
    result: list[float] = []
    for i in range(count):
        start = min(max(i - half, 0), count - window)
        offsets = [float(start + k - i) for k in range(window)]
        coefficients = _polyfit(offsets, values[start:start + window], order)
        # 이 점(offset 0)에서 deriv 계 미분하면 deriv 차 계수만 남습니다.
        result.append(coefficients[deriv] * scale if deriv <= order else 0.0)
    return result


def central_difference(values: list[float],
                       times: list[float]) -> list[tuple[int, float]]:
    """중앙차분. `(원본 색인, 미분값)` 목록입니다.

    색인을 함께 돌려주는 이유는 결과가 **양 끝에서 두 개 짧기** 때문입니다.
    길이만 맞춰 돌려주면 호출부가 시각을 한 칸씩 밀려 짝지어도 예외가 나지
    않고, 저크의 시점만 조용히 어긋납니다.

    앞뒤 시각이 같으면(있을 수 없지만 그리드가 깨진 경우) 그 점을 건너뜁니다 —
    0 으로 나누는 대신 값을 만들지 않습니다.
    """
    result: list[tuple[int, float]] = []
    for i in range(1, len(values) - 1):
        span = times[i + 1] - times[i - 1]
        if span <= 0.0:
            continue
        result.append((i, (values[i + 1] - values[i - 1]) / span))
    return result


# ============================================================== 집계

class DynamicsAggregator:
    """tick 표본을 먹여 M-05·M-06·M-07 을 확정합니다.

    확정은 `update()` 가 아니라 조회 시점에 합니다 — 평활·미분이 창 단위라
    마지막 표본까지 받은 뒤에야 답이 정해집니다.
    """

    def __init__(self, *, stop_speed_ms: float = STOP_SPEED_MS) -> None:
        self._samples: list[EgoSample] = []
        self._stop_speed_ms = float(stop_speed_ms)

    # ---------------------------------------------------------- 입력

    def update(self, sample: EgoSample) -> None:
        """표본 하나를 더합니다. tick 은 **엄격히 증가**해야 합니다.

        같은 tick 이나 역행은 조용히 버립니다 — 호출부의 그리드가 이미 엄격히
        증가하므로(`_EpisodeAccumulator.begin_tick`) 여기 들어오는 것은 배선
        오류이고, 받아 두면 중앙차분의 dt 가 0 이나 음수가 됩니다.
        """
        if self._samples and sample.tick <= self._samples[-1].tick:
            return
        self._samples.append(sample)

    # ---------------------------------------------------------- 조회

    @property
    def samples(self) -> list[EgoSample]:
        """받은 표본의 사본. 호출부가 지워도 내부는 남습니다."""
        return list(self._samples)

    @property
    def max_decel_ms2(self) -> float | None:
        """M-06. 유효한 a 가 하나도 없으면 None.

        [「최소값 절대치」를 이렇게 읽습니다]
          명세는 "a(t)의 최소값 절대치" 라고 적고 지표 이름은 **최대 감속도**,
          유효 범위는 **0~12** 입니다. 가속만 한 실행에서 min(a) 는 양수이고
          그 절대치를 그대로 쓰면 **가속도를 감속도로** 보고하게 됩니다. 그래서
          `max(0, -min a)` 로 읽습니다 — 감속이 없었던 실행은 0 입니다.
          0 은 "감속하지 않았다" 는 측정 결과이고 결측이 아닙니다.

        a 는 **평활한** 종방향 가속입니다 [머리말 nuPlan]. 최댓값 하나를 보는
        지표라 평활하지 않으면 한 tick 의 튄 값이 결과가 됩니다.
        """
        values = [value for series in self._series()
                  for value in series.longitudinal]
        if not values:
            return None
        return max(0.0, -min(values))

    @property
    def max_jerk_ms3(self) -> float | None:
        """M-07. 평활한 종방향 a 를 Savitzky-Golay 로 미분한 값의 최대 절대값.

        유효한 저크가 하나도 없으면 None. 구간마다 따로 미분합니다 — 미확정
        표본이나 빠진 tick 을 건너 창을 이으면 없던 신호를 만듭니다.
        """
        return self._peak_jerk('longitudinal')

    @property
    def comfort_segments(self) -> list[ComfortSegment]:
        """Safety Score 승차감 항목의 입력 — 1 s 구간마다 여섯 값의 최악값.

        구간이 하나도 없으면(연속 구간이 전부 1 s 미만) 빈 목록이고, Score 는
        그것을 결측으로 봅니다. 구간은 연속 구간(`_runs`)을 넘나들지 않습니다.
        """
        segments: list[ComfortSegment] = []
        for series in self._series():
            segments.extend(_comfort_segments(series))
        return segments

    def stop_distance_m(self, braking_onset_sim_time: float | None) -> float | None:
        """M-05. 제동 개시가 없거나 그 뒤로 정지하지 않으면 None.

        `braking_onset_sim_time` 은 **에피소드 내 최초** `brake >= 0.3` 의 시뮬
        시각입니다. 이 모듈이 제어 토픽을
        보지 않는 이유는 그것이 배선이고, 여기는 계산만 하기 때문입니다.

        [제동 개시 tick 을 고르는 규칙]
          tick k 가 덮는 구간은 `[g_k, g_k+1)` 이므로 개시 시각을 덮는 tick 은
          **그 시각 이하의 마지막 표본**입니다 — 호출부의 `tick_of()` 와 같은
          규칙입니다. 다음 표본을 고르면 그 사이에 움직인 거리가 정지 거리에서
          빠집니다.

        [정지 판정에서 미확정 표본을 건너뜁니다]
          미확정 표본의 speed 는 자리 채움 0 이라 `v<0.1` 이 **항상** 성립합니다.
          그것을 정지로 읽으면 달리는 중에 정지 거리가 확정됩니다 (머리말 ★).

        경로 거리는 표본 위치를 이은 **호길이**입니다 — 두 점 사이 직선거리가
        아닙니다. 곡선 구간에서 직선거리는 실제 제동 거리보다 짧습니다.
        위치는 미확정 표본에서도 실측이므로 호길이 합에서 빼지 않습니다.
        """
        if braking_onset_sim_time is None or not self._samples:
            return None
        times = [item.sim_time for item in self._samples]
        onset = max(bisect.bisect_right(times, braking_onset_sim_time) - 1, 0)
        for index in range(onset, len(self._samples)):
            item = self._samples[index]
            if not item.velocity_known or item.speed >= self._stop_speed_ms:
                continue
            return _arc_length(
                [entry.position for entry in self._samples[onset:index + 1]])
        return None

    # ---------------------------------------------------------- 내부

    def _runs(self) -> list[list[EgoSample]]:
        """연속한 tick 이고 속도가 확정된 표본의 최대 구간들.

        미확정 표본과 빠진 tick 이 **둘 다** 경계입니다. 앞은 값이 자리 채움
        이라, 뒤는 dt 가 tick 하나가 아니라 여러 개라 그렇습니다.
        """
        runs: list[list[EgoSample]] = []
        current: list[EgoSample] = []
        previous: EgoSample | None = None
        for item in self._samples:
            contiguous = previous is not None and item.tick == previous.tick + 1
            if not item.velocity_known:
                previous = item
                if current:
                    runs.append(current)
                    current = []
                continue
            if not contiguous and current:
                runs.append(current)
                current = []
            current.append(item)
            previous = item
        if current:
            runs.append(current)
        return runs

    def _series(self) -> list[_RunSeries]:
        """구간마다 평활한 종방향 가속·가속도 크기. 구간을 넘나들지 않습니다."""
        result: list[_RunSeries] = []
        for run in self._runs():
            series = _run_series(run)
            if series is not None:
                result.append(series)
        return result

    def _peak_jerk(self, component: str) -> float | None:
        peak: float | None = None
        for series in self._series():
            for jerk in _jerk(getattr(series, component), series.step_s):
                magnitude = abs(jerk)
                if peak is None or magnitude > peak:
                    peak = magnitude
        return peak


# ============================================================== 도우미

@dataclass(frozen=True)
class _RunSeries:
    """연속 구간 하나의 평활한 가속·요 계열. 목록은 모두 같은 tick 들
    (구간의 양 끝을 뺀 중앙차분 색인)에 대응합니다."""

    longitudinal: list[float]
    magnitude: list[float]
    lateral: list[float]
    yaw_rate: list[float]
    yaw_accel: list[float]
    step_s: float


def _run_series(run: list[EgoSample]) -> _RunSeries | None:
    """구간 하나의 가속을 중앙차분으로 만들고 nuPlan 창으로 평활합니다.

    · 종방향: 종방향 속도의 중앙차분 ("종방향 가속")
    · 크기:   map frame 속도 벡터를 성분별로 중앙차분한 뒤의 크기 |a|
    · 횡:     같은 가속도 벡터를 헤딩의 좌측 법선에 투영 (nuPlan
              `center_acceleration_2d.y` — 판정이 대칭이라 부호는 무관)
    · 요:     헤딩을 풀어(unwrap) 1계·2계 Savitzky-Golay 미분 (nuPlan
              `extract_ego_yaw_rate` · `phase_unwrap`)
    """
    if len(run) < 3:
        return None
    times = [item.sim_time for item in run]
    longitudinal = central_difference([item.longitudinal for item in run], times)
    ax = central_difference([item.velocity.x for item in run], times)
    ay = central_difference([item.velocity.y for item in run], times)
    if not longitudinal:
        return None
    step_s = _mean_step_s(times)
    window = window_samples(ACCEL_SMOOTH_WINDOW_S, step_s)
    indices = [index for index, _ in longitudinal]
    magnitude = [math.hypot(x, y) for (_, x), (_, y) in zip(ax, ay, strict=True)]
    lateral = [-x * math.sin(run[index].yaw) + y * math.cos(run[index].yaw)
               for index, (_, x), (_, y) in zip(indices, ax, ay, strict=True)]
    yaw = _unwrap([item.yaw for item in run])
    yaw_window = window_samples(YAW_DERIV_WINDOW_S, step_s)
    yaw_rate = savitzky_golay(yaw, step_s, yaw_window, SAVGOL_POLY_ORDER, deriv=1)
    yaw_accel = savitzky_golay(yaw, step_s, yaw_window, YAW_ACCEL_POLY_ORDER,
                               deriv=2)
    return _RunSeries(
        longitudinal=savitzky_golay([value for _, value in longitudinal],
                                    step_s, window, SAVGOL_POLY_ORDER),
        magnitude=savitzky_golay(magnitude, step_s, window, SAVGOL_POLY_ORDER),
        lateral=savitzky_golay(lateral, step_s, window, SAVGOL_POLY_ORDER),
        yaw_rate=[yaw_rate[index] for index in indices],
        yaw_accel=[yaw_accel[index] for index in indices],
        step_s=step_s,
    )


def _jerk(accelerations: list[float], step_s: float) -> list[float]:
    """평활한 가속 계열의 Savitzky-Golay 1계 미분. a 가 셋 미만이면 빈 목록 —
    종전(중앙차분 저크)과 같은 하한입니다."""
    if len(accelerations) < 3:
        return []
    window = window_samples(JERK_DERIV_WINDOW_S, step_s)
    return savitzky_golay(accelerations, step_s, window, SAVGOL_POLY_ORDER,
                          deriv=1)


def _comfort_segments(series: _RunSeries) -> list[ComfortSegment]:
    """연속 구간 하나를 `COMFORT_SEGMENT_S` 씩 앞에서부터 잘라 구간별 최악값.

    평활·미분은 연속 구간 전체에서 이미 끝났습니다(머리말 구간 규칙). 끝에
    남는 1 s 미만 조각은 버립니다 — Bench2Drive 코드(`chunk_array` 후 짧은
    조각 `continue`)와 같습니다.
    """
    lon_jerk = _jerk(series.longitudinal, series.step_s)
    mag_jerk = _jerk(series.magnitude, series.step_s)
    if not lon_jerk:
        return []
    size = max(round(COMFORT_SEGMENT_S / series.step_s), 1)
    segments: list[ComfortSegment] = []
    for start in range(0, len(series.longitudinal) - size + 1, size):
        end = start + size
        lon = series.longitudinal[start:end]
        segments.append(ComfortSegment(
            min_lon_accel=min(lon),
            max_lon_accel=max(lon),
            max_abs_lat_accel=max(abs(v) for v in series.lateral[start:end]),
            max_abs_yaw_rate=max(abs(v) for v in series.yaw_rate[start:end]),
            max_abs_yaw_accel=max(abs(v) for v in series.yaw_accel[start:end]),
            max_abs_lon_jerk=max(abs(v) for v in lon_jerk[start:end]),
            max_abs_mag_jerk=max(abs(v) for v in mag_jerk[start:end]),
        ))
    return segments


def _unwrap(angles: list[float]) -> list[float]:
    """이웃 차이가 pi 를 넘지 않게 2pi 를 더하고 뺍니다 (nuPlan `phase_unwrap`
    와 같은 뜻). -pi <-> pi 경계를 넘을 때 요레이트가 폭주하지 않게 합니다."""
    if not angles:
        return []
    result = [angles[0]]
    for angle in angles[1:]:
        delta = angle - result[-1]
        delta -= 2.0 * math.pi * round(delta / (2.0 * math.pi))
        result.append(result[-1] + delta)
    return result


def _mean_step_s(times: list[float]) -> float:
    """표본 간격의 **평균**(s). 표본이 둘 미만이면 0.

    nuPlan `approximate_derivatives` 가 `delta = mean(diff(x))` 를 쓰고
    `savgol_filter` 는 간격이 고르다고 가정합니다. 한 구간은 연속한 tick 이라
    잠금 모드에서는 간격이 정확히 `fixed_delta_seconds` 입니다.
    """
    if len(times) < 2:
        return 0.0
    return (times[-1] - times[0]) / (len(times) - 1)


def _polyfit(offsets: list[float], values: list[float], order: int) -> list[float]:
    """최소제곱 다항식 계수 `[c0, c1, ...]` (오름차순). 정규방정식 + 가우스 소거.

    차수 2 · 창 29 이하라 조건수가 문제 되지 않습니다. 오프셋은 표본 단위
    정수라 네제곱이 커도 수십만입니다.
    """
    size = order + 1
    matrix = [[sum(x ** (r + c) for x in offsets) for c in range(size)]
              for r in range(size)]
    vector = [sum((x ** r) * y for x, y in zip(offsets, values, strict=True)) for r in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(matrix[row][col]))
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        vector[col], vector[pivot] = vector[pivot], vector[col]
        lead = matrix[col][col]
        for row in range(col + 1, size):
            factor = matrix[row][col] / lead
            for k in range(col, size):
                matrix[row][k] -= factor * matrix[col][k]
            vector[row] -= factor * vector[col]
    coefficients = [0.0] * size
    for row in range(size - 1, -1, -1):
        remainder = vector[row] - sum(matrix[row][k] * coefficients[k]
                                      for k in range(row + 1, size))
        coefficients[row] = remainder / matrix[row][row]
    return coefficients


def _arc_length(positions: list[Vec2]) -> float:
    """이어진 위치들의 호길이(m)."""
    return sum((positions[i + 1] - positions[i]).norm()
               for i in range(len(positions) - 1))
