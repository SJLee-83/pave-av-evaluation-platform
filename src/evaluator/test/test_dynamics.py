#!/usr/bin/env python3
"""
test_dynamics.py — M-05 정지 거리 · M-06 최대 감속도 · M-07 최대 저크 수계산 대조

[왜 이 파일이 존재하는가]
  명세의 「검증」 열이 M-06·M-07 에 **수계산**을 지정합니다. 그리고 이 셋은
  전부 **틀려도 예외가 나지 않습니다** — 감속도가 두 배로 나오든 정지 거리가
  절반으로 나오든 유효 범위 안의 그럴듯한 숫자입니다.

  가장 조용한 실패는 **속도 미확정을 0 으로 읽는 것**입니다. 자리 채움 0 뒤에
  실제 속도가 오면 한 tick 만에 수십 m/s 가 붙은 것처럼 보여 거짓 감속도·저크가
  나오고, 같은 0 이 M-05 의 `v<0.1` 을 성립시켜 달리는 중에 정지 거리가 확정
  됩니다. `test_placeholder_zero_*` 세 건이 그 회귀입니다.

[기대값]
  손으로 셀 수 있는 형태로 적었습니다. 등감속 구간의 중앙차분은 감속도와 정확히
  같고, Savitzky-Golay(2차)는 2차 이하 다항식을 그대로 재현하므로 상수 가속도는
  평활해도 그 값이고 저크는 정확히 0 입니다 [2026-09-26 nuPlan 방식].

[실행]
  # CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/ -v
"""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.dynamics import (
    ACCEL_SMOOTH_WINDOW_S,
    COMFORT_SEGMENT_S,
    JERK_DERIV_WINDOW_S,
    STOP_SPEED_MS,
    YAW_DERIV_WINDOW_S,
    DynamicsAggregator,
    EgoSample,
    central_difference,
    savitzky_golay,
    window_samples,
)
from evaluator.metrics import Vec2

# TC-U-02 와 같은 한계를 씁니다. 인수 조건이 1e-6 이고 그보다 조이면 시험이
# 명세보다 엄격해집니다.
TOL = 1e-6

TICK_S = 0.05


def sample(tick, *, speed, longitudinal=None, x=0.0, y=0.0, known=True,
           velocity=None, yaw=0.0):
    """한 tick 표본. longitudinal 을 생략하면 속력과 같고, velocity·yaw 를
    생략하면 +x 방향 직진입니다."""
    lon = speed if longitudinal is None else longitudinal
    return EgoSample(
        tick=tick,
        sim_time=tick * TICK_S,
        position=Vec2(x, y),
        speed=speed,
        longitudinal=lon,
        velocity=Vec2(lon, 0.0) if velocity is None else velocity,
        yaw=yaw,
        velocity_known=known,
    )


def constant_decel_samples(v0, decel, count):
    """등감속 궤적. v(t) = v0 - decel * t, x 는 그 적분입니다."""
    samples = []
    for tick in range(count):
        t = tick * TICK_S
        samples.append(sample(tick, speed=v0 - decel * t,
                              x=v0 * t - 0.5 * decel * t * t))
    return samples


def feed(samples, **kwargs):
    aggregator = DynamicsAggregator(**kwargs)
    for item in samples:
        aggregator.update(item)
    return aggregator


# ============================================================== 중앙차분

def test_central_difference_matches_hand_calculation():
    """a[i] = (v[i+1] - v[i-1]) / (t[i+1] - t[i-1]). 20 Hz 에서 dt 는 0.1 s."""
    values = [0.0, 1.0, 2.0, 3.0]
    times = [0.0, 0.05, 0.10, 0.15]
    assert central_difference(values, times) == [(1, 20.0), (2, 20.0)]


def test_central_difference_has_no_value_at_the_ends():
    """양 끝에는 앞뒤 표본이 없습니다. 전진 차분으로 메우지 않습니다.

    두 연산자를 섞으면 구간 끝에서만 다른 정의의 값이 나오고, 그것이
    최댓값으로 뽑히면 지표가 정의와 달라집니다.
    """
    indices = [index for index, _ in central_difference([1.0, 2.0, 3.0],
                                                        [0.0, 0.05, 0.10])]
    assert indices == [1]


# ============================================================== Savitzky-Golay

def test_savgol_matches_the_published_coefficients():
    """창 5 · 2차의 SG 계수는 [-3, 12, 17, 12, -3] / 35 입니다 (scipy
    `savgol_coeffs(5, 2)` 와 같은 값). 충격 하나를 넣으면 출력이 그 계수입니다."""
    impulse = [0.0] * 4 + [1.0] + [0.0] * 4
    out = savitzky_golay(impulse, 1.0, 5, 2)
    expected = [-3.0, 12.0, 17.0, 12.0, -3.0]
    for got, want in zip(out[2:7], expected, strict=True):
        assert abs(got * 35.0 - want) < TOL


def test_savgol_reproduces_a_quadratic_including_the_edges():
    """2차 다항식은 평활해도 그대로이고 1계 미분도 정확합니다 — 양 끝
    (`mode='interp'` 처리) 포함. 간격 0.05 s 로 미분 단위를 확인합니다."""
    times = [i * TICK_S for i in range(20)]
    values = [2.0 * t * t - 3.0 * t + 1.0 for t in times]
    smoothed = savitzky_golay(values, TICK_S, 15, 2)
    slopes = savitzky_golay(values, TICK_S, 15, 2, deriv=1)
    for t, value, got, slope in zip(times, values, smoothed, slopes, strict=True):
        assert abs(got - value) < TOL
        assert abs(slope - (4.0 * t - 3.0)) < 1e-5


def test_savgol_window_is_clamped_to_the_signal():
    """nuPlan 처럼 창이 표본보다 길면 `min(window, len)` 입니다. 표본이 차수
    이하로 짧으면 그 점들을 지나는 다항식이라 평활은 입력 그대로입니다."""
    assert savitzky_golay([1.0, 5.0], TICK_S, 15, 2) == pytest.approx([1.0, 5.0])
    assert savitzky_golay([7.0], TICK_S, 15, 2) == pytest.approx([7.0])


def test_windows_cover_the_same_time_as_nuplan():
    """nuPlan 은 10 Hz 에서 창 8·15 개(0.7 s·1.4 s)입니다. 같은 시간을 20 Hz 에서
    덮으면 15·29 개이고, 10 Hz 로 되돌리면 nuPlan 과 같은 8·15 개입니다."""
    assert window_samples(ACCEL_SMOOTH_WINDOW_S, 0.05) == 15
    assert window_samples(JERK_DERIV_WINDOW_S, 0.05) == 29
    assert window_samples(ACCEL_SMOOTH_WINDOW_S, 0.1) == 8
    assert window_samples(JERK_DERIV_WINDOW_S, 0.1) == 15


# ============================================================== M-06

def test_max_decel_of_constant_deceleration_is_that_value():
    """2.5 m/s^2 로 등감속하면 M-06 은 정확히 2.5 입니다."""
    aggregator = feed(constant_decel_samples(v0=10.0, decel=2.5, count=12))
    assert abs(aggregator.max_decel_ms2 - 2.5) < TOL


def test_max_decel_is_zero_when_the_run_only_accelerates():
    """★ 「최소값 절대치」를 문자 그대로 쓰면 **가속도를 감속도로** 보고합니다.

    가속만 한 실행에서 min(a) 는 양수이고 그 절대치는 그 양수입니다. 지표
    이름이 「최대 감속도」이고 유효 범위가 0~12 이므로 감속이 없었던 실행은
    0 입니다 — 0 은 "감속하지 않았다" 는 측정 결과이지 결측이 아닙니다.
    """
    aggregator = feed(constant_decel_samples(v0=0.0, decel=-3.0, count=10))
    assert aggregator.max_decel_ms2 == 0.0


def test_max_decel_is_none_without_enough_samples():
    """표본이 3개 미만이면 중앙차분이 서지 않습니다. 0 이 아니라 None 입니다."""
    assert feed([sample(0, speed=5.0), sample(1, speed=4.0)]).max_decel_ms2 is None


def test_max_decel_takes_the_deepest_of_several_phases():
    """더 센 감속 구간이 M-06 이 됩니다.

    감속이 1.0 -> 4.0 으로 **계단처럼** 바뀌면 2차 SG 는 계단 근처에서 약간
    넘칩니다(이 장면에서 4.23 — scipy·nuPlan 도 같은 성질). 구간 가운데는
    창 안이 등감속뿐이라 정확히 4.0 이므로 결과는 4.0 이상, 넘침 이내입니다.
    """
    samples = constant_decel_samples(v0=30.0, decel=1.0, count=30)
    # 뒤에 더 센 감속 구간을 잇습니다.
    last = samples[-1]
    for offset in range(1, 31):
        tick = last.tick + offset
        samples.append(sample(tick, speed=last.speed - 4.0 * offset * TICK_S,
                              x=last.position.x + offset))
    assert 4.0 - TOL <= feed(samples).max_decel_ms2 < 4.0 * 1.1


def test_single_tick_spike_is_smoothed_out():
    """★ 튄 값 하나가 M-06 이 되지 않습니다 [2026-09-26 nuPlan 평활].

    8 m/s 등속 중 한 tick 만 속도가 0.5 m/s 튀면 중앙차분 가속도는
    ±5 m/s^2 가 되어, 평활이 없던 종전 코드에서는 M-06 이 **5.0** 이었습니다
    (nuPlan 기준 4.05 초과 = 0점). 15 표본 창으로 평활하면 그 절반도 안 됩니다.
    """
    samples = [sample(tick, speed=8.0, x=8.0 * tick * TICK_S) for tick in range(40)]
    samples[20] = sample(20, speed=8.5, x=8.0 * 20 * TICK_S)
    raw = [value for _, value in central_difference(
        [item.longitudinal for item in samples], [item.sim_time for item in samples])]
    assert abs(-min(raw) - 5.0) < TOL
    assert feed(samples).max_decel_ms2 < 2.5


# ============================================================== M-07

def test_max_jerk_of_constant_acceleration_is_zero():
    """등감속은 a 가 상수라 저크가 정확히 0 입니다 — 양 끝도 마찬가지입니다.

    SG 는 끝에서도 창 하나에 다항식을 맞추므로 상수를 상수로 봅니다. 끝을
    0 으로 채우는 식의 처리였다면 없던 램프가 저크로 나옵니다.
    """
    aggregator = feed(constant_decel_samples(v0=15.0, decel=3.0, count=30))
    assert aggregator.max_jerk_ms3 is not None
    assert aggregator.max_jerk_ms3 < TOL


def test_max_jerk_is_none_when_the_run_is_too_short():
    """저크는 a 의 창 미분이라 a 가 3개(표본 5개)는 있어야 합니다."""
    assert feed(constant_decel_samples(v0=5.0, decel=1.0, count=4)).max_jerk_ms3 is None


def test_max_jerk_is_positive_when_the_deceleration_changes():
    """감속이 바뀌면 저크가 생깁니다. 값이 아니라 존재를 봅니다 — 크기는
    창 폭에 달려 있고 임계는 이 모듈 밖(Score 산식)입니다."""
    samples = constant_decel_samples(v0=15.0, decel=0.0, count=15)
    last = samples[-1]
    for offset in range(1, 16):
        samples.append(sample(last.tick + offset,
                              speed=last.speed - 6.0 * offset * TICK_S,
                              x=last.position.x + offset))
    assert feed(samples).max_jerk_ms3 > 1.0


# ============================================================== 승차감 구간 [2026-09-26]

def turning_samples(count, *, speed=10.0, radius=20.0, turn_after_s=0.0):
    """등속으로 달리다 `turn_after_s` 뒤 반지름 `radius` 원호로 들어갑니다.
    헤딩(yaw)은 속도 방향과 같습니다."""
    omega = speed / radius
    samples = []
    for tick in range(count):
        heading = omega * max(0.0, tick * TICK_S - turn_after_s)
        samples.append(sample(tick, speed=speed, longitudinal=speed, yaw=heading,
                              velocity=Vec2(speed * math.cos(heading),
                                            speed * math.sin(heading))))
    return samples


def test_segments_are_one_second_and_drop_the_short_tail():
    """1 s = 20 Hz 에서 20 표본. 60 표본이면 가속은 양 끝을 뺀 58 개라
    구간 2 개(40)가 나오고 남는 18 개는 버립니다 (Bench2Drive `chunk_array`)."""
    assert round(COMFORT_SEGMENT_S / TICK_S) == 20
    segments = feed(constant_decel_samples(v0=20.0, decel=1.0, count=60)).comfort_segments
    assert len(segments) == 2


def test_no_segment_when_the_run_is_shorter_than_one_second():
    """1 s 미만 주행은 구간이 없고 Score 는 이것을 결측으로 봅니다."""
    assert feed(constant_decel_samples(v0=5.0, decel=1.0, count=15)).comfort_segments == []


def test_segments_do_not_span_a_missing_tick():
    """빠진 tick 앞뒤는 다른 연속 구간이라 구간이 그 경계를 넘지 않습니다."""
    first = constant_decel_samples(v0=20.0, decel=1.0, count=25)
    second = [sample(tick, speed=10.0, x=float(tick)) for tick in range(40, 65)]
    # 앞 25 -> 가속 23 -> 구간 1, 뒤 25 -> 가속 23 -> 구간 1. 이어 붙였다면 2 가
    # 아니라 (48 -> 2) 이지만 경계를 걸친 구간이 생깁니다.
    assert len(feed(first + second).comfort_segments) == 2


def test_straight_constant_deceleration_segment_values():
    """직진 등감속 2.0: 종방향 가속 -2.0, 나머지 다섯은 0."""
    segment = feed(constant_decel_samples(v0=20.0, decel=2.0, count=30)).comfort_segments[0]
    assert abs(segment.min_lon_accel - (-2.0)) < TOL
    assert abs(segment.max_lon_accel - (-2.0)) < TOL
    for value in (segment.max_abs_lat_accel, segment.max_abs_yaw_rate,
                  segment.max_abs_yaw_accel, segment.max_abs_lon_jerk,
                  segment.max_abs_mag_jerk):
        assert value < 1e-6


def test_steady_turn_has_lateral_acceleration_and_yaw_rate():
    """10 m/s · 반지름 20 m 정상 선회: 횡가속 v^2/R = 5.0, 요레이트 v/R = 0.5,
    요가속·크기 저크는 0. 5.0 은 nuPlan 기준 4.89 를 넘으므로 Score 에서 불합격
    구간이 됩니다 — 종전 M-06·M-07 로는 보이지 않던 거동입니다."""
    segments = feed(turning_samples(60)).comfort_segments
    for segment in segments:
        assert abs(segment.max_abs_lat_accel - 5.0) < 0.05
        assert abs(segment.max_abs_yaw_rate - 0.5) < 1e-6
        assert segment.max_abs_yaw_accel < 1e-6
        assert segment.max_abs_mag_jerk < 1e-3
        assert segment.max_abs_lon_jerk < TOL


def test_magnitude_jerk_sees_a_sudden_lateral_acceleration():
    """★ 크기 저크 회귀. 등속 직진 1.5 s 뒤 곡선에 들어가면 종방향 저크는 0
    이지만 구심 가속이 갑자기 붙어 **가속도 크기**가 변합니다."""
    segments = feed(turning_samples(80, turn_after_s=1.5)).comfort_segments
    assert max(segment.max_abs_lon_jerk for segment in segments) < TOL
    assert max(segment.max_abs_mag_jerk for segment in segments) > 1.0


def test_yaw_rate_survives_the_pi_wrap():
    """헤딩이 pi 를 넘어 -pi 로 감겨도 요레이트는 v/R 그대로입니다 (unwrap).
    감지 않으면 한 tick 에 -2pi 가 튀어 요레이트가 백 단위로 나옵니다."""
    samples = []
    for item in turning_samples(60):
        wrapped = math.atan2(math.sin(item.yaw + 3.0), math.cos(item.yaw + 3.0))
        samples.append(EgoSample(
            tick=item.tick, sim_time=item.sim_time, position=item.position,
            speed=item.speed, longitudinal=item.longitudinal,
            velocity=Vec2(10.0 * math.cos(wrapped), 10.0 * math.sin(wrapped)),
            yaw=wrapped, velocity_known=True))
    for segment in feed(samples).comfort_segments:
        assert abs(segment.max_abs_yaw_rate - 0.5) < 1e-6


def test_yaw_window_covers_the_same_time_as_nuplan():
    """nuPlan 요레이트는 기본 창 5 표본(10 Hz) = 0.4 s. 20 Hz 에서 9 개."""
    assert window_samples(YAW_DERIV_WINDOW_S, 0.05) == 9
    assert window_samples(YAW_DERIV_WINDOW_S, 0.1) == 5


# ============================================================== ★ 미확정 표본

def test_placeholder_zero_does_not_create_fake_deceleration():
    """★ 속도 미확정 tick 의 자리 채움 0 을 실측으로 읽으면 거짓 감속도가 납니다.

    8 m/s 로 등속 중인 차의 한 tick 이 미확정이면 그 자리 값은 `Vec2(0,0)`
    입니다. 표시를 소비하면 그 tick 이 **구간 경계**가 되어 걸쳐진 중앙차분이
    아예 만들어지지 않고, 남은 구간은 등속이라 감속도가 0 입니다.
    """
    samples = [sample(tick, speed=8.0, x=8.0 * tick * TICK_S) for tick in range(8)]
    samples[3] = sample(3, speed=0.0, x=8.0 * 3 * TICK_S, known=False)
    assert feed(samples).max_decel_ms2 == 0.0


def test_ignoring_the_placeholder_flag_would_report_a_huge_deceleration():
    """같은 장면에서 표시를 무시하면 어떤 값이 나오는지 못 박아 둡니다.

    이 시험은 **잘못된 동작을 기록**합니다. 위 시험과 짝이며, 누군가
    `velocity_known` 을 지우면 중앙차분 가속도에 **-80 m/s^2**(= 8 / 0.1)가
    생긴다는 것을 보여 줍니다. 평활해도 그 흔적이 유효 범위(0~12)를 넘는
    감속도로 남습니다 — 예외는 나지 않습니다. 평활은 튄 값을 줄일 뿐 자리
    채움을 막아 주지 않습니다.
    """
    samples = [sample(tick, speed=8.0, x=8.0 * tick * TICK_S) for tick in range(8)]
    samples[3] = sample(3, speed=0.0, x=8.0 * 3 * TICK_S)   # known=True 로 둔다
    raw = [value for _, value in central_difference(
        [item.longitudinal for item in samples], [item.sim_time for item in samples])]
    assert abs(min(raw) - (-80.0)) < 1e-6
    assert feed(samples).max_decel_ms2 > 12.0


def test_placeholder_zero_is_not_a_stop_for_stop_distance():
    """★ 미확정 표본의 speed 0 은 `v<0.1` 을 항상 성립시킵니다.

    그것을 정지로 읽으면 8 m/s 로 달리는 중에 정지 거리가 확정되고, 값은
    0.4 m 처럼 그럴듯합니다. 미확정 표본을 건너뛰면 정지가 없으므로 None 입니다.
    """
    samples = [sample(tick, speed=8.0, x=8.0 * tick * TICK_S) for tick in range(8)]
    samples[3] = sample(3, speed=0.0, x=8.0 * 3 * TICK_S, known=False)
    assert feed(samples).stop_distance_m(0.0) is None


def test_runs_do_not_span_a_missing_tick():
    """빠진 tick 도 구간 경계입니다 — dt 가 tick 하나가 아니기 때문입니다.

    ego 를 GT 에서 못 찾은 tick 은 표본 자체가 없습니다. 그 자리를 건너뛰고
    중앙차분하면 dt 가 두 배인 값이 같은 지표에 섞입니다.
    """
    samples = [sample(0, speed=10.0), sample(1, speed=10.0),
               sample(5, speed=0.0), sample(6, speed=0.0), sample(7, speed=0.0)]
    # 앞 구간은 2개(부족), 뒤 구간은 3개라 a 가 하나 나오고 그 값은 0 입니다.
    assert feed(samples).max_decel_ms2 == 0.0


# ============================================================== M-05

def test_stop_distance_is_the_arc_length_from_braking_to_stop():
    """제동 개시 tick 위치 -> 그 뒤 최초 v<0.1 위치의 **경로 거리**.

    tick 2 에서 제동을 시작해 tick 4 에서 정지합니다. 위치는
    2.0 -> 3.0 -> 3.5 이므로 호길이는 1.0 + 0.5 = 1.5 m 입니다.
    """
    samples = [
        sample(0, speed=20.0, x=0.0),
        sample(1, speed=20.0, x=1.0),
        sample(2, speed=20.0, x=2.0),
        sample(3, speed=10.0, x=3.0),
        sample(4, speed=0.05, x=3.5),
        sample(5, speed=0.0, x=3.5),
    ]
    assert abs(feed(samples).stop_distance_m(0.10) - 1.5) < TOL


def test_stop_distance_uses_arc_length_not_straight_line():
    """곡선에서 직선거리는 실제 제동 거리보다 짧습니다.

    (0,0) -> (1,0) -> (1,1) 은 호길이 2.0 이고 직선거리는 sqrt(2) 입니다.
    """
    samples = [
        sample(0, speed=5.0, x=0.0, y=0.0),
        sample(1, speed=3.0, x=1.0, y=0.0),
        sample(2, speed=0.0, x=1.0, y=1.0),
    ]
    assert abs(feed(samples).stop_distance_m(0.0) - 2.0) < TOL


def test_stop_distance_is_none_without_braking():
    """제동이 없으면 **null** 입니다. 0 으로 채우지 않습니다."""
    assert feed(constant_decel_samples(10.0, 1.0, 5)).stop_distance_m(None) is None


def test_stop_distance_is_none_when_the_vehicle_never_stops():
    """제동했지만 멈추지 않았으면 **null** 입니다 — 미정지도 결측입니다."""
    samples = [sample(tick, speed=5.0, x=float(tick)) for tick in range(6)]
    assert feed(samples).stop_distance_m(0.0) is None


def test_stop_distance_starts_at_the_tick_covering_the_onset():
    """tick k 가 덮는 구간은 `[g_k, g_k+1)` 입니다.

    제동 개시가 0.12 s 면 그 시각을 덮는 것은 tick 2(0.10 s)입니다. 다음
    표본(tick 3)을 시작점으로 고르면 그 사이에 움직인 1 m 가 정지 거리에서
    빠집니다.
    """
    samples = [
        sample(0, speed=9.0, x=0.0),
        sample(1, speed=9.0, x=1.0),
        sample(2, speed=9.0, x=2.0),
        sample(3, speed=4.0, x=3.0),
        sample(4, speed=0.0, x=3.5),
    ]
    assert abs(feed(samples).stop_distance_m(0.12) - 1.5) < TOL


def test_stop_speed_threshold_is_the_spec_value():
    """정지 판정선은 M-05 의 숫자입니다. 새로 만든 임계가 아닙니다."""
    assert STOP_SPEED_MS == 0.1


# ============================================================== 입력 위생

def test_samples_going_backwards_are_dropped():
    """tick 이 앞으로 가지 않는 표본은 버립니다.

    받아 두면 중앙차분의 dt 가 0 이나 음수가 되어 무한대 가속도가 나옵니다.
    """
    aggregator = feed([sample(0, speed=1.0), sample(1, speed=2.0),
                       sample(1, speed=99.0), sample(0, speed=99.0)])
    assert [item.tick for item in aggregator.samples] == [0, 1]


@pytest.mark.parametrize('count', [0, 1, 2])
def test_short_runs_have_no_metrics(count):
    aggregator = feed([sample(tick, speed=1.0) for tick in range(count)])
    assert aggregator.max_decel_ms2 is None
    assert aggregator.max_jerk_ms3 is None
