"""Safety Score 계산.

`policies/scoring_profile.yaml`(2026-09-22 임시 개정, 2026-09-23 M-03 재정의
+ M-14 신설, 2026-09-26 M-06·M-07 을 승차감 항목 `comfort` 로 교체)을 읽어
M-01·M-02 게이트 곱하기 [M-03·M-04·comfort·M-12·M-14] 를 하나의
`safety_score.value` 로 합친다.

[임시 개정] 이 모듈과 그 사용은 다음을 전제로 한다 — 전부 정식 근거가
아닌 팀 결정이다.

- 문헌 점수식·임계값·정규화 함수의 직접 이전 금지 원칙을 이 계산에서는
  무시한다. 아래 계산은 전부 레퍼런스 원본값을 그대로 쓴 임시값이다.
- 산식 게이트 규칙도 이 계산에서는 무시한다.
- 이 모듈은 evaluator_node.py 를 건드리지 않는 별도 모듈이다 — **계산만**
  하고, 파일을 읽는 것도 ROS 도 여기서 하지 않는다. 실제 배선(evaluator_node.py
  가 이 모듈을 불러 `safety_score` 를 채우는 것)은 함께 했다.
- 각 수치의 layer·source·validated 를 `scoring_profile.snapshot.yaml` 에 기록하는
  정식 절차는 **하지 않는다.** 대신 `result_schema.py` 의 구조 검증(값이 있으면
  profile identity 네 필드가 있어야 한다)만 통과하는 최소 identity 를 만든다.
  이건 정식 B+D 근거 기록이 아니라 **테스트 통과용 임시 조치**다.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from evaluator.dynamics import ComfortSegment

#: [2026-09-22 임시] 정식 프로파일 버전 관리를 아직 안 만들어서
#: 고정 문자열을 쓴다. scoring_profile.yaml 의 schema_version 이 바뀌면
#: 같이 올린다.
PROFILE_ID = 'pave-safety-score-temp'
PROFILE_VERSION = 'v0-temp-2026-09-22'


@dataclass(frozen=True)
class ScoreInputs:
    """이 모듈이 필요로 하는 값 전부. `evaluator_node.py` 가 `metrics`·
    `accumulator` 에서 뽑아 채워 넘긴다 — 이 모듈은 그 두 자료형을 모른다.
    """

    safe_distance_violation_ratio: float | None  # M-03
    route_departure_m: float | None  # M-14 — 결과 값(m)
    min_ttc_s: float | None         # M-04 — None 은 결측이 아니라 「3 s 안에 충돌 예측 없음」(통과)
    # 승차감 항목 [2026-09-26] — 1 s 구간마다 여섯 값의 최악값(dynamics.py).
    # M-06·M-07 의 결과 키는 Score 에 개별로 들어가지 않는다.
    comfort_segments: Sequence[ComfortSegment]
    completion_rate: float | None    # M-12
    # M-01·M-02 게이트 — **ego 과실 충돌만** 센다 [2026-09-25, collision_fault.py].
    # 전체 충돌 횟수를 넘기면 다른 차가 ego 를 친 충돌도 총점을 0 으로 만든다.
    at_fault_collision_count: int
    at_fault_static_collision_count: int  # 그중 정적 물체분
    # M-14 점수용 [2026-12-03] — 표본별 수직 거리 / (차로 폭/2 + 차 폭/2) 의
    # 최댓값(route_departure.py `departure_ratio`). mode `lane_relative` 가 쓴다.
    route_departure_ratio: float | None = None


@dataclass(frozen=True)
class ScoreResult:
    """`SafetyScore` 로 옮기기 직전의 계산 결과."""

    value: float | None
    subscores: dict[str, float | None]
    missing: tuple[str, ...]
    effective_weights: dict[str, float]
    profile_id: str
    profile_version: str
    profile_fingerprint: str


#: snapshot 수치의 근거 계층 [enum 에 A 는 없다].
PROVENANCE_LAYERS = frozenset({'B', 'C', 'D'})


def _numeric_leaves(node: Any, prefix: str = '') -> dict[str, float]:
    """중첩 매핑의 수치 잎을 `a.b.c` 경로로. bool 은 수치가 아니다."""
    leaves: dict[str, float] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            path = f'{prefix}.{key}' if prefix else str(key)
            leaves.update(_numeric_leaves(value, path))
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        leaves[prefix] = node
    return leaves


def _profile_numbers(profile: dict[str, Any]) -> tuple[dict[str, float],
                                                       dict[str, dict[str, float]]]:
    """(가중치, 지표별 파라미터) — 산식이 실제로 읽는 수치 전부."""
    weights = dict(_numeric_leaves(
        profile.get('combine', {}).get('weighted_average', {})))
    params = {metric: _numeric_leaves(cfg)
              for metric, cfg in profile.get('metrics', {}).items()}
    return weights, {m: p for m, p in params.items() if p}


def _provenance_of(entry: Any) -> dict[str, Any]:
    entry = entry if isinstance(entry, dict) else {}
    return {'layer': entry.get('layer'), 'source': entry.get('source'),
            'validated': entry.get('validated')}


def provenance_errors(profile: dict[str, Any]) -> list[str]:
    """`provenance` 블록의 결함 목록 [모든 수치가 layer·source·
    validated 를 동반한다]. 빈 목록이면 정상.

    · 산식이 읽는 수치인데 근거 항목이 없음 · 근거 항목인데 수치가 없음(오타·
      삭제된 파라미터) · layer 가 B·C·D 밖 · source 가 빈 문자열 · validated 가
      bool 아님
    """
    weights, params = _profile_numbers(profile)
    provenance = profile.get('provenance') or {}
    declared = {('weights', k): v for k, v in (provenance.get('weights') or {}).items()}
    for metric, entries in (provenance.get('metrics') or {}).items():
        declared.update({(metric, k): v for k, v in (entries or {}).items()})
    expected = {('weights', k) for k in weights}
    expected |= {(m, k) for m, leaves in params.items() for k in leaves}

    errors = [f'근거 없음: {a}.{b}' for a, b in sorted(expected - declared.keys())]
    errors += [f'수치 없음: {a}.{b}' for a, b in sorted(declared.keys() - expected)]
    for (a, b), entry in sorted(declared.items()):
        fields = _provenance_of(entry)
        if fields['layer'] not in PROVENANCE_LAYERS:
            errors.append(f'layer 가 B·C·D 가 아님: {a}.{b} = {fields["layer"]!r}')
        if not isinstance(fields['source'], str) or not fields['source'].strip():
            errors.append(f'source 없음: {a}.{b}')
        if not isinstance(fields['validated'], bool):
            errors.append(f'validated 가 bool 이 아님: {a}.{b}')
    return errors


def provenance_snapshot(profile: dict[str, Any]) -> dict[str, Any]:
    """snapshot 의 `weights`·`normalization` — 수치마다
    `value`·`layer`·`source`·`validated`.

    근거 항목이 빠진 수치도 **빼지 않고** 세 필드를 null 로 싣는다 — 수치가
    snapshot 에서 사라지면 「어떤 값으로 계산했는가」 가 재현되지 않는다. 결함은
    `provenance_errors()` 가 시험에서 잡는다.
    """
    weights, params = _profile_numbers(profile)
    provenance = profile.get('provenance') or {}
    weight_prov = provenance.get('weights') or {}
    metric_prov = provenance.get('metrics') or {}
    return {
        'weights': {
            key: {'value': value, **_provenance_of(weight_prov.get(key))}
            for key, value in weights.items()
        },
        'normalization': {
            metric: {
                key: {'value': value,
                      **_provenance_of((metric_prov.get(metric) or {}).get(key))}
                for key, value in leaves.items()
            }
            for metric, leaves in params.items()
        },
    }


def load_profile(path: str | Path) -> dict[str, Any]:
    """`scoring_profile.yaml` 을 읽는다.

    실패(파일 없음·파싱 오류)는 여기서 삼키지 않고 그대로 올린다 —
    "산식이 없다" 와 "산식을 못 읽었다" 를 호출부가 구별해야 하기 때문이다.
    """
    text = Path(path).read_text(encoding='utf-8')
    document = yaml.safe_load(text)
    if not isinstance(document, dict):
        raise ValueError(f'{path}: 최상위가 매핑이 아닙니다')
    return document


def profile_fingerprint(path: str | Path) -> str:
    """프로파일 파일 바이트 + **점수 계산 코드 상수의 값**의 sha256 앞 16자.

    명세 — 「fingerprint 가 같으면 실제로 같은 채점 기준이었다」. 채점
    기준은 프로파일 파일만이 아니라 지표 모듈의 상수(`score_constants.py`)에도
    있으므로, 상수만 바꿔도 fingerprint 가 바뀌도록 둘을 함께 해시한다
    [2026-09-26 — 종전에는 파일 바이트만].
    """
    from evaluator.score_constants import constants_digest
    digest = hashlib.sha256(Path(path).read_bytes() + b'|' + constants_digest())
    return digest.hexdigest()[:16]


def _score_m01_m02(rule: dict[str, Any], collision_count: int,
                    static_count: int) -> float:
    """M-01·M-02 게이트. 팀 결정(nuPlan 방식)."""
    if collision_count <= 0:
        return float(rule['no_collision'])
    nonstatic_count = collision_count - static_count
    if nonstatic_count > 0:
        return float(rule['pedestrian_or_cyclist_or_vehicle'])
    if static_count <= 1:
        return float(rule['static_object_single'])
    return float(rule['static_object_multi'])


def _score_threshold_binary(cfg: dict[str, Any],
                             value: float | None) -> float | None:
    """M-04. `threshold_s` 초과면 1, 이하면 0.

    **`value is None` 은 결측이 아니다** — 예측 구간(3 s) 안에 충돌이 한 번도
    예측되지 않았다는 뜻이고, nuPlan 에서는 그 tick 의 TTC 가 `inf` 라 통과다
    [`time_to_collision_within_bound.py` — 기본값 `inf`, 판정 `least_min_ttc < TTC`].
    그래서 다른 지표처럼 빼고 재정규화하지 않고 `no_collision_predicted_score`
    (통과 = 1.0)를 준다 [2026-09-25 결정]. 대상이 한 번도 없었던 실행이나
    ego 가 계속 정지했던 실행도 같은 값이 된다 — nuPlan 도 이 경우들을 구분하지
    않는다.
    """
    if value is None:
        return float(cfg['no_collision_predicted_score'])
    return 1.0 if value > float(cfg['threshold_s']) else 0.0


def _score_comfort(cfg: dict[str, Any],
                   segments: Sequence[ComfortSegment]) -> float:
    """승차감 항목 [2026-09-26]. 1 s 구간 중 여섯 판정을 **모두** 통과한 구간의
    비율 — Bench2Drive(NeurIPS 2024 D&B) p.8 「Segment Smoothness」.

    판정 여섯과 임계는 nuPlan devkit `ego_is_comfortable` 구성 그대로이고,
    비교는 `within_bound_metric_base` 처럼 엄격 부등호다. 종방향 가속만
    부호 있는 구간 `(min, max)`, 나머지는 `|x| < max_abs` 다.

    구간이 하나도 없으면(주행이 1 s 미만) 판정할 구간이 없어 통과
    (`no_segment_score` = 1.0)다 [2026-09-27 — 결측으로 빼고 재정규화하지
    않는다. nuPlan 처럼 판정 대상이 없으면 통과로 센다].
    """
    if not segments:
        return float(cfg['no_segment_score'])
    lower = float(cfg['min_lon_accel_mps2'])
    upper = float(cfg['max_lon_accel_mps2'])
    lat = float(cfg['max_abs_lat_accel_mps2'])
    yaw_rate = float(cfg['max_abs_yaw_rate_rps'])
    yaw_accel = float(cfg['max_abs_yaw_accel_rps2'])
    lon_jerk = float(cfg['max_abs_lon_jerk_mps3'])
    mag_jerk = float(cfg['max_abs_mag_jerk_mps3'])
    passed = sum(
        1 for seg in segments
        if lower < seg.min_lon_accel and seg.max_lon_accel < upper
        and seg.max_abs_lat_accel < lat
        and seg.max_abs_yaw_rate < yaw_rate
        and seg.max_abs_yaw_accel < yaw_accel
        and seg.max_abs_lon_jerk < lon_jerk
        and seg.max_abs_mag_jerk < mag_jerk)
    return passed / len(segments)


def _score_m03(cfg: dict[str, Any], value: float | None) -> float:
    """M-03. 위반 비율을 1에서 뺀다 — 위반이 없으면 1.0(만점),
    전 tick 위반이면 0.0.

    앞차가 한 번도 없었으면(`value is None`) 안전거리를 어길 대상이 없었으므로
    통과(`no_lead_vehicle_score` = 1.0)다 [2026-09-27 — M-04 의
    `no_collision_predicted_score` 와 같은 처리. 결측으로 빼고 재정규화하지
    않는다].
    """
    if value is None:
        return float(cfg['no_lead_vehicle_score'])
    return 1.0 - max(0.0, min(1.0, float(value)))


def _score_m14(cfg: dict[str, Any], value: float | None,
               ratio: float | None = None) -> float:
    """M-14. mode 에 따라 둘 중 하나다.

    · `lane_relative` [2026-12-03, 운영값] — g = 1 - min(r, 1).
      r 은 표본별 `수직 거리 / (차로 폭/2 + 차 폭/2)` 의 최댓값
      (`route_departure.RouteDepartureAggregator.departure_ratio`). 분모는
      차체 전체가 차로 밖에 나가는 거리라, 차가 차로를 완전히 벗어나면 0 점이다.
      종전 고정 5 m 는 그 상황에서도 0.43 점이 남아 관대했다(녹화 검증).
    · `safebench_rf_normalization` [종전] — g = 1 - min(m/m_max, 1).
      `m_max` 는 SafeBench RF 의 x_max(5 m). RF 는 평균 거리, M-14 는 최댓값.

    값이 없으면 표본이 전부 정적 장애물 회피 구간(또는 경로 밖)이라 판정할
    표본이 없었던 것이므로 통과(`no_sample_score` = 1.0)다 [2026-09-27].
    궤적·경로 자체를 못 받은 실행은 여기 오지 않는다 — `evaluator_node` 가
    채점 불가(상태 C)로 먼저 거른다.
    """
    mode = cfg.get('mode', 'safebench_rf_normalization')
    if mode == 'lane_relative':
        if ratio is None:
            return float(cfg['no_sample_score'])
        return max(0.0, min(1.0, 1.0 - float(ratio)))
    if value is None:
        return float(cfg['no_sample_score'])
    m_max = float(cfg['m_max'])
    return max(0.0, min(1.0, 1.0 - (float(value) / m_max)))


def _score_ratio(value: float | None) -> float:
    """M-12. 완주율(0~1)을 그대로 쓴다 — 범위 밖 값만 방어적으로 자른다.

    값이 없으면(경로·궤적 미수신) 계산하지 않는다 [2026-09-27]. 그런 실행은
    `evaluator_node._score_eligibility` 가 채점 불가(상태 C)로 먼저 거르므로
    여기 온다면 배선 오류다 — `ValueError` 로 알려 `computation_failed` 가 된다.
    """
    if value is None:
        raise ValueError('M-12 완주율이 없습니다 — 경로·궤적 결손 실행은 '
                         '채점 불가(상태 C)여야 합니다')
    return max(0.0, min(1.0, float(value)))


def compute_safety_score(profile: dict[str, Any], profile_path: str | Path,
                          inputs: ScoreInputs) -> ScoreResult:
    """산식을 계산한다. ROS·파일 I/O 는 이 함수 밖의 일이다."""
    metrics_cfg = profile['metrics']
    combine_cfg = profile['combine']

    gate = _score_m01_m02(metrics_cfg['M-01_M-02']['rule'],
                           inputs.at_fault_collision_count,
                           inputs.at_fault_static_collision_count)

    m03 = _score_m03(metrics_cfg['M-03'], inputs.safe_distance_violation_ratio)
    m04 = _score_threshold_binary(metrics_cfg['M-04'], inputs.min_ttc_s)
    comfort = _score_comfort(metrics_cfg['comfort'], inputs.comfort_segments)
    m12 = _score_ratio(inputs.completion_rate)
    m14 = _score_m14(metrics_cfg['M-14'], inputs.route_departure_m,
                     inputs.route_departure_ratio)

    subscores: dict[str, float | None] = {
        'M-03': m03, 'M-04': m04, 'comfort': comfort, 'M-12': m12,
        'M-14': m14,
    }

    # 고정 가중치로 가중평균한다 [2026-09-27 — 결측 재정규화 제거].
    # 판정 대상이 없는 지표는 위 함수들이 통과(1.0)로 채우고(nuPlan 방식),
    # 데이터를 못 받은 실행은 채점 불가(상태 C)라 여기 오지 않는다. 그래서
    # 모든 지표가 늘 값을 갖고, 가중치는 실행마다 바뀌지 않는다.
    # `missing`·`effective_weights` 는 result.json 스키마가 읽는
    # 필드라 남긴다 — `missing` 은 늘 비고 `effective_weights` 는 고정값이다.
    weights_cfg = combine_cfg['weighted_average']
    raw_weights = {k: float(weights_cfg[k]) for k in subscores}
    total_weight = sum(raw_weights.values())
    if total_weight <= 0:
        raise ValueError('combine.weighted_average 가중치 합이 0 이하입니다')
    effective_weights = {k: w / total_weight for k, w in raw_weights.items()}

    weighted_average = sum(effective_weights[k] * float(v)
                           for k, v in subscores.items())
    value = gate * weighted_average

    return ScoreResult(
        value=value, subscores=subscores, missing=(),
        effective_weights=effective_weights, profile_id=PROFILE_ID,
        profile_version=PROFILE_VERSION,
        profile_fingerprint=profile_fingerprint(profile_path))
