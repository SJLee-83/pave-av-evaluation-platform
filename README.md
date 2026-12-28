# PAVE: 자율주행 안전 평가 플랫폼의 채점 기준과 검증

CARLA 0.9.16과 ROS 2 Humble 환경에서 자율주행 알고리즘을 같은 시나리오와 같은 조건으로 실행하고, 결과를 하나의 안전 점수로 비교하는 평가 플랫폼 PAVE 중 채점 기준 수립과 검증 파트입니다. 5인 팀 프로젝트이며, 이 저장소에는 직접 맡은 부분만 정리했습니다.

![PAVE GUI에서 선행 차량 대응과 보행자 횡단 시나리오를 실행하는 화면](docs/images/pave_gui.png)

## 담당 작업

### 평가 기준 수립

- 충돌, 앞차 안전거리, 충돌까지 남은 시간, 승차감, 완주율, 경로 이탈 여섯 항목의 채점 기준을 논문과 벤치마크 후보 비교로 정했습니다.
- 정한 기준을 점수 계산 코드와 설정 파일로 구현하고, 합성 궤적 기반 단위 시험을 작성했습니다.

### 평가 기준 검증

- 프로젝트 당시 만든 채점이 실제 주행에서도 맞는지 새 주행 기록 22회로 확인했습니다.
- 평가 코드와 별도로 계산 코드를 새로 작성해 앞차 간격과 충돌까지 남은 시간을 재계산하고 비교했습니다.
- 경로 이탈 0점 기준이 차로 폭에 맞지 않는 문제를 확인하고 차로 기준으로 수정했습니다.

## 기술 스택

Python, ROS 2 Humble, CARLA 0.9.16, rosbag2, pytest, YAML 설정

## 작동 로직

```mermaid
flowchart LR
    A["시나리오 주행<br/>CARLA + ROS 2"] --> B["채점 구간 절단<br/>scoring_window"]
    B --> C["지표 계산<br/>metrics, safe_distance<br/>route_departure, dynamics, route"]
    C --> D["충돌 과실 판정<br/>collision_fault"]
    C --> E["기준표 적용<br/>scoring_profile.yaml<br/>지표별 0~1점"]
    D --> F["충돌 배수<br/>1, 0.5, 0"]
    E --> G["가중 평균<br/>2.5, 2.5, 2, 5, 2 ÷ 14"]
    F --> H["최종 점수<br/>충돌 배수 × 가중 평균"]
    G --> H
```

| 항목 | 계산 | 기준 |
| --- | --- | --- |
| 충돌 배수 | 자차 과실로 판정된 충돌의 대상과 횟수에 따라 총점에 곱하는 배수 | 없음 1, 물체 1건 0.5, 물체 2건 이상 0, 사람이나 차량 1건 이상 0 |
| 앞차 안전거리 | 같은 차로 앞차와의 간격이 정지시거보다 짧은 순간의 비율 | 1에서 위반 비율을 뺀 값 |
| 충돌까지 남은 시간 | 차량 박스를 3초 동안 0.1초씩 이동시켜 처음 겹치는 시각 | 최저 0.95초 초과 시 1, 아니면 0 |
| 승차감 | 1초 구간 중 가속도, 요 회전, 저크 여섯 한계를 모두 지킨 비율 | nuPlan 한계값 |
| 완주율 | 시나리오 경로 중 가장 멀리 간 거리 ÷ 전체 길이 | |
| 경로 이탈 | 주행 중 가장 크게 벗어난 거리 ÷ 차체가 차로를 완전히 벗어나는 거리 | 1에서 뺀 값 |

## 폴더 역할

```
src/evaluator/evaluator/
  scoring_window.py             채점 구간 절단
  metrics.py                    앞차 간격, 충돌까지 남은 시간 계산
  safe_distance.py              앞차 안전거리 판정
  route.py                      경로 진행과 완주율
  route_departure.py            경로 이탈
  dynamics.py                   승차감
  collision_fault.py            충돌 유형 분류와 과실 판정
  safety_score_engine.py        지표별 점수와 최종 점수 계산
  score_constants.py            점수에 쓰이는 코드 상수와 근거 기록
src/evaluator/test/             위 모듈의 단위 시험
policies/scoring_profile.yaml   지표별 기준표와 가중치
verification/
  scripts/                      계산 검증, 주행 실행과 배치, 재채점
  lane_criteria/                경로 이탈 기준 확인과 수정본 재채점
docs/images/                    README 이미지
```

## 실행

단위 시험은 CARLA와 ROS 없이 실행됩니다.

```bash
cd src/evaluator
python3 -m pytest test -q
```

검증 스크립트는 CARLA 0.9.16과 PAVE 플랫폼이 설치된 환경에서 실행합니다.
