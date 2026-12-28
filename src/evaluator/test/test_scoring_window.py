#!/usr/bin/env python3
"""
test_scoring_window.py — 채점 구간 절단 검증

[왜 이 테스트가 존재하는가]
  구간이 잘못 잘려도 **에러가 나지 않습니다.** 지표는 정상 범위로 나오고
  그래프도 그려집니다. 다만 그 값이 피시험체의 주행이 아닙니다.

  세 가지가 조용히 틀립니다.

  하나는 SETUP 오염입니다. 스폰 순간의 이격이 최소 이격으로 잡히면 안전
  여유가 실제보다 나쁘게 나옵니다.

  둘은 teardown 오염입니다. 강제 제동이 감속·저크 지표에 섞이면 승차감이
  실제보다 나쁘게 나옵니다.

  셋은 반대 방향입니다. 종료 전이 시각을 구간에서 빼면 **충돌 순간이
  빠집니다.** 충돌이 종료 조건이라 그 tick 의 이격이 최솟값인데, 열린
  구간으로 자르면 M-01 과 M-03 이 동시에 어긋납니다. 그래서 양끝 포함을
  시험으로 못 박습니다.

[사거리]
  에피소드 상태 매핑.
  지표 계산은 여기서 검증하지 않습니다 — metrics.py 소관입니다.

[실행]
  # CARLA 도 ROS 도 필요 없습니다.
  cd src/evaluator && python3 -m pytest test/ -v
"""

import os
import sys
from dataclasses import FrozenInstanceError

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluator.scoring_window import (
    STATE_NAMES,
    TERMINAL_STATES,
    EpisodeTransition,
    ScoringWindow,
    ScoringWindowTracker,
    sim_time_from_stamp,
    state_name,
)

EP = '20260907_143012_T1_42_a1b2c3d'
EP2 = '20260907_150000_T1_43_a1b2c3d'


# ============================================================== 표본

def transition(state, sim_time, episode_id=EP):
    return EpisodeTransition(episode_id=episode_id, state=state, sim_time=sim_time)


def feed(tracker, *pairs, episode_id=EP):
    """(상태, 시각) 쌍을 순서대로 먹입니다."""
    for state, sim_time in pairs:
        tracker.observe(transition(state, sim_time, episode_id))
    return tracker


def normal_episode():
    """SETUP 2.0 → RUNNING 5.0 → DONE 41.5 인 정상 실행."""
    return feed(ScoringWindowTracker(),
                ('SETUP', 2.0), ('RUNNING', 5.0), ('DONE', 41.5))


# ============================================================== 어휘

def test_상태_enum_을_그대로_옮겼다():
    """숫자가 어긋나면 채점 구간이 통째로 다른 상태를 따라간다."""
    assert STATE_NAMES == {0: 'IDLE', 1: 'SETUP', 2: 'RUNNING',
                           3: 'DONE', 4: 'ABORTED', 5: 'FAILED'}


def test_종료_전이는_셋이다():
    assert sorted(TERMINAL_STATES) == ['ABORTED', 'DONE', 'FAILED']


@pytest.mark.parametrize(('code', 'name'), list(STATE_NAMES.items()))
def test_상태_숫자를_이름으로_옮긴다(code, name):
    assert state_name(code) == name


def test_정의에_없는_상태값은_거부한다():
    """조용히 무시하면 채점 구간이 어긋난 채로 실행이 끝난다."""
    with pytest.raises(ValueError):
        state_name(9)


def test_숫자로도_전이를_만들_수_있다():
    assert EpisodeTransition.from_code(EP, 2, 5.0).state == 'RUNNING'


def test_stamp_를_초로_옮긴다():
    """frames.jsonl 의 sim_time 과 같은 축이어야 그대로 비교된다."""
    assert sim_time_from_stamp(5, 250_000_000) == pytest.approx(5.25)


# ============================================================== 정상 구간

def test_RUNNING_진입부터_종료_전이까지가_구간이다():
    window = normal_episode().window
    assert window.opened_at == 5.0
    assert window.closed_at == 41.5
    assert window.closed_by == 'DONE'
    assert window.duration == pytest.approx(36.5)


def test_SETUP_구간은_채점하지_않는다():
    """스폰 순간의 이격이 최소 이격으로 잡히면 안전 여유가 잘못 나온다."""
    tracker = normal_episode()
    assert tracker.accepts(2.0) is False
    assert tracker.accepts(4.999) is False


def test_teardown_구간은_채점하지_않는다():
    """강제 제동이 감속·저크에 섞이면 승차감이 잘못 나온다."""
    tracker = normal_episode()
    assert tracker.accepts(41.6) is False
    assert tracker.accepts(60.0) is False


def test_구간의_양끝을_포함한다():
    """닫는 쪽을 빼면 충돌 순간이 빠져 M-01 과 M-03 이 동시에 어긋난다."""
    tracker = normal_episode()
    assert tracker.accepts(5.0) is True
    assert tracker.accepts(41.5) is True


def test_구간_안의_표본은_받는다():
    tracker = normal_episode()
    assert all(tracker.accepts(t) for t in (5.05, 20.0, 41.45))


def test_한_에피소드의_표본을_구간으로_거른다():
    """이 티켓의 완료 조건 — SETUP·teardown 구간의 데이터가 지표에 안 들어간다."""
    tracker = normal_episode()
    samples = [round(0.5 * n, 2) for n in range(0, 121)]   # 0.0 ~ 60.0
    kept = [t for t in samples if tracker.accepts(t)]
    assert kept[0] == 5.0
    assert kept[-1] == 41.5
    assert len(kept) == 74


# ============================================================== 종료 사유

@pytest.mark.parametrize('state', sorted(TERMINAL_STATES))
def test_세_종료_전이가_모두_구간을_닫는다(state):
    """무엇으로 끝났는지를 verdict 로 옮기는 것은 판정 쪽이고, 여기서는 끝이다."""
    tracker = feed(ScoringWindowTracker(),
                   ('SETUP', 1.0), ('RUNNING', 3.0), (state, 30.0))
    assert tracker.window.is_closed
    assert tracker.window.closed_by == state
    assert tracker.window.closed_at == 30.0


def test_닫힌_뒤에도_구간_안이면_받는다():
    """상태 전이와 GT 토픽은 다른 경로로 온다. 구간 안 tick 이 늦게 도착한다."""
    tracker = normal_episode()
    assert tracker.accepts(30.0) is True


def test_종료_전이가_두_번_와도_끝점은_그대로다():
    tracker = feed(ScoringWindowTracker(),
                   ('RUNNING', 3.0), ('DONE', 30.0), ('DONE', 31.0))
    assert tracker.window.closed_at == 30.0


# ============================================================== 진행 중

def test_SETUP_만으로는_구간이_열리지_않는다():
    tracker = feed(ScoringWindowTracker(), ('SETUP', 2.0))
    assert tracker.window.opened_at is None
    assert tracker.accepts(2.0) is False


def test_아직_안_닫힌_구간은_뒤가_열려_있다():
    tracker = feed(ScoringWindowTracker(), ('SETUP', 2.0), ('RUNNING', 5.0))
    assert tracker.window.is_open
    assert tracker.window.duration is None
    assert tracker.accepts(999.0) is True


def test_에피소드를_보기_전에는_아무것도_받지_않는다():
    tracker = ScoringWindowTracker()
    assert tracker.window is None
    assert tracker.accepts(10.0) is False


def test_IDLE_은_구간을_비운다():
    tracker = feed(ScoringWindowTracker(),
                   ('RUNNING', 3.0), ('DONE', 30.0), ('IDLE', 45.0))
    assert tracker.window is None
    assert tracker.accepts(10.0) is False


# ============================================================== 이상 관측

def test_RUNNING_을_못_보면_채점하지_않는다():
    """depth 10 이 넘치거나 발행이 유실된 경우. 시작점을 모르면 구간이 없다."""
    tracker = feed(ScoringWindowTracker(), ('SETUP', 2.0), ('DONE', 41.5))
    assert tracker.window.missed_open is True
    assert tracker.window.opened_at is None
    assert tracker.accepts(20.0) is False


def test_RUNNING_을_못_본_것을_이상으로_남긴다():
    tracker = feed(ScoringWindowTracker(), ('SETUP', 2.0), ('DONE', 41.5))
    assert any('채점할 수 없습니다' in item for item in tracker.anomalies)


def test_상태_재발행은_시작점을_밀지_않는다():
    """나중 값으로 밀면 채점 시작점이 뒤로 가 주행 앞부분이 빠진다."""
    tracker = feed(ScoringWindowTracker(), ('RUNNING', 5.0), ('RUNNING', 7.0))
    assert tracker.window.opened_at == 5.0
    assert tracker.anomalies == []


def test_닫힌_구간에_RUNNING_이_오면_이상이다():
    tracker = feed(ScoringWindowTracker(),
                   ('RUNNING', 5.0), ('DONE', 30.0), ('RUNNING', 33.0))
    assert tracker.window.closed_at == 30.0
    assert any('다시 왔습니다' in item for item in tracker.anomalies)


def test_시각이_뒤로_가면_이상이다():
    tracker = feed(ScoringWindowTracker(), ('SETUP', 5.0), ('RUNNING', 3.0))
    assert any('뒤로 갔습니다' in item for item in tracker.anomalies)


def test_anomalies_는_사본이라_밖에서_지워지지_않는다():
    """채점 구간이 어긋난 실행은 숫자만 보고 알 수 없다. 기록이 남아야 한다."""
    tracker = feed(ScoringWindowTracker(), ('SETUP', 2.0), ('DONE', 41.5))
    tracker.anomalies.clear()
    assert tracker.anomalies


# ============================================================== 연속 실행

def test_다음_에피소드는_새_구간이다():
    """스윕은 같은 노드가 에피소드를 연달아 본다. 앞 구간이 남으면 안 된다."""
    tracker = feed(ScoringWindowTracker(), ('RUNNING', 5.0), ('DONE', 41.5))
    tracker.observe(transition('SETUP', 1.0, EP2))
    tracker.observe(transition('RUNNING', 6.0, EP2))
    assert tracker.window.episode_id == EP2
    assert tracker.window.opened_at == 6.0
    # 5.5 는 앞 에피소드의 구간 안이었지만 새 구간에서는 밖이다.
    assert tracker.accepts(5.5) is False


def test_에피소드가_바뀌면_시각이_되돌아가도_이상이_아니다():
    tracker = feed(ScoringWindowTracker(), ('RUNNING', 5.0), ('DONE', 41.5))
    tracker.observe(transition('SETUP', 0.5, EP2))
    assert tracker.anomalies == []


def test_구간이_열린_채_다음_에피소드가_오면_이상이다():
    tracker = feed(ScoringWindowTracker(), ('RUNNING', 5.0))
    tracker.observe(transition('SETUP', 1.0, EP2))
    assert any('열린 채' in item for item in tracker.anomalies)


def test_observe_는_반영_뒤의_구간을_돌려준다():
    """지나간 구간이 필요하면 호출부가 이 값을 보관한다. 추적기는 하나만 든다."""
    tracker = ScoringWindowTracker()
    assert tracker.observe(transition('SETUP', 2.0)).opened_at is None
    assert tracker.observe(transition('RUNNING', 5.0)).opened_at == 5.0
    closed = tracker.observe(transition('DONE', 41.5))
    assert closed.is_closed and closed.closed_at == 41.5


# ============================================================== 자료형

def test_구간은_얼려_있어_호출부가_고칠_수_없다():
    """확정된 채점 경계를 나중에 밀면 지표가 소급해서 바뀐다."""
    window = normal_episode().window
    with pytest.raises(FrozenInstanceError):
        window.opened_at = 0.0


def test_열지_못한_구간은_언제나_거부한다():
    window = ScoringWindow(episode_id=EP, closed_at=41.5,
                           closed_by='DONE', missed_open=True)
    assert not any(window.accepts(t) for t in (0.0, 20.0, 41.5, 99.0))
