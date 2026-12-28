#!/usr/bin/env python3
"""
scoring_window.py — 채점 구간 절단

[이 모듈의 책임 경계]
  `/scenario/episode` 의 상태 전이를 받아 "이 tick 을 채점하는가" 하나에
  답합니다. 지표를 계산하지도, 판정을 내리지도 않습니다.
  ROS 를 import 하지 않습니다 — 노드가 `EpisodeStatus` 에서 세 값만 뽑아
  넘깁니다.

[왜 시각이 아니라 전이인가]
  SETUP 중에는 맵 로드와 스폰으로 차량이 순간이동하듯 배치되고, teardown
  중에는 강제 제동이 걸립니다. 이 구간을 채점에 포함하면 최소 이격이 스폰
  순간의 값으로 잡히고 감속·저크 지표가 teardown 개입에 오염됩니다.

  둘 다 **에러 없이 틀립니다.** 숫자는 정상 범위로 나오고 그래프도 그려지며,
  다만 그 값이 피시험체의 주행이 아닙니다.

[왜 `/scenario/episode` 의 depth 가 10인가]
  평가 노드는 마지막 값이 아니라 전이를 씁니다. depth 1
  이면 SETUP → RUNNING 전이가 빠르거나 평가 노드가 늦게 뜬 경우 RUNNING
  진입 시각이 덮여 사라지고, 시작점을 모른 채 엉뚱한 구간을 채점합니다.

[구간의 양끝을 모두 포함하는 이유]
  여는 쪽은 자명합니다 — RUNNING 이 된 그 tick 부터가 주행입니다.

  닫는 쪽이 판단입니다. 종료 전이 시각을 빼면 **충돌 순간이 빠집니다.**
  충돌은 종료 조건이고 그 tick 의 이격이 최솟값이므로, 열린 구간으로
  자르면 M-01 충돌 여부와 M-03 최소 이격이 동시에 어긋납니다.

  teardown 개입이 걱정되지 않는 이유는 순서입니다. 상태 정의상 DONE 은
  `STOPPING` 이전이고 teardown 은 그 다음입니다 — 종료 전이 시각 자체는
  아직 주행의 끝점입니다.

[닫힌 뒤에도 시각으로 판정하는 이유]
  `accepts()` 는 "지금 열려 있는가" 가 아니라 "이 시각이 구간 안인가" 를
  묻습니다. 상태 전이와 GT·제어 토픽은 다른 경로로 오므로, 구간이 닫힌
  뒤에 구간 안의 tick 이 도착할 수 있습니다. 현재 상태로 판정하면 그 tick 이
  조용히 버려집니다.

[RUNNING 을 못 본 경우 채점하지 않는 이유 — 합리적 가정]
  depth 10 이 넘치거나 발행이 유실되면 종료 전이만 받을 수 있습니다. 명세는
  이 경우를 다루지 않습니다.

  시작점을 모르면 구간을 만들 수 없고, 전 구간을 채점하면 SETUP 이 섞인
  값을 정상 지표로 내보내게 됩니다. 그래서 **열지 않고 `missed_open` 으로
  드러냅니다.** 이 실행을 무효로 볼지는 판정 쪽의 일이며 여기서는 신호만
  올립니다.

"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    'STATE_NAMES',
    'TERMINAL_STATES',
    'RUNNING',
    'state_name',
    'sim_time_from_stamp',
    'EpisodeTransition',
    'ScoringWindow',
    'ScoringWindowTracker',
]


# ============================================================== 어휘

# pave_msgs/EpisodeStatus 의 STATE_* 상수.
# 숫자를 코드 곳곳에 흩지 않기 위해 여기 한 번만 적습니다.
STATE_NAMES = {
    0: 'IDLE',
    1: 'SETUP',
    2: 'RUNNING',
    3: 'DONE',
    4: 'ABORTED',
    5: 'FAILED',
}

RUNNING = 'RUNNING'

# 채점 구간을 닫는 전이. 셋을 가르지 않는 이유는 구간의 끝이라는 점에서
# 같기 때문입니다. 무엇으로 끝났는지를 verdict 로 옮기는 것은 판정 쪽의 일입니다.
TERMINAL_STATES = frozenset({'DONE', 'ABORTED', 'FAILED'})


def state_name(code: int) -> str:
    """EpisodeStatus.state 숫자를 이름으로.

    모르는 값이면 ValueError 입니다. 상태 enum 이 고정되어 있으므로
    범위 밖 값은 msg 세대 불일치이고, 조용히 무시하면 채점 구간이 어긋난
    채로 실행이 끝납니다.
    """
    try:
        return STATE_NAMES[code]
    except KeyError:
        raise ValueError(
            f'EpisodeStatus.state: 정의에 없는 값입니다 ({code!r}). '
            f'허용 {sorted(STATE_NAMES)}') from None


def sim_time_from_stamp(sec: int, nanosec: int) -> float:
    """builtin_interfaces/Time 을 초 단위 실수로.

    `header.stamp` 는 시뮬 시각입니다. frames.jsonl 의 `sim_time`
    과 같은 축이라 그대로 비교할 수 있습니다. 호출부마다 이 변환을
    다시 쓰면 한 곳에서 1e9 를 1e6 으로 적어도 값이 그럴듯해서 드러나지
    않습니다.
    """
    return sec + nanosec * 1e-9


# ============================================================== 자료형

@dataclass(frozen=True)
class EpisodeTransition:
    """`/scenario/episode` 한 건에서 뽑은 세 값.

    노드는 `EpisodeStatus` 에서 `episode_id`·`state`·`header.stamp` 만
    꺼내 이 자료형으로 넘깁니다. msg 전체를 받지 않는 이유는 이 모듈이
    `pave_msgs` 에 의존하지 않게 하기 위해서입니다 — 의존이 생기면 시험에
    ROS 환경이 필요해집니다.
    """

    episode_id: str
    state: str
    sim_time: float

    @classmethod
    def from_code(cls, episode_id: str, state_code: int,
                  sim_time: float) -> EpisodeTransition:
        """상태를 숫자로 받는 경로. msg 필드가 uint8 이라 이쪽이 기본입니다."""
        return cls(episode_id=episode_id, state=state_name(state_code),
                   sim_time=sim_time)


@dataclass(frozen=True)
class ScoringWindow:
    """한 에피소드의 채점 구간. 양끝을 포함합니다.

    `opened_at` 이 None 이면 아직 RUNNING 을 보지 못한 것이고, `missed_open`
    이 True 면 못 본 채로 종료 전이를 받은 것입니다. 둘은 다릅니다 — 앞은
    아직 진행 중이고 뒤는 이 에피소드를 채점할 수 없다는 뜻입니다.
    """

    episode_id: str
    opened_at: float | None = None
    closed_at: float | None = None
    closed_by: str | None = None
    missed_open: bool = False

    @property
    def is_open(self) -> bool:
        return self.opened_at is not None and self.closed_at is None

    @property
    def is_closed(self) -> bool:
        return self.closed_at is not None

    @property
    def duration(self) -> float | None:
        """구간 길이(시뮬 초). 아직 닫히지 않았으면 None."""
        if self.opened_at is None or self.closed_at is None:
            return None
        return self.closed_at - self.opened_at

    def accepts(self, sim_time: float) -> bool:
        """이 시각의 표본을 채점에 넣는가.

        열지 못한 구간은 언제나 False 입니다. 시작점을 모르는 채로 채점하면
        SETUP 이 섞인 값이 정상 지표로 나갑니다.
        """
        if self.opened_at is None:
            return False
        if sim_time < self.opened_at:
            return False
        return self.closed_at is None or sim_time <= self.closed_at


# ============================================================== 추적기

class ScoringWindowTracker:
    """상태 전이를 순서대로 먹여 현재 채점 구간을 유지합니다.

    창을 하나만 들고 있습니다. 스윕은 에피소드가 수백 개라 전부 쌓으면
    노드가 도는 동안 계속 자랍니다. 지나간 구간이 필요하면 observe 가
    돌려주는 값을 호출부가 보관합니다.

    관측한 이상은 지우지 않고 `anomalies` 에 쌓습니다. 채점 구간이 어긋난
    실행은 숫자만 보고는 알 수 없으므로, 그 실행에 무슨 일이 있었는지가
    result.json 의 판정과 함께 남아야 합니다.
    """

    def __init__(self) -> None:
        self._window: ScoringWindow | None = None
        self._last_sim_time: float | None = None
        self._anomalies: list[str] = []

    @property
    def window(self) -> ScoringWindow | None:
        """현재 에피소드의 구간. 에피소드를 아직 보지 못했으면 None."""
        return self._window

    @property
    def anomalies(self) -> list[str]:
        """관측한 이상 목록. 사본이라 호출부가 지워도 내부는 남습니다."""
        return list(self._anomalies)

    def accepts(self, sim_time: float) -> bool:
        """이 시각의 표본을 채점에 넣는가. 에피소드가 없으면 False."""
        return self._window is not None and self._window.accepts(sim_time)

    def observe(self, transition: EpisodeTransition) -> ScoringWindow | None:
        """전이 한 건을 반영하고 반영 뒤의 구간을 돌려줍니다."""
        if self._window is not None and transition.episode_id != self._window.episode_id:
            if self._window.is_open:
                self._anomalies.append(
                    f'{self._window.episode_id}: 구간이 열린 채 다음 에피소드가 '
                    f'시작됐습니다 ({transition.episode_id})')
            self._window = None
            self._last_sim_time = None

        self._check_monotonic(transition)

        if transition.state == 'IDLE':
            # 에피소드가 없는 상태입니다. 들고 있을 구간이 없습니다.
            self._window = None
            self._last_sim_time = None
            return None

        if self._window is None:
            self._window = ScoringWindow(episode_id=transition.episode_id)

        if transition.state == RUNNING:
            self._open(transition)
        elif transition.state in TERMINAL_STATES:
            self._close(transition)
        # SETUP 은 구간을 만들지 않습니다. 이 구간의 데이터를 빼는 것이
        # 이 티켓의 목적이므로, 여기서 여는 순간 목적이 뒤집힙니다.

        return self._window

    # ---------------------------------------------------------- 내부

    def _open(self, transition: EpisodeTransition) -> None:
        window = self._window
        if window.is_closed:
            self._anomalies.append(
                f'{window.episode_id}: 닫힌 구간에 RUNNING 이 다시 왔습니다')
            return
        if window.opened_at is not None:
            # 상태 재발행입니다. 첫 진입 시각을 유지합니다 — 나중 값으로
            # 밀면 채점 시작점이 뒤로 밀려 주행 앞부분이 빠집니다.
            return
        self._window = ScoringWindow(episode_id=window.episode_id,
                                     opened_at=transition.sim_time)

    def _close(self, transition: EpisodeTransition) -> None:
        window = self._window
        if window.is_closed:
            return
        if window.opened_at is None:
            self._anomalies.append(
                f'{window.episode_id}: RUNNING 을 보지 못한 채 '
                f'{transition.state} 를 받았습니다. 이 에피소드는 채점할 수 없습니다')
            self._window = ScoringWindow(
                episode_id=window.episode_id, closed_at=transition.sim_time,
                closed_by=transition.state, missed_open=True)
            return
        self._window = ScoringWindow(
            episode_id=window.episode_id, opened_at=window.opened_at,
            closed_at=transition.sim_time, closed_by=transition.state)

    def _check_monotonic(self, transition: EpisodeTransition) -> None:
        """같은 에피소드 안에서 시뮬 시각이 뒤로 가면 이상입니다.

        에피소드가 바뀔 때 0 으로 되돌아가는 것은 정상이므로, 이 검사는
        에피소드 전환에서 시각을 지운 뒤에 돕니다.
        """
        if self._last_sim_time is not None and transition.sim_time < self._last_sim_time:
            self._anomalies.append(
                f'{transition.episode_id}: 전이 시각이 뒤로 갔습니다 '
                f'({self._last_sim_time} -> {transition.sim_time})')
        self._last_sim_time = transition.sim_time
