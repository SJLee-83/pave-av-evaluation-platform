"""Start one PAVE scenario via /scenario/start and wait for the episode to end.

Mirrors what the GUI [Start] button sends (pave_gui/bridge/scenario_form.build_request):
template_id, map_name ('' = template default), params_json, seed, record.
Prints one JSON line at the end: {"episode_id", "final_state", "bag_uri", ...}.
"""
import argparse
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from pave_msgs.msg import EpisodeStatus
from pave_msgs.srv import StartScenario

STATE_NAMES = {0: 'IDLE', 1: 'SETUP', 2: 'RUNNING', 3: 'DONE', 4: 'ABORTED', 5: 'FAILED'}
TERMINAL = {3, 4, 5}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--template', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--record', action='store_true')
    ap.add_argument('--map', default='')
    ap.add_argument('--params', default='{}')
    ap.add_argument('--service-timeout', type=float, default=240.0)
    ap.add_argument('--episode-timeout', type=float, default=900.0)
    args = ap.parse_args()

    rclpy.init()
    node = Node('pave_cli_driver')
    latest: dict = {}

    def on_status(msg: EpisodeStatus) -> None:
        latest[msg.episode_id] = msg

    qos = QoSProfile(depth=10, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(EpisodeStatus, '/scenario/episode', on_status, qos)
    client = node.create_client(StartScenario, '/scenario/start')

    t0 = time.monotonic()
    while not client.wait_for_service(timeout_sec=2.0):
        if time.monotonic() - t0 > args.service_timeout:
            print(json.dumps({'error': 'scenario_start_service_timeout'}), flush=True)
            return 2
        print(f'[driver] waiting for /scenario/start ... {time.monotonic() - t0:.0f}s', flush=True)
    print(f'[driver] /scenario/start ready after {time.monotonic() - t0:.0f}s', flush=True)

    req = StartScenario.Request()
    req.template_id = args.template
    req.map_name = args.map
    req.params_json = args.params
    req.seed = args.seed
    req.record = args.record
    req.allow_infeasible = False
    req.anchors_json = ''
    # E-ROS-002 = bridge not ready yet (scenario_node.ERROR_BRIDGE_NOT_READY). The GUI waits for
    # platform health before pressing start; here we retry the same request until it is ready.
    res = None
    while True:
        future = client.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=120.0)
        res = future.result()
        if res is not None and not res.ok and res.error_code == 'E-ROS-002' \
                and time.monotonic() - t0 < args.service_timeout:
            print(f'[driver] E-ROS-002 (bridge not ready) — retry in 5s'
                  f' ({time.monotonic() - t0:.0f}s since launch)', flush=True)
            end = time.monotonic() + 5.0
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.5)
            continue
        break
    if res is None or not res.ok:
        print(json.dumps({'error': 'start_rejected',
                          'error_code': getattr(res, 'error_code', None),
                          'field_errors': list(getattr(res, 'field_errors', []) or [])},
                         ensure_ascii=False), flush=True)
        return 3
    episode_id = res.episode_id
    print(f'[driver] accepted episode_id={episode_id}', flush=True)

    last_state = None
    t1 = time.monotonic()
    while time.monotonic() - t1 < args.episode_timeout:
        rclpy.spin_once(node, timeout_sec=0.5)
        msg = latest.get(episode_id)
        if msg is None:
            continue
        if msg.state != last_state:
            last_state = msg.state
            print(f'[driver] {time.monotonic() - t1:6.1f}s state={STATE_NAMES.get(msg.state, msg.state)}'
                  f' trigger_fired={msg.trigger_fired} recording={msg.recording}', flush=True)
        if msg.state in TERMINAL:
            print(json.dumps({'episode_id': episode_id,
                              'final_state': STATE_NAMES.get(msg.state, msg.state),
                              'seed': msg.seed, 'template_id': msg.template_id,
                              'map_name': msg.map_name, 'recording': msg.recording,
                              'bag_uri': msg.bag_uri, 'trigger_fired': msg.trigger_fired,
                              'elapsed_s': round(time.monotonic() - t1, 1)},
                             ensure_ascii=False), flush=True)
            node.destroy_node()
            rclpy.shutdown()
            return 0
    print(json.dumps({'error': 'episode_timeout', 'episode_id': episode_id,
                      'last_state': STATE_NAMES.get(last_state, last_state)}), flush=True)
    return 4


if __name__ == '__main__':
    sys.exit(main())
