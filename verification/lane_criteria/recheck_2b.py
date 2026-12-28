"""Item 2 re-check, revised: M-14 normalised per sample by the lane it is on.
  m_max(sample) = lane_width(segment)/2 + ego_width/2      (whole body outside the lane -> 0 point)
  S14 = 1 - min( max_i offset_i / m_max_i , 1 )
Samples: odometry (as evaluator), 50 m obstacle window kept as is (evaluator RouteDepartureAggregator rule),
samples projected outside the route (clipped at start/end: spawn artefact) dropped.
Compared with A = current (m_max 5, all samples) and B = fixed 2.83 m + clip fix.
usage: recheck_2b.py <out.json> <episode_id> ..."""
import json
import os
import sqlite3
import sys

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from evaluator.metrics import Vec2
from evaluator.route import RouteProgress
from evaluator.route_departure import AVOIDANCE_WINDOW_M

RUNS = os.path.expanduser('~/.local/share/pave/runs')
W_M14, WSUM = 2.0, 14.0


def read(con, topics, name):
    tid, typ = topics[name]
    cls = get_message(typ)
    for ts, d in con.execute('select timestamp,data from messages where topic_id=? order by timestamp', (tid,)):
        yield ts, deserialize_message(d, cls)


out = []
for ep in sys.argv[2:]:
    d = f'{RUNS}/{ep}'
    res = json.load(open(f'{d}/result.json'))
    score = res['safety_score']['value']
    gate = 0.0 if score == 0 else 1.0
    con = sqlite3.connect(f"file:{d}/rosbag/rosbag_0.db3?mode=ro", uri=True)
    topics = {n: (i, t) for i, n, t in con.execute('select id,name,type from topics')}
    path = next(read(con, topics, '/carla/ego_vehicle/global_path'))[1]
    am = next(read(con, topics, '/carla/ground_truth/global_path_attributes'))[1]
    ego_w = next(read(con, topics, '/carla/ego_vehicle/bounding_box'))[1].size.y
    route = RouteProgress([Vec2(p.pose.position.x, p.pose.position.y) for p in path.poses])
    L = route.total_length_m
    obstacles = {}
    for _, m in read(con, topics, '/carla/ground_truth/objects'):
        for det in m.detections:
            if det.results and det.results[0].hypothesis.class_id == 'static' and det.id not in obstacles:
                p = det.bbox.center.position
                obstacles[det.id] = route.project(Vec2(p.x, p.y))
    samples = []
    for _, m in read(con, topics, '/carla/ego_vehicle/odometry'):
        p = m.pose.pose.position
        samples.append(route.locate(Vec2(p.x, p.y)))
    in_win = lambda s: any(abs(s - so) <= AVOIDANCE_WINDOW_M for so in obstacles.values())
    kept_all = [x for x in samples if not in_win(x[0])]
    kept = [x for x in kept_all if 0.05 < x[0] < L - 0.05]
    a_val = max((x[1] for x in kept_all), default=None)
    b_val = max((x[1] for x in kept), default=None)
    norm = [(x[1] / (am.lane_width_m[x[2]] / 2 + ego_w / 2), x) for x in kept]
    worst = max(norm, default=None, key=lambda t: t[0])
    S14_A = 1.0 if a_val is None else 1 - min(a_val / 5.0, 1)
    S14_B = 1.0 if b_val is None else 1 - min(b_val / 2.83, 1)
    S14_N = 1.0 if worst is None else 1 - min(worst[0], 1)
    S14_live = 1.0 if res['metrics'].get('route_departure_m') is None else 1 - min(res['metrics']['route_departure_m'] / 5, 1)
    rec = dict(ep=ep, score=score, gate=gate, live_m14=res['metrics'].get('route_departure_m'),
               max_offset=b_val, worst_lane_w=None if worst is None else am.lane_width_m[worst[1][2]],
               worst_m_max=None if worst is None else am.lane_width_m[worst[1][2]] / 2 + ego_w / 2,
               worst_s=None if worst is None else worst[1][0],
               S14_live=S14_live, S14_A=S14_A, S14_B=S14_B, S14_new=S14_N,
               d_score_new=gate * W_M14 / WSUM * (S14_N - S14_live),
               new_score=score + gate * W_M14 / WSUM * (S14_N - S14_live))
    out.append(rec)
    print(f"{ep}  score {score:.4f} -> {rec['new_score']:.4f} ({rec['d_score_new']:+.4f})  "
          f"S14 live={S14_live:.4f} A={S14_A:.4f} B(2.83)={S14_B:.4f} NEW={S14_N:.4f}  "
          f"max_offset={b_val:.3f} m  m_max@worst={rec['worst_m_max']:.2f} (lane {rec['worst_lane_w']})")
json.dump(out, open(sys.argv[1], 'w'), indent=1)
