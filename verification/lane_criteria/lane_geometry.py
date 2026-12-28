"""Items 1 & 2: lane width along the route (vs fallback 1.75 m half width) and the M-14 offset
geometry (vs m_max 5 m), read from each run's rosbag. Uses the evaluator's own RouteProgress.

usage: lane_geometry.py <out.json>
Read-only on the run folders (sqlite opened with mode=ro)."""
import glob
import json
import os
import sqlite3
import statistics
import sys

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from evaluator.metrics import Vec2
from evaluator.route import RouteProgress

RUNS = os.path.expanduser('~/.local/share/pave/runs')


def read(con, topics, name):
    if name not in topics:
        return []
    tid, typ = topics[name]
    cls = get_message(typ)
    return [(ts, deserialize_message(d, cls)) for ts, d in
            con.execute('select timestamp,data from messages where topic_id=? order by timestamp', (tid,))]


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


out = []
for d in sorted(glob.glob(f'{RUNS}/*')):
    db = f'{d}/rosbag/rosbag_0.db3'
    if not os.path.exists(f'{d}/result.json') or not os.path.exists(db):
        continue
    res = json.load(open(f'{d}/result.json'))
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    topics = {n: (i, t) for i, n, t in con.execute('select id,name,type from topics')}
    path = read(con, topics, '/carla/ego_vehicle/global_path')[0][1]
    attrs = read(con, topics, '/carla/ground_truth/global_path_attributes')[0][1]
    bbox = read(con, topics, '/carla/ego_vehicle/bounding_box')[0][1]
    odom = read(con, topics, '/carla/ego_vehicle/odometry')
    pts = [Vec2(p.pose.position.x, p.pose.position.y) for p in path.poses]
    route = RouteProgress(pts)
    widths = list(attrs.lane_width_m)
    junction = list(attrs.is_junction)
    samples = []
    for ts, m in odom:
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        prog, off, seg = route.locate(Vec2(m.pose.pose.position.x, m.pose.pose.position.y))
        samples.append((st, prog, off, seg))
    offs = [s[2] for s in samples]
    imax = max(range(len(samples)), key=lambda i: samples[i][2])
    st, prog, off, seg = samples[imax]
    ego_w = bbox.size.y
    lane_w_at_max = widths[seg]
    rec = dict(
        ep=os.path.basename(d),
        subject=(res.get('subject') or {}).get('id') or (res.get('execution') or {}).get('subject'),
        path_points=len(pts), attr_points=len(widths), route_len_m=route.total_length_m,
        lane_width_unique=sorted(set(round(w, 3) for w in widths)),
        lane_width_min=min(widths), lane_width_max=max(widths),
        junction_points=sum(junction),
        ego_length_m=bbox.size.x, ego_width_m=ego_w,
        live_route_departure_m=res['metrics'].get('route_departure_m'),
        bag_odom_samples=len(samples), bag_max_offset_m=off,
        bag_max_offset_at=dict(sim_time=st, progress_m=prog, sample_index=imax, segment=seg,
                               first_sim_time=samples[0][0]),
        offset_first_sample_m=samples[0][2],
        offset_p50=pct(offs, 0.5), offset_p95=pct(offs, 0.95), offset_p99=pct(offs, 0.99),
        offset_after_first_2s_max=max((s[2] for s in samples if s[0] >= samples[0][0] + 2.0), default=None),
        lane_w_at_max=lane_w_at_max,
        # geometry: offset of the ego CENTRE from the lane centre (route) at which ...
        touch_line_offset_m=lane_w_at_max / 2 - ego_w / 2,     # ... the body edge reaches the lane line
        centre_cross_offset_m=lane_w_at_max / 2,               # ... the centre crosses the lane line
        full_exit_offset_m=lane_w_at_max / 2 + ego_w / 2,      # ... the whole body is outside the lane
    )
    out.append(rec)
    print(f"{rec['ep']}  lane_w={rec['lane_width_unique']}  ego_w={ego_w:.3f}  live_M14={rec['live_route_departure_m']:.4f}  "
          f"bag_max={off:.4f}@t={st - samples[0][0]:.1f}s(prog {prog:.1f} m)  first={samples[0][2]:.4f}  "
          f"p50={rec['offset_p50']:.3f} p95={rec['offset_p95']:.3f} max_after2s={rec['offset_after_first_2s_max']:.3f}")

json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
allw = sorted({w for r in out for w in r['lane_width_unique']})
print('\nlane widths seen on routes:', allw)
print('ego width:', sorted({round(r['ego_width_m'], 3) for r in out}))
r0 = out[0]
print(f"geometry @ lane_w={r0['lane_w_at_max']:.2f}: touch line {r0['touch_line_offset_m']:.3f} m, centre crosses "
      f"{r0['centre_cross_offset_m']:.3f} m, fully out {r0['full_exit_offset_m']:.3f} m")
for name, x in (('touch line', r0['touch_line_offset_m']), ('centre cross', r0['centre_cross_offset_m']),
                ('fully out', r0['full_exit_offset_m'])):
    print(f"  S14 at {name}: 1 - min({x:.3f}/5, 1) = {1 - min(x / 5, 1):.3f}")
print('max-after-2s over runs:', statistics.mean(r['offset_after_first_2s_max'] for r in out),
      max(r['offset_after_first_2s_max'] for r in out))
