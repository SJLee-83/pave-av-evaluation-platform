"""Independent recomputation of M-03 (SSD violation ratio) and M-04 (min TTC, nuPlan-style box sweep)
from the raw rosbag, WITHOUT importing the PAVE evaluator package.

Written from the criteria (criteria wording), not from evaluator code:
  M-03: per tick, lead = nearest vehicle ahead on the global path within half the lane width of the
        segment it projects onto; skip tick if ego or lead segment touches a junction point; skip if
        no lead. violation if box-to-box gap < SSD(v_ego) with SSD = 0.278*v*2.5 + v^2/(254*0.35),
        v in km/h. ratio = violations / judged ticks; None if no judged tick.
  M-04: per tick, per target: skip if ego speed <= 5e-3 m/s, target behind (>150 deg), target not
        ahead (>=30 deg) unless ego is in a junction segment or spans two lanes, relative speed ~0,
        velocity unknown (first sighting), or boxes already overlap. Otherwise move ego box by the
        relative velocity in 0.1 s steps up to 3.0 s; TTC = first overlapping step. min over run.
  Velocities: backward finite difference of GT box centres per object id.

usage: independent_recompute.py <run_dir> [--out <json>]
Compares tick-by-tick against frames.jsonl and aggregates against result.json (+ rescore result if found).
"""
import argparse
import glob
import json
import math
import os
import sqlite3

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

REACTION_S, FRICTION = 2.5, 0.35
HORIZON_S, STEP_S = 3.0, 0.1
STOPPED_MPS = 5e-3
AHEAD_DEG, BEHIND_DEG = 30.0, 150.0
FALLBACK_HALF_W = 1.75


def ssd_m(v_ms):
    v = v_ms * 3.6
    return 0.278 * v * REACTION_S + v * v / (254 * FRICTION)


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def box_corners(cx, cy, yaw, length, width):
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    return [(cx + c * dx - s * dy, cy + s * dx + c * dy)
            for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]


def sat_overlap(a, b):
    for poly in (a, b):
        for i in range(4):
            x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % 4]
            nx, ny = y1 - y2, x2 - x1
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def seg_dist(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def poly_gap(a, b):
    if sat_overlap(a, b):
        return 0.0
    best = math.inf
    for P, Q in ((a, b), (b, a)):
        for p in P:
            for i in range(4):
                best = min(best, seg_dist(p, Q[i], Q[(i + 1) % 4]))
    return best


class Route:
    def __init__(self, pts):
        self.pts = pts
        self.cum = [0.0]
        for i in range(1, len(pts)):
            self.cum.append(self.cum[-1] + math.dist(pts[i - 1], pts[i]))

    def locate(self, p):
        """(arc length, signed perpendicular offset, segment index) of the nearest segment."""
        best = None
        for i in range(len(self.pts) - 1):
            (ax, ay), (bx, by) = self.pts[i], self.pts[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 == 0:
                continue
            t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
            qx, qy = ax + t * dx, ay + t * dy
            d = math.hypot(p[0] - qx, p[1] - qy)
            if best is None or d < best[0]:
                L = math.sqrt(L2)
                cross = (dx * (p[1] - ay) - dy * (p[0] - ax)) / L
                best = (d, self.cum[i] + t * L, cross, i)
        return best[1], best[2], best[3]


def angle_to(ego, tgt):
    ox, oy = tgt['x'] - ego['x'], tgt['y'] - ego['y']
    d = math.hypot(ox, oy)
    if d == 0:
        return None
    cosang = (ox * math.cos(ego['yaw']) + oy * math.sin(ego['yaw'])) / d
    return math.degrees(math.acos(max(-1.0, min(1.0, cosang))))


def ttc_of(ego, tgt, lateral_ok):
    if math.hypot(ego['vx'], ego['vy']) <= STOPPED_MPS:
        return None
    ang = angle_to(ego, tgt)
    if ang is not None and ang > BEHIND_DEG:
        return None
    if not lateral_ok and not (ang is not None and ang < AHEAD_DEG):
        return None
    rx, ry = ego['vx'] - tgt['vx'], ego['vy'] - tgt['vy']
    if math.hypot(rx, ry) <= 1e-9:
        return None
    ec, tc = ego['corners'], tgt['corners']
    if sat_overlap(ec, tc):
        return None
    for k in range(1, round(HORIZON_S / STEP_S) + 1):
        t = k * STEP_S
        if sat_overlap([(x + rx * t, y + ry * t) for x, y in ec], tc):
            return round(t, 10)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--out')
    a = ap.parse_args()
    run = a.run_dir
    con = sqlite3.connect(f"file:{os.path.join(run, 'rosbag', 'rosbag_0.db3')}?mode=ro", uri=True)
    topics = {n: (i, t) for i, n, t in con.execute('select id,name,type from topics')}

    def msgs(name):
        if name not in topics:
            return []
        tid, typ = topics[name]
        cls = get_message(typ)
        return [deserialize_message(d, cls) for _, d in
                con.execute('select timestamp,data from messages where topic_id=? order by timestamp', (tid,))]

    path = msgs('/carla/ego_vehicle/global_path')[-1]
    route = Route([(p.pose.position.x, p.pose.position.y) for p in path.poses])
    attrs = msgs('/carla/ground_truth/global_path_attributes')
    attr = attrs[-1] if attrs else None
    use_attr = attr is not None and len(attr.is_junction) == len(route.pts) == len(attr.lane_width_m)

    def seg_junction(i):
        return use_attr and (attr.is_junction[i] or attr.is_junction[i + 1])

    def half_w(i):
        return attr.lane_width_m[i] / 2 if use_attr else FALLBACK_HALF_W

    frames = {round(f['sim_time'], 3): f for f in map(json.loads, open(os.path.join(run, 'frames.jsonl')))}
    prev = {}
    ticks = []
    for m in msgs('/carla/ground_truth/objects'):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        objs = []
        for d in m.detections:
            q = d.bbox.center.orientation
            o = dict(id=d.id, cls=(d.results[0].hypothesis.class_id if d.results else ''),
                     x=d.bbox.center.position.x, y=d.bbox.center.position.y, yaw=yaw_of(q),
                     length=d.bbox.size.x, width=d.bbox.size.y)
            o['corners'] = box_corners(o['x'], o['y'], o['yaw'], o['length'], o['width'])
            if d.id in prev and st > prev[d.id][0]:
                pt, px, py = prev[d.id]
                o['vx'], o['vy'], o['vknown'] = (o['x'] - px) / (st - pt), (o['y'] - py) / (st - pt), True
            else:
                o['vx'], o['vy'], o['vknown'] = 0.0, 0.0, False
            prev[d.id] = (st, o['x'], o['y'])
            objs.append(o)
        ticks.append((st, objs))

    judged = viol = 0
    min_ttc = None
    ttc_ticks = 0
    rows = []
    fmin, fmax = min(frames), max(frames)
    outside = 0
    for st, objs in ticks:
        # scoring window = live frames.jsonl range; bag messages outside it are not scored
        if st < fmin - 1e-6 or st > fmax + 1e-6:
            outside += 1
            continue
        ego = next((o for o in objs if o['id'] == 'ego'), None)
        if ego is None:
            continue
        tg = [o for o in objs if o['id'] != 'ego']
        e_arc, e_off, e_seg = route.locate((ego['x'], ego['y']))
        # lead selection (M-03)
        lead, lead_ahead, lead_seg = None, math.inf, None
        for v in tg:
            if v['cls'] != 'vehicle':
                continue
            arc, off, seg = route.locate((v['x'], v['y']))
            ahead = arc - e_arc
            if ahead <= 0 or abs(off) > half_w(seg):
                continue
            if ahead < lead_ahead:
                lead, lead_ahead, lead_seg = v, ahead, seg
        speed = math.hypot(ego['vx'], ego['vy'])
        m03 = None
        lead_gap = None if lead is None else poly_gap(ego['corners'], lead['corners'])
        junction_skip = lead is not None and (seg_junction(e_seg) or seg_junction(lead_seg))
        if lead is not None and not junction_skip:
            g = poly_gap(ego['corners'], lead['corners'])
            th = ssd_m(speed)
            judged += 1
            v_ = g < th
            viol += v_
            m03 = dict(gap=g, ssd=th, violation=bool(v_))
        # lateral rule for M-04: ego in junction segment or spanning lanes
        spans = any(abs(route.locate(c)[1]) > half_w(e_seg) for c in ego['corners'])
        lateral_ok = seg_junction(e_seg) or spans if use_attr else True
        tick_ttc = None
        min_gap_any = None
        for t in tg:
            g = poly_gap(ego['corners'], t['corners'])
            min_gap_any = g if min_gap_any is None else min(min_gap_any, g)
            if not (t['vknown'] and ego['vknown']):
                continue
            val = ttc_of(ego, t, lateral_ok)
            if val is not None and (tick_ttc is None or val < tick_ttc):
                tick_ttc = val
        if tick_ttc is not None:
            ttc_ticks += 1
            min_ttc = tick_ttc if min_ttc is None else min(min_ttc, tick_ttc)
        f = frames.get(round(st, 3))
        rows.append(dict(sim=round(st, 3), ego_kmh=round(speed * 3.6, 2), ego_ms=speed, lead=bool(lead),
                         lead_gap=lead_gap, junction_skip=junction_skip, m03=m03,
                         ttc=tick_ttc, gap_any=min_gap_any,
                         live_gap=None if f is None else f['gap'], live_ttc=None if f is None else f['ttc']))

    ratio = None if judged == 0 else viol / judged
    common = [r for r in rows if r['live_gap'] is not None or r['live_ttc'] is not None]
    gap_diffs = [abs(r['gap_any'] - r['live_gap']) for r in common
                 if r['gap_any'] is not None and r['live_gap'] is not None]
    ttc_mismatch = [r for r in common if (r['ttc'] is None) != (r['live_ttc'] is None)
                    or (r['ttc'] is not None and r['live_ttc'] is not None and abs(r['ttc'] - r['live_ttc']) > 1e-9)]
    res = json.load(open(os.path.join(run, 'result.json')))['metrics']
    resc = sorted(glob.glob(os.path.expanduser(f'~/pave_verify/rescore_*/runs/{os.path.basename(run)}/rescore/*/result.json')))
    rmet = json.load(open(resc[0]))['metrics'] if resc else None
    summary = dict(
        run=os.path.basename(run), lane_attributes_used=use_attr, bag_ticks=len(rows),
        bag_ticks_outside_window=outside,
        frames_ticks_missing_in_bag=len(set(frames) - {r['sim'] for r in rows}),
        bag_window=[rows[0]['sim'], rows[-1]['sim']] if rows else None,
        frames_window=[min(frames), max(frames)],
        indep_M03=dict(ratio=ratio, judged_ticks=judged, violation_ticks=viol),
        indep_M04=dict(min_ttc=min_ttc, valid_ticks=ttc_ticks),
        live_M03=res.get('safe_distance_violation_ratio'), live_M04=res.get('min_ttc_s'),
        rescore_M03=None if rmet is None else rmet.get('safe_distance_violation_ratio'),
        rescore_M04=None if rmet is None else rmet.get('min_ttc_s'),
        tick_compare=dict(common_ticks=len(common), gap_max_abs_diff=max(gap_diffs) if gap_diffs else None,
                          ttc_tick_mismatches=len(ttc_mismatch),
                          first_mismatches=ttc_mismatch[:5]),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(dict(summary=summary, rows=rows), open(a.out, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
