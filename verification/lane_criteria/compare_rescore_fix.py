"""Compare the MODIFIED evaluator's rescore (real evaluator node replaying the bag) with the
verification-script numbers. result.json has no subscores, so:
  M-03  metric safe_distance_violation_ratio      vs recheck.json theta30 ratio (bag-based script)
  M-14  metric route_departure_m (m)              vs recheck_2b.json max_offset (script, clip-fixed)
        S14 = 1 - min(m / (lane_w/2 + ego_w/2), 1) (lane width is constant on each route)
  total predicted = live + 2.5/14*(S03_new - S03_live) + 2/14*(S14_new - S14_live)   (gate 1 runs)
usage: compare_rescore_fix.py"""
import glob
import json
import os

H = os.path.expanduser('~')
OUT = f'{H}/pave_verify/criteria/rescore_fix/runs'
r4 = {r['ep']: r for r in json.load(open(f'{H}/pave_verify/criteria/recheck/recheck.json'))['runs']}
r2 = {r['ep']: r for r in json.load(open(f'{H}/pave_verify/criteria/recheck/recheck_2b.json'))}
f = lambda x: '    None' if x is None else f'{x:8.4f}'
print(f"{'episode':<44}{'live':>8}{'new':>8}{'pred':>8} | {'M03 new':>8}{'script':>8} | {'M14 new':>8}{'script':>8}{'S14 new':>8}")
rows = []
for d in sorted(glob.glob(f'{OUT}/*')):
    ep = os.path.basename(d)
    res_p = glob.glob(f'{d}/rescore/*/result.json')
    if not res_p:
        print(ep, 'NO RESCORE RESULT'); continue
    new = json.load(open(res_p[0]))
    live = json.load(open(f'{H}/.local/share/pave/runs/{ep}/result.json'))
    nm, lm = new['metrics'], live['metrics']
    lv, nv = live['safety_score']['value'], new['safety_score']['value']
    limit = r2[ep]['worst_m_max']
    m14 = nm.get('route_departure_m')
    s14_new = 1.0 if m14 is None else 1 - min(m14 / limit, 1)
    s14_live = 1.0 if lm.get('route_departure_m') is None else 1 - min(lm['route_departure_m'] / 5, 1)
    m03n, m03l = nm.get('safe_distance_violation_ratio'), lm.get('safe_distance_violation_ratio')
    s03n = 1.0 if m03n is None else 1 - m03n
    s03l = 1.0 if m03l is None else 1 - m03l
    pred = 0.0 if lv == 0 else lv + 2.5 / 14 * (s03n - s03l) + 2 / 14 * (s14_new - s14_live)
    fp = ((new['safety_score'].get('scoring_profile') or {}).get('fingerprint'))
    rec = dict(ep=ep, live=lv, new=nv, predicted=pred, m03_new=m03n, m03_script=r4[ep]['m03']['theta30']['ratio'],
               m14_new=m14, m14_script=r2[ep]['max_offset'], s14_new=s14_new, s14_script=r2[ep]['S14_new'],
               fingerprint=fp)
    rows.append(rec)
    print(f"{ep:<44}{f(lv)}{f(nv)}{f(pred)} | {f(m03n)}{f(rec['m03_script'])} | {f(m14)}{f(rec['m14_script'])}{f(s14_new)}")
dm = [abs(r['m03_new'] - r['m03_script']) for r in rows if None not in (r['m03_new'], r['m03_script'])]
d14 = [abs(r['m14_new'] - r['m14_script']) for r in rows if None not in (r['m14_new'], r['m14_script'])]
dp = [abs(r['new'] - r['predicted']) for r in rows if r['new'] is not None]
none_new = [r['ep'] for r in rows if r['new'] is None]
if none_new:
    print('runs without a new score:', none_new)
both_none = sum(1 for r in rows if r['m03_new'] is None and r['m03_script'] is None)
print(f"\nruns={len(rows)}  max|M03 new-script|={max(dm) if dm else None} (both None: {both_none})  "
      f"max|M14 new-script|={max(d14) if d14 else None}  max|total new-predicted|={max(dp) if dp else None}")
print('fingerprints:', sorted({str(r['fingerprint']) for r in rows}))
json.dump(rows, open(f'{H}/pave_verify/criteria/rescore_fix/compare.json', 'w'), indent=1)
