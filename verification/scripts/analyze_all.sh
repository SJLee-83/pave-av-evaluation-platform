#!/bin/bash
# Independent recompute for every run in a batch manifest (+ extra episodes), then sensitivity.
#   usage: analyze_all.sh <batch_dir> [ep:label ...]
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$1"; shift
. /opt/ros/humble/setup.bash; . "$HOME/PAVE/install/setup.bash"
mkdir -p "$HOME/pave_verify/indep"
EPS=$(awk -F'\t' 'NR>1 && $6==0 {print $7}' "$B/manifest.tsv")
for x in "$@"; do EPS="$EPS ${x%%:*}"; done
printf '%-46s %-9s %-9s %-7s %-7s %-6s %-6s %s\n' episode indepM03 liveM03 indepTTC liveTTC judged ttcN tick_mismatch
for ep in $EPS; do
    python3 "$HERE/independent_recompute.py" "$HOME/.local/share/pave/runs/$ep" --out "$HOME/pave_verify/indep/$ep.json" > /tmp/ind_$$.json
    python3 - "$ep" /tmp/ind_$$.json <<'PY'
import json,sys
s=json.load(open(sys.argv[2]))
f=lambda v: '-' if v is None else (f'{v:.4f}' if isinstance(v,float) else str(v))
m3,m4=s['indep_M03'],s['indep_M04']
ok3 = (m3['ratio'] is None and s['live_M03'] is None) or (m3['ratio'] is not None and s['live_M03'] is not None and abs(m3['ratio']-s['live_M03'])<1e-12)
ok4 = (m4['min_ttc'] is None and s['live_M04'] is None) or (m4['min_ttc'] is not None and s['live_M04'] is not None and abs(m4['min_ttc']-s['live_M04'])<1e-9)
print(f"{sys.argv[1]:<46} {f(m3['ratio']):<9} {f(s['live_M03']):<9} {f(m4['min_ttc']):<7} {f(s['live_M04']):<7} {m3['judged_ticks']:<6} {m4['valid_ticks']:<6} {s['tick_compare']['ttc_tick_mismatches']}  {'MATCH' if ok3 and ok4 else 'DIFF'}  bag_start_lag={s['bag_window'][0]-s['frames_window'][0]:.3f}s missing_in_bag={s['frames_ticks_missing_in_bag']} outside_window={s['bag_ticks_outside_window']}")
PY
done
rm -f /tmp/ind_$$.json
