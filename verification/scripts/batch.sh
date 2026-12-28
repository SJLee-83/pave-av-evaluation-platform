#!/bin/bash
# Sample-collection batch: sudden_lead_brake, seed 42, lockstep, record on, start map Town04.
#   A: carla_ad_agent  gap{15,25} x brake_time{5,10,15}
#   B: carla_ad_agent  gap15 brake10  x3 repeats (run-to-run spread)
#   C: pave_reference  gap{15,25} x brake_time{5,10,15}
HERE="$(cd "$(dirname "$0")" && pwd)"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/pave_verify/batch_$TS"
mkdir -p "$OUT/params"
MAN="$OUT/manifest.tsv"
printf 'idx\tgroup\tsubject\tinit_gap_m\tbrake_time_s\trc\tepisode_id\n' > "$MAN"
AD='subject_id:=carla_ad_agent reset_mode:=A subject_version:=0.9.16-pave1 conformance_level:=minimal subject_launch:=<PAVE_DIR>/subjects/carla_ad_agent/launch/subject.launch.py pave_perception:=true'
REF='subject_id:=pave_reference reset_mode:=A'

plan=()
for g in 15 25; do for b in 5 10 15; do plan+=("A carla_ad_agent $g $b"); done; done
for r in 1 2 3; do plan+=("B carla_ad_agent 15 10"); done
for g in 15 25; do for b in 5 10 15; do plan+=("C pave_reference $g $b"); done; done

i=0
for row in "${plan[@]}"; do
    i=$((i+1)); set -- $row; grp=$1; subj=$2; gap=$3; bt=$4
    pf="$OUT/params/p_${i}.json"
    printf '{"hazard_events": [{"id": "ev_lead_brake", "params": {"init_gap_m": %s, "brake_time_s": %s}}]}\n' "$gap" "$bt" > "$pf"
    [ "$subj" = carla_ad_agent ] && X="$AD" || X="$REF"
    echo "===== [$i/${#plan[@]}] $(date +%T) group=$grp subject=$subj gap=$gap brake_time=$bt"
    START_MAP=Town04 EXTRA_ARGS="$X" bash "$HERE/run_once.sh" sudden_lead_brake 42 1 "$pf" > "$OUT/run_${i}.log" 2>&1
    rc=$?
    ep="$(grep -o 'episode_id=[^ ]*' "$OUT/run_${i}.log" | tail -1 | cut -d= -f2)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$i" "$grp" "$subj" "$gap" "$bt" "$rc" "$ep" >> "$MAN"
    echo "      rc=$rc episode=$ep $(grep -E 'ABORT' "$OUT/run_${i}.log" | head -1)"
    bash "$HERE/cleanup.sh" > /dev/null 2>&1
    # stop early if CARLA is gone (port 2000 closed from WSL side is hard to test; rely on 3 consecutive failures)
    if [ "$rc" != 0 ]; then FAILS=$((${FAILS:-0}+1)); else FAILS=0; fi
    [ "${FAILS:-0}" -ge 3 ] && { echo "3 consecutive failures - stopping batch"; break; }
done
echo "BATCH_DONE out=$OUT"
cat "$MAN"
