#!/bin/bash
# Item 4 (M-03 junction exclusion): lap_drive (Town02, crossing traffic at junctions), seed 42/43, lockstep, record on.
S="<REPO_DIR>/verification/scripts"
TS="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/pave_verify/criteria/lap_$TS"
mkdir -p "$OUT"
MAN="$OUT/manifest.tsv"
printf 'idx\tgroup\tsubject\tseed\trc\tepisode_id\n' > "$MAN"
AD='subject_id:=carla_ad_agent reset_mode:=A subject_version:=0.9.16-pave1 conformance_level:=minimal subject_launch:=<PAVE_DIR>/subjects/carla_ad_agent/launch/subject.launch.py pave_perception:=true'
REF='subject_id:=pave_reference reset_mode:=A'
plan=("R pave_reference 42" "R pave_reference 43" "A carla_ad_agent 42" "A carla_ad_agent 43")
i=0; FAILS=0
for row in "${plan[@]}"; do
    i=$((i+1)); set -- $row; grp=$1; subj=$2; seed=$3
    [ "$subj" = carla_ad_agent ] && X="$AD" || X="$REF"
    echo "===== [$i/${#plan[@]}] $(date +%T) subject=$subj seed=$seed"
    START_MAP=Town02 EXTRA_ARGS="$X" bash "$S/run_once.sh" lap_drive "$seed" 1 > "$OUT/run_${i}.log" 2>&1
    rc=$?
    ep="$(grep -o 'episode_id=[^ ]*' "$OUT/run_${i}.log" | tail -1 | cut -d= -f2)"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$i" "$grp" "$subj" "$seed" "$rc" "$ep" >> "$MAN"
    echo "      rc=$rc episode=$ep $(grep -E 'ABORT' "$OUT/run_${i}.log" | head -1)"
    bash "$S/cleanup.sh" > /dev/null 2>&1
    if [ "$rc" != 0 ]; then FAILS=$((FAILS+1)); else FAILS=0; fi
    [ "$FAILS" -ge 3 ] && { echo "3 consecutive failures - stopping batch"; break; }
done
echo "BATCH_DONE out=$OUT"
cat "$MAN"
