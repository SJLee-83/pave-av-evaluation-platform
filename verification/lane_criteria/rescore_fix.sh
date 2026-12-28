#!/bin/bash
# Re-score recorded runs with the MODIFIED evaluator (~/pave_verify/ws_fix) on copies of the run dirs.
# Originals are hashed before/after.   usage: rescore_fix.sh <episode_id> ...
WS="$HOME/pave_verify/ws_fix"
OUT="$HOME/pave_verify/criteria/rescore_fix"
LOG_DIR="$HOME/.local/state/pave/cli"
mkdir -p "$OUT/runs" "$LOG_DIR"
. /opt/ros/humble/setup.bash
. "$WS/install/setup.bash"
export ROS_LOCALHOST_ONLY=1
cd "$WS"
for EP in "$@"; do
    SRC="$HOME/.local/share/pave/runs/$EP"
    [ -d "$OUT/runs/$EP/rescore" ] && ls "$OUT/runs/$EP"/rescore/*/result.json >/dev/null 2>&1 && { echo "[skip] $EP"; continue; }
    rm -rf "$OUT/runs/$EP"
    (cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$OUT/$EP.sha_before"
    cp -a "$SRC" "$OUT/runs/$EP"
    LOG="$LOG_DIR/rescorefix_$(date +%H%M%S)_$EP.log"
    setsid ros2 launch ${RESCORE_LAUNCH:-pave_bringup rescore.launch.py} rescore_of:="$EP" bag_uri:="$OUT/runs/$EP/rosbag" \
        data_root:="$OUT" scoring_profile:=policies/scoring_profile.yaml > "$LOG" 2>&1 &
    LP=$!
    RES=""
    for i in $(seq 1 420); do
        RES="$(ls "$OUT/runs/$EP"/rescore/*/result.json 2>/dev/null | head -1)"
        [ -n "$RES" ] && break
        kill -0 "$LP" 2>/dev/null || break
        sleep 1
    done
    sleep 3
    kill -INT -- "-$LP" 2>/dev/null
    for j in $(seq 1 20); do kill -0 "$LP" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$LP" 2>/dev/null
    (cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$OUT/$EP.sha_after"
    cmp -s "$OUT/$EP.sha_before" "$OUT/$EP.sha_after" && same=unchanged || same=CHANGED
    echo "[rescore_fix] $EP result=${RES:+yes} after ${i}s original=$same"
done
echo RESCORE_DONE
