#!/bin/bash
# Offline re-evaluation of one run on a COPY (original run dir untouched).
#   usage: rescore_once.sh <episode_id> [scoring_profile_path relative to repo or absolute]
EP="$1"; PROFILE="${2:-policies/scoring_profile.yaml}"
REPO="$HOME/PAVE"
SRC="$HOME/.local/share/pave/runs/$EP"
TS="$(date +%Y%m%d_%H%M%S)"
WORK="$HOME/pave_verify/rescore_${TS}"
LOG_DIR="$HOME/.local/state/pave/cli"
mkdir -p "$WORK/runs" "$LOG_DIR"

. /opt/ros/humble/setup.bash
. "$REPO/install/setup.bash"
export ROS_LOCALHOST_ONLY=1
cd "$REPO"

echo "[rescore] $(date '+%F %T') ep=$EP profile=$PROFILE work=$WORK"
(cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/original_sha256_before.txt"
cp -a "$SRC" "$WORK/runs/$EP"

LOG="$LOG_DIR/rescore_${TS}_${EP}.log"
echo "[rescore] launch=${RESCORE_LAUNCH:-pave_bringup rescore.launch.py}"
setsid ros2 launch ${RESCORE_LAUNCH:-pave_bringup rescore.launch.py} \
    rescore_of:="$EP" bag_uri:="$WORK/runs/$EP/rosbag" \
    data_root:="$WORK" scoring_profile:="$PROFILE" > "$LOG" 2>&1 &
LP=$!
echo "[rescore] launch pid=$LP log=$LOG"

RES=""
for i in $(seq 1 240); do
    RES="$(ls "$WORK/runs/$EP"/rescore/*/result.json 2>/dev/null | head -1)"
    [ -n "$RES" ] && break
    kill -0 "$LP" 2>/dev/null || { echo "[rescore] launch exited early"; break; }
    sleep 1
done
echo "[rescore] result after ${i}s: ${RES:-none}"
sleep 3
kill -INT -- "-$LP" 2>/dev/null
for i in $(seq 1 20); do kill -0 "$LP" 2>/dev/null || break; sleep 1; done
kill -KILL -- "-$LP" 2>/dev/null

(cd "$SRC" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/original_sha256_after.txt"
if cmp -s "$WORK/original_sha256_before.txt" "$WORK/original_sha256_after.txt"; then
    echo "[rescore] original run dir unchanged (sha256 identical, $(wc -l < "$WORK/original_sha256_before.txt") files)"
else
    echo "[rescore] WARNING original run dir changed"
fi
echo "[rescore] work_dir=$WORK result=${RES:-none}"
