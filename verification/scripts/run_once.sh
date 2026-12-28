#!/bin/bash
# One PAVE run from the CLI, same launch args as the GUI (environment.py PLATFORM_LAUNCH +
# platform_launch_args) and same env as launch_gui.sh.
#   usage: run_once.sh <template_id> <seed> [record=1]
TEMPLATE="$1"; SEED="$2"; RECORD="${3:-1}"; PARAMS_FILE="${4:-}"
PARAMS='{}'; [ -n "$PARAMS_FILE" ] && PARAMS="$(cat "$PARAMS_FILE")"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO_DIR:-$HOME/PAVE}"
DATA_ROOT="${DATA_ROOT_DIR:-$HOME/.local/share/pave}"
VIZ_ARG="${VIZ_ARG-viz_chase_resolution:=640x480}"
LOG_DIR="$HOME/.local/state/pave/cli"
TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
PLATFORM_LOG="$LOG_DIR/platform_${TS}_${TEMPLATE}_${SEED}.log"

. /opt/ros/humble/setup.bash
. "$REPO/install/setup.bash"
export ROS_LOCALHOST_ONLY=1
set -u
cd "$REPO"

echo "[run_once] $(date '+%F %T') template=$TEMPLATE seed=$SEED record=$RECORD params=$PARAMS"
echo "[run_once] HEAD=$(git log -1 --format=%h) dirty=$(git status --porcelain | wc -l)"
echo "[run_once] platform log: $PLATFORM_LOG"
echo "[run_once] start_map=${START_MAP:-<default>} extra_args=${EXTRA_ARGS:-<none>}"

setsid ros2 launch pave_bringup platform.launch.py \
    gui:=false lockstep:=true ${START_MAP:+map_name:=$START_MAP} \
    data_root:="$DATA_ROOT" log_level:=info \
    record_optional:=false $VIZ_ARG ${EXTRA_ARGS:-} \
    > "$PLATFORM_LOG" 2>&1 &
LAUNCH_PID=$!
echo "[run_once] launch pid=$LAUNCH_PID"

REC_FLAG=""; [ "$RECORD" = "1" ] && REC_FLAG="--record"
python3 "$HERE/drive_episode.py" --template "$TEMPLATE" --seed "$SEED" $REC_FLAG --params "$PARAMS" \
    > "$LOG_DIR/driver_${TS}.log" 2>&1 &
DRIVER_PID=$!
SHOWN=0
while kill -0 "$DRIVER_PID" 2>/dev/null; do
    N=$(wc -l < "$LOG_DIR/driver_${TS}.log"); [ "$N" -gt "$SHOWN" ] && { tail -n +$((SHOWN+1)) "$LOG_DIR/driver_${TS}.log"; SHOWN=$N; }
    if grep -q 'process has died' "$PLATFORM_LOG"; then
        echo "[run_once] ABORT: a platform node died -> $(grep 'process has died' "$PLATFORM_LOG" | head -1 | cut -c1-160)"
        kill "$DRIVER_PID" 2>/dev/null
        break
    fi
    sleep 1
done
wait "$DRIVER_PID"; DRIVER_RC=$?
tail -n +$((SHOWN+1)) "$LOG_DIR/driver_${TS}.log"

EP_ID="$(grep -o '"episode_id": "[^"]*"' "$LOG_DIR/driver_${TS}.log" | tail -1 | cut -d'"' -f4)"
if [ -n "$EP_ID" ]; then
    for i in $(seq 1 60); do
        [ -f "$DATA_ROOT/runs/$EP_ID/result.json" ] && break
        sleep 1
    done
    echo "[run_once] result.json present=$([ -f "$DATA_ROOT/runs/$EP_ID/result.json" ] && echo yes || echo no) after ${i}s"
    sleep 5   # let recorder/evaluator flush
fi

echo "[run_once] stopping platform (SIGINT to process group)"
kill -INT -- "-$LAUNCH_PID" 2>/dev/null
for i in $(seq 1 30); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 1; done
kill -TERM -- "-$LAUNCH_PID" 2>/dev/null; sleep 2; kill -KILL -- "-$LAUNCH_PID" 2>/dev/null
echo "[run_once] leftover ros procs: $(pgrep -fc 'ros2|pave_bringup|carla_bridge|evaluator_node|scenario_node' || true)"
echo "[run_once] driver_rc=$DRIVER_RC episode_id=$EP_ID run_dir=$DATA_ROOT/runs/$EP_ID"
exit "$DRIVER_RC"
