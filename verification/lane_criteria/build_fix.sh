#!/bin/bash
# Build the modified evaluator in a separate workspace (~/pave_verify/ws_fix). ~/PAVE is not touched.
#   = clone of the deployed tree (~/PAVE, ba902bc) + the changed files from the Windows working copy.
WIN="<WINDOWS_REPO_DIR>"
WS="$HOME/pave_verify/ws_fix"
. /opt/ros/humble/setup.bash
if [ ! -d "$WS/.git" ]; then
    git clone -q --no-hardlinks "$HOME/PAVE" "$WS" || exit 1
    for p in "$HOME/PAVE/src/"*; do n=$(basename "$p"); [ -e "$WS/src/$n" ] || cp -a "$p" "$WS/src/$n"; done
    cp -a "$HOME/PAVE/models" "$WS/models" 2>/dev/null
fi
cd "$WS" && git config core.fileMode false
for f in $(cd "$WIN" && git diff --name-only); do
    cp "$WIN/$f" "$WS/$f" && sed -i 's/\r$//' "$WS/$f"
done
echo "[build_fix] base=$(git log -1 --format='%h') changed files:"; git status --short
T0=$(date +%s)
colcon build --symlink-install --event-handlers console_cohesion- > "$WS/../ws_fix_build.log" 2>&1
RC=$?
echo "[build_fix] colcon rc=$RC in $(( $(date +%s) - T0 ))s; $(grep -E 'Summary|packages finished|failed' "$WS/../ws_fix_build.log" | tail -2 | tr '\n' ' ')"
