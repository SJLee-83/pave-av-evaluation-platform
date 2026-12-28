#!/bin/bash
S="<REPO_DIR>/verification/lane_criteria"
OUT="$HOME/pave_verify/criteria/recheck"
mkdir -p "$OUT"
EPS=$(for d in ~/.local/share/pave/runs/*suddenleadbrake* ~/.local/share/pave/runs/*lapdrive*; do [ -f "$d/result.json" ] && basename "$d"; done)
bash "$S/py.sh" "$S/recheck_2b.py" "$OUT/recheck_2b.json" $EPS > "$OUT/recheck_2b.txt" 2>&1
cat "$OUT/recheck_2b.txt"
