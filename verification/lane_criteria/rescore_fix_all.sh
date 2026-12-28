#!/bin/bash
S="<REPO_DIR>/verification/lane_criteria"
EPS=$(for d in ~/.local/share/pave/runs/*suddenleadbrake* ~/.local/share/pave/runs/*lapdrive*; do [ -f "$d/result.json" ] && basename "$d"; done)
bash "$S/rescore_fix.sh" $EPS
bash "$S/py.sh" "$S/compare_rescore_fix.py" | tee "$HOME/pave_verify/criteria/rescore_fix/compare.txt"
