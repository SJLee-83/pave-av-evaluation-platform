#!/bin/bash
# Run a python script with the PAVE ROS env sourced.  usage: py.sh <script.py> [args...]
. /opt/ros/humble/setup.bash
. "$HOME/PAVE/install/setup.bash"
export ROS_LOCALHOST_ONLY=1
exec python3 "$@"
