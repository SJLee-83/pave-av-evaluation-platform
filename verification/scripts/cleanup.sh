#!/bin/bash
# Stop leftover PAVE CLI processes (only ones started by these scripts / ros2 launch).
pkill -INT -f 'drive_episode.py' 2>/dev/null
pkill -INT -f 'ros2 launch pave_bringup' 2>/dev/null
pkill -INT -f 'run_once.sh' 2>/dev/null
sleep 5
pkill -KILL -f 'drive_episode.py|ros2 launch pave_bringup|run_once.sh' 2>/dev/null
for n in bridge_node scenario_node evaluator_node planning_control_node perception_lidar perception_cam fusion_bev rosbag2 'ros2 bag'; do pkill -KILL -f "$n" 2>/dev/null; done
sleep 1
echo "leftover: $(pgrep -fa 'ros2|bridge_node|scenario_node|evaluator_node|planning_control|perception' | grep -v pgrep | wc -l)"
ls -d ~/.local/share/pave/runs/*/ | while read d; do
  [ -f "$d/result.json" ] && s=complete || s=INCOMPLETE; echo "$s $(basename "$d")"; done
