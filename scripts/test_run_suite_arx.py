#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Automated ROS test run suite (Python 2.7 UTF-8 safe)

This script:
 - Loads trajectories from a JSON file (name → waypoints)
 - For each test trajectory:
     1. Moves robot to initial position
     2. Starts rosbag recording in a new terminal
     3. Executes waypoint motion
     4. Stops rosbag recording
     5. Repeats N times per test
"""

import os
import sys
import json
import time
import subprocess

# ----------------------------------------------------------------- UTF-8 fix
reload(sys)
sys.setdefaultencoding('utf-8')

# ----------------------------------------------------------------- Parameters
TRAJECTORY_FILE = "trajectories.json"
BAGS_DIR = "/home/smerx/bags"
NUM_REPEATS = 3  # recordings per test
SLEEP_AFTER_INIT = 2
SLEEP_AFTER_MOVE = 2

# ----------------------------------------------------------------- Utilities
def log(msg):
    """Safe print for UTF-8"""
    try:
        sys.stdout.write(msg + "\n")
        sys.stdout.flush()
    except Exception:
        sys.stdout.write((msg.decode('utf-8', 'ignore') if isinstance(msg, str) else str(msg)) + "\n")

def run_cmd_blocking(cmd):
    """Run a command and wait until it completes"""
    log("▶️  Running: %s" % cmd)
    ret = os.system(cmd)
    if ret != 0:
        log("⚠️  Command failed: %s" % cmd)
    return ret

def run_in_new_terminal(cmd):
    """Open a new gnome-terminal and run a command"""
    full_cmd = "gnome-terminal -- bash -c '%s; exec bash'" % cmd
    log("🖥️  Opening new terminal: %s" % full_cmd)
    return subprocess.Popen(full_cmd, shell=True)

def kill_rosbag():
    """Terminate all active rosbag record processes"""
    log("🛑  Stopping rosbag record ...")
    os.system("pkill -f 'rosbag record'")

# ----------------------------------------------------------------- Main logic
def main():
    if not os.path.exists(TRAJECTORY_FILE):
        log("❌ Trajectory file not found: %s" % TRAJECTORY_FILE)
        sys.exit(1)

    with open(TRAJECTORY_FILE, "r") as f:
        trajectories = json.load(f)

    if not os.path.exists(BAGS_DIR):
        os.makedirs(BAGS_DIR)

    for test_name, waypoints in trajectories.items():
        log("=== Starting test: %s ===" % test_name)

        for repeat_idx in range(1, NUM_REPEATS + 1):
            repeat_tag = "r%03d" % repeat_idx
            bag_name = "%s_%s.bag" % (test_name, repeat_tag)
            bag_path = os.path.join(BAGS_DIR, bag_name)

            # 1️⃣ Move to initial position
            run_cmd_blocking("rosrun rs_extractor2 mov_ee_init_pos.py")
            time.sleep(SLEEP_AFTER_INIT)

            # 2️⃣ Start rosbag recording
            rosbag_cmd = (
                "rosbag record /robot/joint_states "
                "/camera/color/camera_info /camera/depth/color/points "
                "/robot/limb/left/endpoint_state /tf /camera/color/image_raw "
                "-O %s" % bag_path
            )
            record_proc = run_in_new_terminal(rosbag_cmd)
            time.sleep(3)

            # 3️⃣ Execute waypoint motion
            cmd_wp = "rosrun rs_extractor2 mov_ee_wps.py '%s'" % json.dumps(waypoints)
            run_cmd_blocking(cmd_wp)
            time.sleep(SLEEP_AFTER_MOVE)

            # 4️⃣ Stop recording
            kill_rosbag()
            time.sleep(2)

        log("✅ Completed all repeats for %s\n" % test_name)

    log("🎯 All tests completed successfully.")

# -----------------------------------------------------------------
if __name__ == "__main__":
    main()
