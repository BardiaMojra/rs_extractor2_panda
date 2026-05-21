#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Automated ROS test runner with resume + environment sourcing.

For each test:
  1. Move robot to initial position (mov_ee_init_pos.py)
  2. Start rosbag recording in a new terminal
  3. Execute mov_ee_wps.py with waypoint list
  4. Stop rosbag recording
  5. Repeat for N runs per test
If interrupted, resumes automatically from last successful run.
"""

import os
import time
import subprocess
import numpy as np
import datetime
import traceback
import re
import sys

# =============================================================================
# USER CONFIGURATION
# =============================================================================

TEST_PAIRS = {
    "test_001": np.array([[0.467657, 1.307929, 0.562434],
                          [0.467657, 0.914465, 0.562434]]),
    "test_002": np.array([[0.467657, 1.036327, 0.659581],
                          [0.467657, 1.036327, 0.178373]])
}

BAGS_DIR = "bags"
LOG_FILE = "run_log.txt"
N_RUNS_PER_TEST = 3

# Path to your ROS environment setup
ROS_SETUP_PATH = "/opt/ros/noetic/setup.bash"  # modify if needed

RECORD_TOPICS = "/joint_states /camera/color/camera_info /camera/depth/color/points /franka_state_controller/franka_states /tf /camera/color/image_raw"

RECORD_DELAY = 1.0
WAIT_AFTER_INIT = 2.0
WAIT_BETWEEN_RUNS = 2.0

# =============================================================================
# LOGGING
# =============================================================================


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = "[%s] %s" % (ts, msg)
    print(line)
    sys.stdout.flush()
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def run_ros_command(cmd_list):
    """Run a ROS command in a clean shell with setup sourced."""
    full_cmd = "bash -c 'source %s && %s'" % (
        ROS_SETUP_PATH, " ".join(cmd_list))
    return subprocess.call(full_cmd, shell=True)


def move_to_init_pos():
    log("Moving robot to initial position...")
    ret = run_ros_command(["rosrun", "rs_extractor2", "mov_ee_init_pos.py"])
    if ret != 0:
        raise RuntimeError("mov_ee_init_pos.py failed (exit %d)" % ret)
    log("Robot reached initial position.")


def start_rosbag_record(test_name, run_id):
    bag_name = "%s_%s.bag" % (test_name, run_id)
    bag_path = os.path.join(BAGS_DIR, bag_name)
    record_cmd = "rosbag record %s -O %s" % (RECORD_TOPICS, bag_path)
    full_cmd = "bash -c 'source %s && %s; exec bash'" % (
        ROS_SETUP_PATH, record_cmd)
    log("Starting rosbag recording: %s" % bag_name)
    return subprocess.Popen(["gnome-terminal", "--", "bash", "-c", full_cmd])


def stop_rosbag():
    log("Stopping rosbag recording...")
    os.system("pkill -f 'rosbag record'")
    time.sleep(1.0)


def run_mov_ee_wps(points):
    wp_str = str(points.tolist())
    cmd = ["rosrun", "rs_extractor2", "mov_ee_wps.py", wp_str]
    log("Executing mov_ee_wps with waypoints: %s" % wp_str)
    ret = run_ros_command(cmd)
    if ret != 0:
        raise RuntimeError("mov_ee_wps.py failed (exit %d)" % ret)
    log("mov_ee_wps execution complete.")

# =============================================================================
# RESUME LOGIC
# =============================================================================


def find_resume_point():
    if not os.path.exists(LOG_FILE):
        return None, None
    last_test, last_run = None, None
    with open(LOG_FILE, "r") as f:
        for line in f:
            m = re.search(r"✅ Completed run (r\d+) for (test_\d+)", line)
            if m:
                last_run = m.group(1)
                last_test = m.group(2)
    return last_test, last_run


def should_skip(test_name, run_idx, resume_test, resume_run):
    if resume_test is None:
        return False
    run_id = "r%03d" % run_idx
    if test_name < resume_test:
        return True
    if test_name == resume_test and run_id <= resume_run:
        return True
    return False

# =============================================================================
# MAIN LOOP
# =============================================================================


def main():
    if not os.path.exists(BAGS_DIR):
        os.makedirs(BAGS_DIR)

    resume_test, resume_run = find_resume_point()
    if resume_test:
        log("Resuming from %s %s" % (resume_test, resume_run))
    else:
        with open(LOG_FILE, "w") as f:
            f.write("=== ROS Test Run Log Started %s ===\n\n" %
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    for test_name, points in TEST_PAIRS.items():
        log("\n=== Running test: %s ===" % test_name)
        for run_idx in range(1, N_RUNS_PER_TEST + 1):
            run_id = "r%03d" % run_idx
            if should_skip(test_name, run_idx, resume_test, resume_run):
                continue

            try:
                log("Starting run %s for %s" % (run_id, test_name))
                move_to_init_pos()
                time.sleep(WAIT_AFTER_INIT)

                rosbag_proc = start_rosbag_record(test_name, run_id)
                time.sleep(1.0)

                run_mov_ee_wps(points)

                time.sleep(RECORD_DELAY)
                stop_rosbag()

                log("✅ Completed run %s for %s" % (run_id, test_name))
                time.sleep(WAIT_BETWEEN_RUNS)

            except Exception as e:
                log("❌ ERROR in %s run %s: %s" % (test_name, run_id, str(e)))
                log(traceback.format_exc())
                stop_rosbag()
                continue

        log("=== Finished all runs for %s ===" % test_name)

    log("\n✅ All tests completed successfully.")


# =============================================================================
# ENTRY
# =============================================================================
if __name__ == "__main__":
  main()
