#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_run_suite.py
Runs and manages multiple ROS test sequences with resume capability.
Compatible with Python 2.7
"""


import os
import sys
import json
import time
import signal
import subprocess
from datetime import datetime

# --- Enforce UTF-8 for Python 2.7 ---
reload(sys)
sys.setdefaultencoding('utf-8')

# --- CONFIG ---
OUTPUT_DIR = "/home/smerx/bags"
LOG_FILE = os.path.join(OUTPUT_DIR, "test_run_log.json")
TRAJECTORIES_FILE = "/home/smerx/ros_ws/src/rs_extractor2/scripts/trajectories.json"

# --- HELPERS ---
def log(msg):
    """Timestamped log message"""
    timestamp = datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    print("%s %s" % (timestamp, msg))
    sys.stdout.flush()

def load_json(file_path):
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "r") as f:
        return json.load(f)

def save_json(data, file_path):
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)

def run_cmd_blocking(cmd):
    """Run command and wait for it to complete"""
    log("Running: %s" % cmd)
    ret = subprocess.call(cmd, shell=True)
    return ret == 0

def run_in_new_terminal(cmd):
    """Launch command in a new GNOME terminal and return Popen object"""
    full_cmd = "gnome-terminal -- bash -c '%s; exec bash'" % cmd
    log("Opening new terminal: %s" % cmd)
    return subprocess.Popen(full_cmd, shell=True, preexec_fn=os.setsid)

def kill_process(proc):
    """Terminate process and its group"""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        time.sleep(1)
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception as e:
        log("Warning: could not kill process: %s" % e)

# --- MAIN LOGIC ---
def move_to_initial():
    """Move robot arm to initial position"""
    log("Moving to initial position...")
    return run_cmd_blocking("rosrun rs_extractor2 mov_ee_init_pos.py")

def run_test(test_name, waypoints, run_idx, log_data):
    """Run a single test recording"""
    bag_name = "%s_r%03d.bag" % (test_name, run_idx)
    bag_path = os.path.join(OUTPUT_DIR, bag_name)

    # 1. Move to initial
    if not move_to_initial():
        log("ERROR: mov_ee_init_pos.py failed")
        log_data[test_name]["runs"][run_idx] = "failed"
        return

    # 2. Start rosbag recording
    rosbag_cmd = "rosbag record /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw -O %s" % bag_path
    record_proc = run_in_new_terminal(rosbag_cmd)
    time.sleep(3)

    # 3. Run waypoint movement
    wp_str = json.dumps(waypoints)
    move_cmd = "rosrun rs_extractor2 mov_ee_wps.py '%s'" % wp_str
    success = run_cmd_blocking(move_cmd)

    # 4. Stop recording
    kill_process(record_proc)

    # 5. Verify output
    bag_active = bag_path + ".active"
    if os.path.exists(bag_active):
        os.rename(bag_active, bag_path)

    if success and os.path.exists(bag_path):
        log("Test %s run %03d completed successfully" % (test_name, run_idx))
        log_data[test_name]["runs"][run_idx] = "success"
    else:
        log("ERROR: %s run %03d failed" % (test_name, run_idx))
        log_data[test_name]["runs"][run_idx] = "failed"

    save_json(log_data, LOG_FILE)

def initialize_log(trajectories):
    """Initialize log structure"""
    log_data = {}
    for name in trajectories.keys():
        log_data[name] = {"runs": {}, "last_run": None}
    return log_data

def prompt_resume_options():
    """Prompt user for resume choice"""
    print("\n=== Test Resume Options ===")
    print("1) Restart all tests")
    print("2) Resume incomplete tests")
    print("3) Retry failed tests")
    print("4) Retry both incomplete and failed tests")
    choice = raw_input("Select an option (1-4): ").strip()
    return choice

def main():
    log("Starting test run suite")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    trajectories = load_json(TRAJECTORIES_FILE)
    if not trajectories:
        log("ERROR: No trajectories found at %s" % TRAJECTORIES_FILE)
        sys.exit(1)

    log_data = load_json(LOG_FILE)
    if not log_data:
        log_data = initialize_log(trajectories)
        save_json(log_data, LOG_FILE)

    # Show log summary
    log("\nPrevious test statuses:")
    for tname, tdata in log_data.items():
        runs = tdata.get("runs", {})
        total = len(runs)
        successes = len([r for r in runs.values() if r == "success"])
        fails = len([r for r in runs.values() if r == "failed"])
        incompletes = len([r for r in runs.values() if r not in ["success", "failed"]])
        log("  %s — total: %d, success: %d, failed: %d, incomplete: %d" %
            (tname, total, successes, fails, incompletes))

    choice = prompt_resume_options()

    for test_name, waypoints in trajectories.items():
        if test_name not in log_data:
            log_data[test_name] = {"runs": {}, "last_run": None}

        runs = log_data[test_name]["runs"]
        run_indices = sorted(runs.keys())

        # Determine what to execute
        execute_runs = []
        if choice == "1":  # restart all
            execute_runs = range(1, 4)
        elif choice == "2":  # incomplete
            execute_runs = [r for r in range(1, 4) if str(r) not in runs or runs[str(r)] not in ["success", "failed"]]
        elif choice == "3":  # failed
            execute_runs = [int(r) for r, s in runs.items() if s == "failed"]
        elif choice == "4":  # both
            execute_runs = [r for r in range(1, 4) if str(r) not in runs or runs[str(r)] != "success"]
        else:
            log("Invalid selection. Exiting.")
            sys.exit(0)

        for run_idx in execute_runs:
            log("Starting %s run %03d ..." % (test_name, run_idx))
            run_test(test_name, waypoints, run_idx, log_data)
            time.sleep(2)

    log("All tests complete. Log saved to %s" % LOG_FILE)

if __name__ == "__main__":
    main()
# =============================================================================
