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

import pdb

import ros

# Python 2/3 compatibility: raw_input exists in Py2, input in Py3
try:
    raw_input # type: ignore
except NameError:
    raw_input = input


# --- CONFIG ---
timestamp = datetime.now().strftime("[%Y_%m_%d]")
OUTPUT_DIR = "/home/smerx/bags/" + "session_" + timestamp
if not os.path.exists(OUTPUT_DIR):
  os.makedirs(OUTPUT_DIR)
TRAJ_FILE = "/home/smerx/ros_ws/src/rs_extractor2/scripts/trajectories.json"
LOG_FILE = os.path.join(OUTPUT_DIR, "test_run_log.txt")
RECORD_TOPICS = "/joint_states /camera/color/camera_info /camera/depth/color/points /franka_state_controller/franka_states /tf /camera/color/image_raw"
RUNS_PER_TEST = 3
# ====================================================

def log(msg):
  timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
  print("%s %s" % (timestamp, msg))
  sys.stdout.flush()

def read_trajectories():
  if not os.path.exists(TRAJ_FILE):
    log("ERROR: Trajectories file not found: %s" % TRAJ_FILE)
    sys.exit(1)
  with open(TRAJ_FILE, "r") as f:
    return json.load(f)

def read_log():
  if not os.path.exists(LOG_FILE):
    return {}
  data = {}
  with open(LOG_FILE, "r") as f:
    for line in f:
      parts = line.strip().split(",")
      if len(parts) == 4:
        test_name, run_id, status, timestamp = parts
        data.setdefault(test_name, {})[run_id] = status
  return data

def write_log(test_name, run_id, status):
  with open(LOG_FILE, "a") as f:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    f.write("%s,%s,%s,%s\n" % (test_name, run_id, status, timestamp))

def run_in_new_terminal(command):
  """Opens a new GNOME terminal and runs the given bash command."""
  full_cmd = 'gnome-terminal -- bash -c "%s; exec bash"' % command
  return subprocess.Popen(full_cmd, shell=True, preexec_fn=os.setsid)

def stop_process(proc):
  """Gracefully stop process (Ctrl+C equivalent)."""
  try:
    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    time.sleep(2)
    proc.terminate()
  except Exception as e:
    log("WARNING: Could not terminate process properly: %s" % str(e))
  return

def run_mov_ee_wps(waypoints):
  """Run mov_ee_wps.py with waypoint list passed as string."""
  cmd = [
    'rosrun',
    'rs_extractor2',
    'mov_ee_wps.py',
    str(waypoints)
  ]
  print("[ln:0088]> passing command %s" % str(cmd))
  ret = run_cmd_blocking(cmd)
  return ret


def choose_mode(log_data):
  log("\nPrevious test run summary:\n")
  for test, runs in sorted(log_data.items()):
    statuses = ", ".join(["%s:%s" % (r, s) for r, s in runs.items()])
    print("  %s => %s" % (test, statuses))
  print("\nChoose an option:")
  print("  1) Start over (clear log)")
  print("  2) Continue from last run")
  print("  3) Retry failed tests")
  print("  4) Retry failed + incomplete tests")
  choice = raw_input("\nEnter choice [1-4]: ").strip()
  if choice == "1":
    open(LOG_FILE, "w").close()
    return "restart"
  elif choice == "2":
    return "continue"
  elif choice == "3":
    return "retry_failed"
  elif choice == "4":
    return "retry_incomplete"
  else:
    print("Invalid input. Defaulting to continue.")
    return "continue"

def should_run_test(log_data, test_name, run_id, mode):
  status = log_data.get(test_name, {}).get(run_id)
  if mode == "restart":
    return True
  elif mode == "continue":
    return status is None
  elif mode == "retry_failed":
    return status == "FAILED"
  elif mode == "retry_incomplete":
    return status in (None, "FAILED", "INCOMPLETE")
  return False


def move_to_initial():
    """Move robot arm to initial position"""
    log("Moving to initial position...")
    return run_cmd_blocking("rosrun rs_extractor2 mov_ee_init_pos.py")


def run_cmd_blocking(cmd):
    """Run command and wait for it to complete"""
    log("Running: %s" % cmd)
    ret = subprocess.call(cmd, shell=True)
    return ret == 0

def stop_rosbag():
    """Stop any running rosbag record node"""
    log("Stopping rosbag recording ...")
    subprocess.call("rosnode kill /record_*", shell=True)
    time.sleep(3)

def kill_process(proc):
  # """Terminate process and its group"""
  # try:
  #   os.killpg(os.getpgid(proc.pid), signal.SIGINT)
  #   time.sleep(1)
  #   os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
  # except Exception as e:
  #   log("Warning: could not kill process: %s" % e)
  """Gracefully stop rosbag record"""
  try:
    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    time.sleep(5)
    proc.wait()
  except Exception as e:
    log("Warning: could not kill process: %s" % e)

  return

def main():
  log("=== Baxter Test Run Suite ===")
  trajectories = read_trajectories()
  log_data = read_log()
  mode = choose_mode(log_data)

  print('[ln:0159]>sorted(trajectories.items(): %s' % str(sorted(trajectories.items())))
  pdb.set_trace()

  for test_name, waypoints in sorted(trajectories.items()):
    for i in range(1, RUNS_PER_TEST + 1):
      run_id = "r%03d" % i
      if not should_run_test(log_data, test_name, run_id, mode):
        continue

      # 1. Move to initial
      if not move_to_initial():
        log("ERROR: mov_ee_init_pos.py failed")
        log_data[test_name]["runs"][i] = "failed"
        return

      bag_filename = "%s_%s.bag" % (test_name, run_id)
      bag_path = os.path.join(OUTPUT_DIR, bag_filename)
      rosbag_cmd = "rosbag record %s -O %s" % (RECORD_TOPICS, bag_path)

      log("Starting test %s run %s" % (test_name, run_id))

      # Start rosbag in new terminal
      # record_proc = run_in_new_terminal(rosbag_cmd)
      record_proc = subprocess.Popen(rosbag_cmd, preexec_fn=os.setsid)
      time.sleep(3)  # give recording time to start

      # Run motion waypoints
      # ret = run_mov_ee_wps(waypoints)
      # 3. Run waypoint movement
      wp_str = json.dumps(waypoints)
      move_cmd = "rosrun rs_extractor2 mov_ee_wps.py '%s'" % wp_str
      success = run_cmd_blocking(move_cmd)

      # Stop recording
      # stop_process(record_proc)
      # 4. Stop recording
      # kill_process(record_proc)
      stop_rosbag()
      # 5. Verify output
      bag_active = bag_path + ".active"
      if os.path.exists(bag_active):
        os.rename(bag_active, bag_path)
      time.sleep(2)

      if success and os.path.exists(bag_path):
        write_log(test_name, run_id, "SUCCESS")
        log("Test %s %s completed successfully." % (test_name, run_id))
      else:
        write_log(test_name, run_id, "FAILED")
        log("ERROR: Test %s %s failed." % (test_name, run_id))

      time.sleep(3)  # short break between runs

  log("=== All tests complete ===")

if __name__ == "__main__":
  main()
