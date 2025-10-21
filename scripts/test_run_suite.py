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
    raw_input  # type: ignore
except NameError:
    raw_input = input

# --- CONFIG ---
timestamp = datetime.now().strftime("[%Y_%m_%d]")
OUTPUT_DIR = "/home/smerx/bags/" + "session_" + timestamp
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
TRAJ_FILE = "/home/smerx/ros_ws/src/rs_extractor2/scripts/trajectories.json"
LOG_FILE = os.path.join(OUTPUT_DIR, "test_run_log.txt")
# RECORD_TOPICS = "/robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw"
RECORD_TOPICS = "/robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state  /camera/color/image_raw"
RUNS_PER_TEST = 3
ROS_SETUP = "source /opt/ros/melodic/setup.bash && source /home/smerx/ros_ws/devel/setup.bash"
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
  """Run command in a new terminal window."""
  full_cmd = 'gnome-terminal -- bash -i -c "%s && %s; exec bash"' % (ROS_SETUP, command)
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
  """Run shell command and wait for completion with ROS environment."""
  full_cmd = "bash -i -c '%s && %s'" % (ROS_SETUP, cmd)
  log("Running: %s" % cmd)
  ret = subprocess.call(full_cmd, shell=True)
  return ret == 0

def stop_rosbag():
  """Stop any running rosbag record node gracefully."""
  log("Stopping rosbag recording ...")
  stop_cmd = "bash -i -c '%s && rosnode list | grep record | xargs -r rosnode kill'" % ROS_SETUP
  subprocess.call(stop_cmd, shell=True)
  time.sleep(3)



# def start_rosbag_recording(output_filename, topics):
#   """Starts rosbag recording in a separate process."""
#   print("Starting rosbag recording to %s for topics: %s" % (output_filename, topics))
#   command = "rosbag record -O %s %s" % (output_filename, topics)
#   print("[ln:154]> command: %s" % command)
#   bag_process = subprocess.Popen(command, shell=True)
#   return bag_process

# def start_rosbag_recording(output_filename, topics):
#   log("Starting rosbag recording...")
#   command = "bash -c 'source /opt/ros/melodic/setup.bash && rosbag record %s -O %s'" % (topics, output_filename)
#   print("[DEBUG] Running command:", command)
#   bag_process = subprocess.Popen(command, shell=True, preexec_fn=os.setsid)
#   time.sleep(3)
#   return bag_process


# def start_rosbag_recording(output_filename, topics):
#   """Start rosbag recording detached from terminal."""
#   log("Starting rosbag recording...")
#   command = (
#     "bash -c 'source /opt/ros/melodic/setup.bash && "
#     "nohup rosbag record %s -O %s >/tmp/rosbag_%s.log 2>&1 & echo $!'" %
#     (topics, output_filename, os.path.basename(output_filename)))
#   print("[DEBUG] Running command:", command)
#   try:
#     pid_str = subprocess.check_output(command, shell=True).strip()
#     pid = int(pid_str)
#     if not pid:
#       log("ERROR: No PID returned for rosbag recording")
#     log("rosbag started with PID %d" % pid)
#     time.sleep(3)
#     return pid
#   except Exception as e:
#     log("Failed to start rosbag: %s" % e)
#     return None

def start_rosbag_recording(output_filename, topics):
  """Start rosbag recording in a new terminal (Melodic-safe)."""
  log("Starting rosbag recording...")
  command = (
    "source /opt/ros/melodic/setup.bash && "
    "rosbag record %s -O %s" % (topics, output_filename)
  )
  full_cmd = (
    "xterm -hold -e 'bash -i -c \"%s\"'" % command
  )
  print("[DEBUG] Launching:", full_cmd)
  proc = subprocess.Popen(full_cmd, shell=True, preexec_fn=os.setsid)
  time.sleep(3)
  return proc


# def stop_rosbag_recording(bag_process):
#   """Stops the rosbag recording process."""
#   if bag_process:
#     print("Stopping rosbag recording...")
#     # Send SIGINT (Ctrl+C) to the rosbag process
#     bag_process.send_signal(signal.SIGINT)
#     try:
#       bag_process.wait(timeout=5)  # Wait for the process to terminate gracefully
#       print("Rosbag recording stopped successfully.")
#     except subprocess.TimeoutExpired:
#       print("Rosbag process did not terminate gracefully, forcing termination.")
#       bag_process.kill()
#   else:
#     print("No rosbag recording process found to stop.")

# def stop_rosbag(pid):
#   """Gracefully stop rosbag process by PID"""
#   try:
#     log("Stopping rosbag (PID %d) ..." % pid)
#     os.kill(pid, signal.SIGINT)
#     time.sleep(5)
#   except Exception as e:
#     log("Warning: could not stop rosbag: %s" % e)

def stop_rosbag(proc):
  """Gracefully stop rosbag recording."""
  try:
    log("Stopping rosbag recording …")
    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    time.sleep(5)
  except Exception as e:
    log("Warning: could not stop rosbag: %s" % e)

def main():
  log("=== Baxter Test Run Suite ===")
  trajectories = read_trajectories()
  log_data = read_log()
  mode = choose_mode(log_data)
  bag_process = None
  for test_name, waypoints in sorted(trajectories.items()):
    for i in range(1, RUNS_PER_TEST + 1):
      run_id = "r%03d" % i
      if not should_run_test(log_data, test_name, run_id, mode):
        continue

      if not move_to_initial():
        log("ERROR: mov_ee_init_pos.py failed")
        write_log(test_name, run_id, "FAILED")
        continue

      bag_filename = "%s_%s.bag" % (test_name, run_id)
      bag_path = os.path.join(OUTPUT_DIR, bag_filename)
      # rosbag_cmd = "rosbag record %s -O %s" % (RECORD_TOPICS, bag_path)


      # rosbag_cmd = "rosbag record %s -O %s" % (RECORD_TOPICS, bag_path)

      # --- start rosbag recording ---
      log("Starting rosbag recording ...")

      # method 1
      # record_proc = subprocess.Popen(
      #   ["bash", "-c", "nohup %s >/dev/null 2>&1 & echo $!" % rosbag_cmd],
      #   stdout=subprocess.PIPE,
      #   stderr=subprocess.PIPE)

      # method 2
      # rosbag_cmd = "rosbag record %s -O %s" % (RECORD_TOPICS, bag_path)
      # full_cmd = 'gnome-terminal --disable-factory -- bash -c "%s; exec bash"' % rosbag_cmd
      # rosbag_process = subprocess.Popen(['rosbag', 'record', RECORD_TOPICS, '-O', bag_path])

      # method 3
      print("[ln:212]> bag_path: %s" % bag_path)
      print("[ln:213]> RECORD_TOPICS: %s" % RECORD_TOPICS)
      # pdb.set_trace()
      # bag_process = start_rosbag_recording(output_filename=bag_path, topics=RECORD_TOPICS)
      rosbag_pid = start_rosbag_recording(output_filename=bag_path, topics=RECORD_TOPICS)
      # record_proc = subprocess.Popen(full_cmd, shell=True, preexec_fn=os.setsid)
      time.sleep(3)

      log("Starting test %s run %s" % (test_name, run_id))
      wp_str = json.dumps(waypoints)
      move_cmd = "rosrun rs_extractor2 mov_ee_wps.py '%s'" % wp_str
      success = run_cmd_blocking(move_cmd)


      # Stop rosbag recording
      # # Find the rosbag record node and kill it
      # list_cmd = subprocess.Popen("bash -i -c '%s && rosnode list'" % ROS_SETUP, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
      # try:
      #   stdout_data, _ = list_cmd.communicate(timeout=5)
      # except subprocess.TimeoutExpired:
      #   list_cmd.kill()
      #   stdout_data, _ = list_cmd.communicate()
      # list_output = stdout_data.decode() if stdout_data else ""
      # for line in list_output.split('\n'):
      #   if line.startswith('/record_'):
      #     os.system("rosnode kill %s" % line)
      #     break
      # rosbag_process.wait() # Wait for the process to terminate
      # os.killpg(os.getpgid(record_proc.pid), signal.SIGINT)
      # # stop_rosbag()
      # try:
      #   os.killpg(os.getpgid(record_proc.pid), signal.SIGINT)
      # except Exception:
      #   pass

      # stop_rosbag_recording(bag_process)
      stop_rosbag(rosbag_pid)


      bag_active = bag_path + ".active"
      if os.path.exists(bag_active):
        os.rename(bag_active, bag_path)
      time.sleep(2)



      # if success and os.path.exists(bag_path):
      #   write_log(test_name, run_id, "SUCCESS")
      #   log("Test %s %s completed successfully." % (test_name, run_id))
      # else:
      #   write_log(test_name, run_id, "FAILED")
      #   log("ERROR: Test %s %s failed." % (test_name, run_id))

      time.sleep(3)

  log("=== All tests complete ===")


if __name__ == "__main__":
  main()
