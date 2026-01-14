#!/usr/bin/env python
"""
Baxter waypoint runner with DLS (MoveIt compute_ik) IK or IKBiRRT motion planning
and repeatable playback.

Usage:
  rosrun rs_extractor2 mov_ee_wps_v012.py test_001 [--planner {dls,ikbirrt}]

Looks for config at:
  <BASE_ROOT>/<SESSION_NAME>/<test_name>/<test_name>_config.json
Config format matches v009 (init_pose, test_name, testrun_loop, waypoint_loop, waypoints).
Computes IK once using MoveIt DLS (fallback to Baxter IK) or plans a MoveIt
trajectory with the IKBiRRT planner, saves the trajectory, and replays the same
motion for each testrun_loop without redoing planning.
Logs to both terminal and a per-run log file in the run directory.
"""

from __future__ import print_function

import os
import sys
import test
import yaml
import pdb
import datetime
import argparse


# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """ """

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
TESTSET_DIR = "/home/smerx/bags/dataset_session_001/"
TEST_NAME = "test_001"
# MOV_EE_WPS_ACTIVE_PY = "/home/smerx/ros_ws/src/rs_extractor2/scripts/mov_ee_wps_v14.py"

# TESTSET_DIR = None
# TEST_NAME = None

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
class Test_Config:
  def __init__(self, session_dir, test_name):
    if not os.path.isdir(session_dir):
      sys.stderr.write("[ln:0067]>Test session directory not found: %s\n" % session_dir)
      sys.exit(1)
    self.session_dir = session_dir
    self.session_name = os.path.basename(os.path.normpath(session_dir))
    # init terminal print
    print("[ln:0072]>Loading test session from: %s" % session_dir)
    print("[ln:0073]>Session name: %s" % self.session_name)
    self.test_name = test_name
    self.test_dir = os.path.join(self.session_dir, self.test_name)
    if not os.path.isdir(self.test_dir):
      sys.stderr.write("[ln:0080]>Test directory not found: %s\n" % self.test_dir)
      sys.exit(1)
    print("[ln:0083]>Loaded test: %s" % self.test_name)
    self.test_cfg_yaml_path = os.path.join(self.test_dir, self.test_name + "_config.yaml")
    self.test_cfg = self.load_yaml_obj(self.test_cfg_yaml_path)

    print("[ln:0090]>Loaded test config from: %s" % self.test_cfg_yaml_path)
    pdb.set_trace()

  def load_yaml_obj(self, yaml_path):
    with open(yaml_path, 'r') as yaml_file:
      test_obj = yaml.safe_load(yaml_file)
    self.init_pose = test_obj['init_pose']
    self.testrun_loop = test_obj['testrun_loop']
    self.test_name = test_obj['test_name']
    self.wp_pair = test_obj['wp_pair']
    self.wp1 = test_obj['wp1']
    self.wp2 = test_obj['wp2']
    self.waypoint_loop = test_obj['waypoint_loop']
    return test_obj

  def run_test(self):

    # init arm and ros node

    # prompt user: the arm will move to init pose and config. Proceed? (y/n)
    # if no, exit

    # move arm to init pose and config (blocking), use joint angles

    # prompt user:
    #  - test info: test name, testrun loop count, waypoint loop count, wp_pair, wp1.wp_name, wp2.wp_name
    #  - ros baxter joint trajectory record command with proper output path and filename
    #  - ros bag record command with proper output path and filename
    # proceed with test run? (y/n)
    # if no, exit
    # test_name: XXX| test_run_loop: N | waypoint_loop: M | wp_pair: P |
      # start ros bag record command (non-blocking)
      # start joint trajectory record command (non-blocking)
      # ready to run test. Press Enter to continue...
      # run test: loop
        # move to wp1 (blocking)
        # move to wp2 (blocking)
      # end loop

    # prompt user press Enter to continue with test run




    return

  def write_log(self):

    return

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
  # input:
  parser = argparse.ArgumentParser(description=DESCRIPTION)
  parser.add_argument("--testsession_dir", default=TESTSET_DIR, \
    help="Test session directory (e.g., /home/smerx/bags/dataset_session_001/")
  parser.add_argument("--test_name", default=TEST_NAME, \
    help="Specific test name to run, e.g., test_001. If not provided, exit.")
  args = parser.parse_args()
  if args.testsession_dir is None:
    print("[ln:0126]> Error: --testsession_dir argument is required.\n")
    sys.exit(1)
  if args.test_name is None:
    print("[ln:0129]> Error: --test_name argument is required.\n")
    sys.exit(1)



  # init
  test_cfg = Test_Config(args.testsession_dir, args.test_name)

  # run test
  test_cfg.run_test()
  test_cfg.write_log()

  # done
  print("[ln:0130]> Ran test %s in session %s.\n" % (args.test_name, args.testsession_dir))
  pdb.set_trace()

if __name__ == "__main__":
  main()
  print("[ln:0137]> End of main().\n")

# EOF
