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
import yaml
import pdb
import datetime
import argparse


# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """ Call mov_ee run script for all tests in a test session
directory by passing the test session directory path. """

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
TESTSET_DIR = "/home/smerx/bags/dataset_session_001/"
MOV_EE_WPS_ACTIVE_PY = "/home/smerx/ros_ws/src/rs_extractor2/scripts/mov_ee_wps_v14.py"

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
class TestSession_Config:
  def __init__(self, session_dir):
    if not os.path.isdir(session_dir):
      sys.stderr.write("[ln:0067]>Test session directory not found: %s\n" % session_dir)
      sys.exit(1)
    self.session_dir = session_dir
    self.session_name = os.path.basename(os.path.normpath(session_dir))
    # init terminal print
    print("[ln:0072]>Loading test session from: %s" % session_dir)
    print("[ln:0073]>Session name: %s" % self.session_name)
    self.testnames_list = self.load_testnames_list()

  def load_testnames_list(self):
    print("[ln:0077]>Available tests:")
    testnames = []
    for entry in sorted(os.listdir(self.session_dir)):
      entry_path = os.path.join(self.session_dir, entry)
      if os.path.isdir(entry_path):
        if entry != "config":
          testnames.append(entry)
          print("  - %s" % entry)
    print("\n")
    return testnames

  def run_tests(self):
    for testname in self.testnames_list:
      self.run_test(testname)

  def run_test(self, testname):
    test_dir = os.path.join(self.session_dir, testname)
    test_config_path = os.path.join(test_dir, "%s_config.yaml" % testname)
    if not os.path.isfile(test_config_path):
      sys.stderr.write("Config file not found for test '%s': %s\n" % (testname, test_config_path))
      return
    print("[ln:0098]>Running test: %s" % testname)
    # excute " MOV_EE_WPS_ACTIVE_PY  --test_session_dir <test_dir> --test_name <testname>"
    cmd = "%s --testsession_dir %s --test_name %s" % (MOV_EE_WPS_ACTIVE_PY, self.session_dir, testname)
    print("[ln:0101]>Executing command: %s" % cmd)
    if EXECUTE_CMD_ENABLED:
      os.system(cmd)
    else:
      pass
    print("[ln:0106]>Finished test: %s\n" % testname)

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
  # input:
  parser = argparse.ArgumentParser(description=DESCRIPTION)
  parser.add_argument("--testsession_dir", default=TESTSET_DIR, \
    help="Test session directory (e.g., /home/smerx/bags/dataset_session_001/")
  parser.add_argument("--test_name", default=None)
  args = parser.parse_args()

  # init
  testsession = TestSession_Config(args.testsession_dir)

  # run tests
  if args.test_name is not None:
    testsession.run_test(args.test_name)
  else: # run all tests
    testsession.run_tests()

  # done
  print("[ln:0130]> Ran all tests.\n")
  # pdb.set_trace()

if __name__ == "__main__":
  main()
  print("[ln:0137]> End of main().\n")

# EOF
