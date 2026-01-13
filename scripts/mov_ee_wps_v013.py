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
import copy
import json
import struct
import yaml
import datetime
import argparse

import rospy
import baxter_interface
import moveit_commander
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from sensor_msgs.msg import JointState
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
from moveit_msgs.msg import RobotTrajectory, RobotState
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest

try:
  USER_INPUT = raw_input
except NameError:
  USER_INPUT = input


# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """ Baxter waypoint runner with DLS (MoveIt compute_ik) IK or IKBiRRT motion planning
and repeatable playback.
"""


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

TESTSET_DIR = "/home/smerx/bags/dataset_session_001/"


# ARM = 'left'
# SESSION_NAME = "dataset_session_001" # + datetime.datetime.now().strftime("_%Y%m%d")
# BASE_ROOT = "/home/smerx/bags"
# POSE_FRAME = "base"
# IKBIRRT_PLANNER_ID = "IKBiRRT"
# ROS_NODE_NAME = "baxter_mov_ee_wps_v013"


## for reference
# ---------------------------------------------------------------------------
# JOINT ANGLES FOR INIT POSE
# ---------------------------------------------------------------------------
# JOINTANGLES_INIT = [1.7878546082804496, 1.727262367158976, -0.8260486542762953, -0.43603403895642884, -2.2975197250553783, 0.5050631744112725, 0.6638301859574128]

# ---------------------------------------------------------------------------
# JOINT ANGLES
# ---------------------------------------------------------------------------
# JOINTANGLE_NAMES = [
#     'left_e0',
#     'left_e1',
#     'left_s0',
#     'left_s1',
#     'left_w0',
#     'left_w1',
#     'left_w2'
# ]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def ensure_directory(path):
  if not os.path.isdir(path):
    os.makedirs(path)


class TestConfig:
  def __init__(self, config_path):
    if not os.path.isfile(config_path):
      sys.stderr.write("Config file not found: %s\n" % config_path)
      sys.exit(1)
    self.config_path = config_path
    with open(config_path, 'r') as f:
      cfg_data = json.load(f)
    self.test_name = cfg_data.get('test_name', 'unnamed_test')
    self.test_label = cfg_data.get('test_label', self.test_name)
    self.testrun_loop = cfg_data.get('testrun_loop', 1)
    self.waypoint_loop = cfg_data.get('waypoint_loop', 1)
    self.waypoints = cfg_data.get('waypoints', [])
    if not self.waypoints or not isinstance(self.waypoints, list):
      sys.stderr.write("No valid waypoints found in config: %s\n" % config_path)
      sys.exit(1)

  def expanded_waypoints(self):
    expanded = []
    for _ in range(self.waypoint_loop):
      expanded.extend(copy.deepcopy(self.waypoints))
    return expanded

class TestSession_Config:
  def __init__(self, session_dir):
    if not os.path.isdir(session_dir):
      sys.stderr.write("Test session directory not found: %s\n" % session_dir)
      sys.exit(1)
    self.session_dir = session_dir
    self.session_name = os.path.basename(os.path.normpath(session_dir))


    # init terminal print
    print("Loading test session from: %s" % session_dir)
    print("Session name: %s" % self.session_name)

    print("Available tests:")
  testsession = TestSession_Config(os.path.join(args.testsession_dir))





# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
  # input:
  parser = argparse.ArgumentParser(description=DESCRIPTION)
  parser.add_argument("--testsession_dir", default=TESTSET_DIR, help="Test session directory (e.g., /home/smerx/bags/dataset_session_001/")
  args = parser.parse_args(rospy.myargv()[1:])

  testsession = TestSession_Config(os.path.join(args.testsession_dir))







  use_ikbirrt = args.planner.lower() == 'ikbirrt'
  planner_label = 'ikbirrt' if use_ikbirrt else 'moveit_dls'

  if args.config:
    config_path = args.config
  else:
    test_dir = os.path.join(BASE_ROOT, SESSION_NAME, args.test_name)
    config_path = os.path.join(test_dir, "%s_config.json" % args.test_name)
  if not os.path.isfile(config_path):
    sys.stderr.write("Config not found: %s\n" % config_path)
    sys.exit(1)

  if use_ikbirrt:
    moveit_commander.roscpp_initialize(sys.argv)

  cfg = TestConfig(config_path)
  test_dir = os.path.dirname(os.path.abspath(cfg.config_path))
  ensure_directory(test_dir)

  rospy.init_node(ROS_NODE_NAME, anonymous=True)
  limb = baxter_interface.Limb(ARM)
  robot_enable = baxter_interface.RobotEnable()
  if not robot_enable.state().enabled:
    robot_enable.enable()

  move_group = None
  if use_ikbirrt:
    try:
      move_group = moveit_commander.MoveGroupCommander("%s_arm" % ARM)
      move_group.set_pose_reference_frame(POSE_FRAME)
      move_group.set_planner_id(IKBIRRT_PLANNER_ID)
      move_group.set_num_planning_attempts(5)
      move_group.set_planning_time(args.planning_time)
      try:
        move_group.set_max_velocity_scaling_factor(0.2)
        move_group.set_max_acceleration_scaling_factor(0.2)
      except AttributeError:
        pass
    except Exception as exc:
      sys.stderr.write("Failed to initialize MoveIt MoveGroup: %s\n" % exc)
      return

  joint_names = limb.joint_names()
  waypoint_list = cfg.expanded_waypoints()
  waypoint_count = len(waypoint_list)

  joint_sequence = None
  planned_trajectory = None

  for run_idx in range(1, cfg.testrun_loop + 1):
    bag_label = "%s_r%03d" % (cfg.test_label, run_idx)
    run_dir = os.path.join(test_dir, bag_label)
    ensure_directory(run_dir)
    logger = RunLogger(os.path.join(run_dir, "%s.log" % bag_label))
    logger.info("Starting run %s with %d waypoints (loop %d)" % (bag_label, waypoint_count, cfg.waypoint_loop))

    if use_ikbirrt:
      if planned_trajectory is None:
        for idx, wp in enumerate(waypoint_list):
          if not waypoint_within_workspace(wp):
            logger.warn("Waypoint %d appears outside nominal workspace: %s" % (idx + 1, wp))
            ans = USER_INPUT("Waypoint %d outside workspace. Continue anyway? [y/N]: " % (idx + 1))
            if ans.strip().lower() != 'y':
              logger.error("User aborted due to unreachable waypoint.")
              write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                            notes='Waypoint out of workspace', trajectory_file=None, planner=planner_label)
              return
        logger.info("Planning IKBiRRT trajectory through waypoint loop...")
        planned_trajectory = _plan_waypoints_with_ikbirrt(move_group, waypoint_list, limb, logger,
                                                          IKBIRRT_PLANNER_ID, args.planning_time)
        if planned_trajectory is None:
          write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                        notes='IKBiRRT planning failed', trajectory_file=None, planner=planner_label)
          return

      trajectory_file = os.path.join(run_dir, "%s_trajectory.yaml" % bag_label)
      save_moveit_trajectory(planned_trajectory, trajectory_file, IKBIRRT_PLANNER_ID, logger)

      if not execute_moveit_plan(move_group, planned_trajectory, logger):
        logger.error("Execution interrupted for run %s" % bag_label)
        write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                      notes='Execution interrupted', trajectory_file=trajectory_file, planner=planner_label)
        return

      write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='success',
                    notes='Executed IKBiRRT trajectory', trajectory_file=trajectory_file, planner=planner_label)
    else:
      if joint_sequence is None:
        joint_sequence = []
        logger.info("Computing IK using MoveIt DLS for waypoint loop...")
        for idx, wp in enumerate(waypoint_list):
          if not waypoint_within_workspace(wp):
            logger.warn("Waypoint %d appears outside nominal workspace: %s" % (idx + 1, wp))
            ans = USER_INPUT("Waypoint %d outside workspace. Continue anyway? [y/N]: " % (idx + 1))
            if ans.strip().lower() != 'y':
              logger.error("User aborted due to unreachable waypoint.")
              write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                            notes='Waypoint out of workspace', trajectory_file=None, planner=planner_label)
              return
          pose_st = make_pose_stamped(wp)
          logger.info("Waypoint %d pose: %s" % (idx + 1, wp))
          sol, src = solve_ik_with_fallback(limb, pose_st, logger)
          if sol is None:
            logger.error("IK failed at waypoint %d; aborting run %s" % (idx + 1, bag_label))
            write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                          notes='IK failed at waypoint %d' % (idx + 1), trajectory_file=None, planner=planner_label)
            return
          logger.info("IK success via %s" % src)
          joint_sequence.append(sol)

      trajectory_file = os.path.join(run_dir, "%s_trajectory.yaml" % bag_label)
      save_trajectory_yaml(joint_names, joint_sequence, trajectory_file, logger)

      if not play_joint_sequence(limb, joint_sequence, speed_ratio=0.2, logger=logger):
        logger.error("Execution interrupted for run %s" % bag_label)
        write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                      notes='Execution interrupted', trajectory_file=trajectory_file, planner=planner_label)
        return

      write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='success',
                    notes='Executed cached trajectory', trajectory_file=trajectory_file, planner=planner_label)
    logger.info("Run %s complete." % bag_label)

  rospy.loginfo("All runs complete.")


if __name__ == "__main__":
  try:
    main()
  except KeyboardInterrupt:
    pass
  finally:
    try:
      moveit_commander.roscpp_shutdown()
    except Exception:
      pass
