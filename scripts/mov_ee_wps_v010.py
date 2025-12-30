#!/usr/bin/env python
"""
Baxter waypoint runner with DLS (MoveIt compute_ik) IK and repeatable joint playback.

Usage:
  rosrun rs_extractor2 mov_ee_wps_v010.py test_001

Looks for config at:
  <BASE_ROOT>/<SESSION_NAME>/<test_name>/<test_name>_config.json
Config format matches v009 (init_pose, test_name, testrun_loop, waypoint_loop, waypoints).
Computes IK once using MoveIt DLS (fallback to Baxter IK), saves trajectory,
and replays the same joint sequence for each testrun_loop without redoing IK.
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
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from sensor_msgs.msg import JointState
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest

try:
  USER_INPUT = raw_input
except NameError:
  USER_INPUT = input


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ARM = 'left'
SESSION_NAME = "dataset_session_001"
BASE_ROOT = "/home/smerx/bags"
POSE_FRAME = "base"


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def ensure_directory(path):
  if not os.path.isdir(path):
    os.makedirs(path)


def waypoint_within_workspace(pose_dict):
  pos = pose_dict['position']
  x_ok = 0.2 <= pos['x'] <= 0.9
  y_ok = -0.8 <= pos['y'] <= 0.8
  z_ok = 0.0 <= pos['z'] <= 1.0
  return x_ok and y_ok and z_ok


class TestConfig(object):
  REQUIRED_FIELDS = ('init_pose', 'test_name', 'testrun_loop', 'waypoint_loop', 'waypoints')

  def __init__(self, path):
    self.config_path = path
    with open(path, 'r') as f:
      data = json.load(f)
    missing = [k for k in self.REQUIRED_FIELDS if k not in data]
    if missing:
      raise ValueError("Missing keys %s in %s" % (missing, path))
    self.init_pose = data['init_pose']
    self.test_name = data['test_name']
    self.testrun_loop = int(data['testrun_loop'])
    self.waypoint_loop = int(data['waypoint_loop'])
    self.waypoints = data['waypoints']
    if self.testrun_loop <= 0 or self.waypoint_loop <= 0:
      raise ValueError("testrun_loop and waypoint_loop must be > 0")
    if not isinstance(self.waypoints, list) or not self.waypoints:
      raise ValueError("waypoints must be a non-empty list")

  @property
  def test_label(self):
    if self.test_name.startswith('test_'):
      suffix = self.test_name.split('test_', 1)[1]
      if suffix:
        return 't%s' % suffix
    digits = ''.join(ch for ch in self.test_name if ch.isdigit())
    return 't%s' % digits if digits else 't%s' % self.test_name

  def expanded_waypoints(self):
    expanded = []
    for _ in range(self.waypoint_loop):
      expanded.extend(copy.deepcopy(self.waypoints))
    return expanded


class RunLogger(object):
  def __init__(self, path):
    self.path = path
    ensure_directory(os.path.dirname(path))
    self.colors = {
      "INFO": "\033[1;34m",   # bold blue
      "WARN": "\033[1;33m",   # bold yellow
      "ERROR": "\033[1;31m",  # bold red
    }
    self.reset = "\033[0m"

  def _write(self, level, msg):
    stamp = datetime.datetime.now().isoformat()
    line = "[%s] %s %s\n" % (stamp, level, msg)
    color = self.colors.get(level, "")
    reset = self.reset if color else ""
    sys.stdout.write("%s%s%s" % (color, line, reset))
    sys.stdout.flush()
    with open(self.path, 'a') as f:
      f.write(line)

  def info(self, msg):
    self._write("INFO", msg)

  def warn(self, msg):
    self._write("WARN", msg)

  def error(self, msg):
    self._write("ERROR", msg)


def make_pose_stamped(pose_dict):
  pos = pose_dict['position']
  ori = pose_dict['orientation']
  ps = PoseStamped()
  ps.header.stamp = rospy.Time.now()
  ps.header.frame_id = POSE_FRAME
  ps.pose = Pose(position=Point(x=pos['x'], y=pos['y'], z=pos['z']),
                 orientation=Quaternion(x=ori['x'], y=ori['y'], z=ori['z'], w=ori['w']))
  return ps


def solve_ik_moveit(limb, pose_st, logger):
  try:
    rospy.wait_for_service("compute_ik", 2.0)
  except rospy.ROSException as e:
    logger.warn("MoveIt compute_ik unavailable: %s" % e)
    return None

  req = GetPositionIKRequest()
  req.ik_request.group_name = "%s_arm" % ARM
  req.ik_request.ik_link_name = "%s_gripper" % ARM
  req.ik_request.pose_stamped = pose_st
  req.ik_request.timeout = rospy.Duration(0.5)
  req.ik_request.attempts = 5
  current = limb.joint_angles()
  req.ik_request.robot_state.joint_state.name = list(current.keys())
  req.ik_request.robot_state.joint_state.position = [current[n] for n in req.ik_request.robot_state.joint_state.name]

  try:
    resp = rospy.ServiceProxy("compute_ik", GetPositionIK)(req)
  except (rospy.ServiceException, rospy.ROSException) as e:
    logger.warn("MoveIt IK call failed: %s" % e)
    return None

  if resp.error_code.val != resp.error_code.SUCCESS:
    logger.warn("MoveIt IK failed code=%s" % resp.error_code.val)
    return None

  sol_js = resp.solution.joint_state
  sol_dict = dict(zip(sol_js.name, sol_js.position))
  ordered = {}
  for n in limb.joint_names():
    if n in sol_dict:
      ordered[n] = sol_dict[n]
  return ordered if ordered else None


def solve_ik_baxter(limb, pose_st, logger):
  ns = "ExternalTools/%s/PositionKinematicsNode/IKService" % ARM
  try:
    rospy.wait_for_service(ns, 2.0)
  except rospy.ROSException as e:
    logger.warn("Baxter IK unavailable: %s" % e)
    return None

  iksvc = rospy.ServiceProxy(ns, SolvePositionIK)
  ikreq = SolvePositionIKRequest()
  ikreq.pose_stamp = [pose_st]
  ikreq.seed_mode = ikreq.SEED_CURRENT
  current = limb.joint_angles()
  seed = JointState()
  seed.name = list(current.keys())
  seed.position = [current[n] for n in seed.name]
  ikreq.seed_angles = [seed]

  try:
    resp = iksvc(ikreq)
  except (rospy.ServiceException, rospy.ROSException) as e:
    logger.warn("Baxter IK call failed: %s" % e)
    return None

  resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
  if not resp.isValid or resp_seeds[0] == resp.RESULT_INVALID:
    logger.warn("Baxter IK returned invalid for pose.")
    return None

  return dict(zip(resp.joints[0].name, resp.joints[0].position))


def solve_ik_with_fallback(limb, pose_st, logger):
  sol = solve_ik_moveit(limb, pose_st, logger)
  if sol:
    return sol, "moveit_dls"
  sol = solve_ik_baxter(limb, pose_st, logger)
  if sol:
    return sol, "baxter_ik"

  pos = pose_st.pose.position
  fallback = copy.deepcopy(pose_st)
  fallback.pose.position.x = min(max(pos.x, 0.3), 0.8)
  fallback.pose.position.y = min(max(pos.y, -0.6), 0.6)
  fallback.pose.position.z = min(max(pos.z, 0.1), 0.8)
  if (fallback.pose.position.x, fallback.pose.position.y, fallback.pose.position.z) != (pos.x, pos.y, pos.z):
    logger.warn("Retrying IK with clipped pose (sim reachability).")
    sol = solve_ik_moveit(limb, fallback, logger)
    if sol:
      return sol, "moveit_dls_clipped"
    sol = solve_ik_baxter(limb, fallback, logger)
    if sol:
      return sol, "baxter_ik_clipped"

  return None, "failed"


def save_trajectory_yaml(joint_names, joint_points, path, logger):
  data = {'joint_names': joint_names, 'points': joint_points}
  with open(path, 'w') as f:
    yaml.dump(data, f, default_flow_style=False)
  logger.info("Saved trajectory to %s" % path)


def write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count, status, notes, trajectory_file):
  log_path = os.path.join(run_dir, "%s_run.log" % bag_label)
  data = {
    'timestamp': datetime.datetime.now().isoformat(),
    'test_name': test_cfg.test_name,
    'test_label': test_cfg.test_label,
    'run_index': run_idx,
    'run_label': bag_label,
    'status': status,
    'notes': notes,
    'waypoint_loop': test_cfg.waypoint_loop,
    'waypoint_count': waypoint_count,
    'testrun_loop': test_cfg.testrun_loop,
    'trajectory_file': trajectory_file+".csv",
  }
  with open(log_path, 'w') as f:
    yaml.safe_dump(data, f, default_flow_style=False)
  return log_path


def play_joint_sequence(limb, joint_sequence, speed_ratio, logger):
  limb.set_joint_position_speed(speed_ratio)
  for idx, joints in enumerate(joint_sequence):
    logger.info("Executing waypoint %d/%d" % (idx + 1, len(joint_sequence)))
    limb.move_to_joint_positions(joints, timeout=10.0, threshold=baxter_interface.settings.JOINT_ANGLE_TOLERANCE)
    if rospy.is_shutdown():
      return False
  return True


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
  parser = argparse.ArgumentParser(description="Baxter DLS IK waypoint runner (v010)")
  parser.add_argument("test_name", help="Test name (e.g., test_001)")
  parser.add_argument("--config", help="Override path to test config JSON")
  args = parser.parse_args(rospy.myargv()[1:])

  if args.config:
    config_path = args.config
  else:
    test_dir = os.path.join(BASE_ROOT, SESSION_NAME, args.test_name)
    config_path = os.path.join(test_dir, "%s_config.json" % args.test_name)
  if not os.path.isfile(config_path):
    sys.stderr.write("Config not found: %s\n" % config_path)
    sys.exit(1)

  cfg = TestConfig(config_path)
  test_dir = os.path.dirname(os.path.abspath(cfg.config_path))
  ensure_directory(test_dir)

  rospy.init_node("baxter_mov_ee_wps_v010")
  limb = baxter_interface.Limb(ARM)
  robot_enable = baxter_interface.RobotEnable()
  if not robot_enable.state().enabled:
    robot_enable.enable()

  joint_names = limb.joint_names()
  waypoint_list = cfg.expanded_waypoints()
  waypoint_count = len(waypoint_list)

  joint_sequence = None

  for run_idx in range(1, cfg.testrun_loop + 1):
    bag_label = "%s_r%03d" % (cfg.test_label, run_idx)
    run_dir = os.path.join(test_dir, bag_label)
    traj_dir = os.path.join(run_dir, bag_label + "traj")
    ensure_directory(run_dir)
    logger = RunLogger(os.path.join(run_dir, "%s.log" % bag_label))
    logger.info("Starting run %s with %d waypoints (loop %d)" % (bag_label, waypoint_count, cfg.waypoint_loop))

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
                          notes='Waypoint out of workspace', trajectory_file=traj_dir)
            return
        pose_st = make_pose_stamped(wp)
        logger.info("Waypoint %d pose: %s" % (idx + 1, wp))
        sol, src = solve_ik_with_fallback(limb, pose_st, logger)
        if sol is None:
          logger.error("IK failed at waypoint %d; aborting run %s" % (idx + 1, bag_label))
          write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                        notes='IK failed at waypoint %d' % (idx + 1), trajectory_file=traj_dir)
          return
        logger.info("IK success via %s" % src)
        joint_sequence.append(sol)

    trajectory_file = os.path.join(run_dir, "%s_trajectory.yaml" % bag_label)
    save_trajectory_yaml(joint_names, joint_sequence, trajectory_file, logger)

    if not play_joint_sequence(limb, joint_sequence, speed_ratio=0.2, logger=logger):
      logger.error("Execution interrupted for run %s" % bag_label)
      write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='failed',
                    notes='Execution interrupted', trajectory_file=trajectory_file)
      return

    write_run_log(run_dir, bag_label, cfg, run_idx, waypoint_count, status='success',
                  notes='Executed cached trajectory', trajectory_file=trajectory_file)
    logger.info("Run %s complete." % bag_label)

  rospy.loginfo("All runs complete.")


if __name__ == "__main__":
  try:
    main()
  except KeyboardInterrupt:
    pass
