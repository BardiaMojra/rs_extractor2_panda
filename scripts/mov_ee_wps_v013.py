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

ARM = 'left'
SESSION_NAME = "dataset_session_001" # + datetime.datetime.now().strftime("_%Y%m%d")
BASE_ROOT = "/home/smerx/bags"
POSE_FRAME = "base"
IKBIRRT_PLANNER_ID = "IKBiRRT"
ROS_NODE_NAME = "baxter_mov_ee_wps_v013"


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


def _robot_state_from_joints(joint_dict, order=None):
  state = RobotState()
  if order:
    state.joint_state.name = list(order)
  else:
    state.joint_state.name = list(joint_dict.keys())
  state.joint_state.position = [joint_dict[n] for n in state.joint_state.name]
  return state


def _unpack_moveit_plan(plan_result):
  plan = None
  success = False
  error_code = None

  if isinstance(plan_result, tuple) and len(plan_result) == 4:
    success, plan, _, error_code = plan_result
  else:
    plan = plan_result
    success = plan is not None

  if not success or not plan or not getattr(plan, 'joint_trajectory', None) or not plan.joint_trajectory.points:
    return None, error_code
  return plan, error_code


def _plan_single_waypoint(move_group, pose_st, start_joints, planner_id, logger):
  try:
    move_group.set_planner_id(planner_id)
    move_group.set_start_state(_robot_state_from_joints(start_joints, move_group.get_active_joints()))
    move_group.set_pose_target(pose_st.pose, end_effector_link="%s_gripper" % ARM)
    result = move_group.plan()
  except Exception as e:
    logger.error("MoveIt planning call failed: %s" % e)
    move_group.clear_pose_targets()
    return None

  move_group.clear_pose_targets()
  plan, error_code = _unpack_moveit_plan(result)
  if plan is None:
    logger.warn("MoveIt returned no plan (error: %s)" % getattr(error_code, 'val', error_code))
    return None
  return plan


def _plan_waypoints_with_ikbirrt(move_group, waypoint_list, limb, logger, planner_id, planning_time):
  move_group.set_planning_time(planning_time)
  current_joints = limb.joint_angles()
  plans = []

  for idx, wp in enumerate(waypoint_list):
    pose_st = make_pose_stamped(wp)
    logger.info("Planning waypoint %d pose: %s" % (idx + 1, wp))
    plan = _plan_single_waypoint(move_group, pose_st, current_joints, planner_id, logger)
    if plan is None:
      logger.error("IKBiRRT planning failed at waypoint %d" % (idx + 1))
      return None
    plans.append(plan)
    end_joints = dict(zip(plan.joint_trajectory.joint_names, plan.joint_trajectory.points[-1].positions))
    if end_joints:
      current_joints = end_joints

  if not plans:
    logger.error("No plans generated with IKBiRRT.")
    return None

  combined = RobotTrajectory()
  combined.joint_trajectory.joint_names = plans[0].joint_trajectory.joint_names
  time_offset = rospy.Duration(0.0)
  for seg in plans:
    for pt in seg.joint_trajectory.points:
      new_pt = copy.deepcopy(pt)
      new_pt.time_from_start += time_offset
      combined.joint_trajectory.points.append(new_pt)
    if seg.joint_trajectory.points:
      time_offset = combined.joint_trajectory.points[-1].time_from_start
  return combined


def execute_moveit_plan(move_group, trajectory, logger):
  try:
    success = move_group.execute(trajectory, wait=True)
    move_group.stop()
    move_group.clear_pose_targets()
  except Exception as e:
    logger.error("MoveIt execution failed: %s" % e)
    return False

  if not success:
    logger.error("MoveIt execute returned False.")
    return False
  return True


def save_trajectory_yaml(joint_names, joint_points, path, logger):
  data = {'joint_names': joint_names, 'points': joint_points}
  with open(path, 'w') as f:
    yaml.dump(data, f, default_flow_style=False)
  logger.info("Saved trajectory to %s" % path)


def save_moveit_trajectory(trajectory, path, planner_id, logger):
  jt = trajectory.joint_trajectory
  points = []
  for pt in jt.points:
    points.append({
      'positions': list(pt.positions),
      'velocities': list(pt.velocities) if pt.velocities else [],
      'accelerations': list(pt.accelerations) if pt.accelerations else [],
      'time_from_start': pt.time_from_start.to_sec() if hasattr(pt.time_from_start, 'to_sec') else float(pt.time_from_start),
    })
  data = {'planner': planner_id, 'joint_names': jt.joint_names, 'points': points}
  with open(path, 'w') as f:
    yaml.safe_dump(data, f, default_flow_style=False)
  logger.info("Saved MoveIt trajectory to %s" % path)


def write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count, status, notes, trajectory_file, planner=None):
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
    'trajectory_file': trajectory_file,
  }
  if planner:
    data['planner'] = planner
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
  parser = argparse.ArgumentParser(description="Baxter waypoint runner with DLS IK or IKBiRRT planning (v011)")
  parser.add_argument("test_name", help="Test name (e.g., test_001)")
  parser.add_argument("--config", help="Override path to test config JSON")
  parser.add_argument("--planner", choices=['dls', 'ikbirrt'], default='ikbirrt',
                      help="Choose MoveIt DLS IK caching or IKBiRRT motion planning")
  parser.add_argument("--planning-time", type=float, default=5.0,
                      help="Planning time (seconds) when using IKBiRRT")
  args = parser.parse_args(rospy.myargv()[1:])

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
