#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Baxter waypoint navigation with IK, joint limit avoidance, and simple
singularity avoidance heuristic.

Python 2.7, Baxter SDK / ROS.

Requires:
  - baxter_interface
  - baxter_core_msgs
  - geometry_msgs
  - trajectory_msgs
"""

from __future__ import print_function

import os
import sys
import math
import copy
import json
import yaml
import rospy
import datetime

import baxter_interface
# CHECK_VERSION may not be exposed by this baxter_interface version; use RobotEnable() without it.
# from baxter_interface import CHECK_VERSION

from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest

try:
  USER_INPUT = raw_input
except NameError:
  USER_INPUT = input

# ---------------------------------------------------------------------------
# STATIC CONFIGURATION
# ---------------------------------------------------------------------------

# Which arm to use: 'left' or 'right'


ARM = 'left'

SESSION_NAME = "dataset_session_001" # Session name and base directory (under user home)
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions

# Execution / output options
EXECUTE_TRAJECTORY  = True      # If True: stream trajectory to the arm
SAVE_TO_FILE        = True      # If True: save trajectory to YAML

ROSBAG_TOPICS = (
  "/robot/joint_states "
  "/camera/color/camera_info "
  "/camera/depth/color/points "
  "/robot/limb/left/endpoint_state "
  "/tf "
  "/camera/color/image_raw"
)

# Timing parameters
TIME_PER_SEGMENT   = 2.0       # seconds per waypoint-to-waypoint segment
TRAJ_RATE_HZ       = 50.0      # command update rate (Hz)

# Joint limit dictionary (radians).
# Fill / adjust with Baxter’s actual joint limits for more safety.
# These are *example* values and should be checked against your URDF.
JOINT_LIMITS = {
    # Left arm joints
    'left_s0': {'min': -1.7016, 'max': 1.7016},
    'left_s1': {'min': -2.147,  'max': 1.047},
    'left_e0': {'min': -3.0541, 'max': 3.0541},
    'left_e1': {'min': -0.05,   'max': 2.618},
    'left_w0': {'min': -3.059,  'max': 3.059},
    'left_w1': {'min': -1.5708, 'max': 2.094},
    'left_w2': {'min': -3.059,  'max': 3.059},

    # Right arm joints (if you switch ARM='right')
    'right_s0': {'min': -1.7016, 'max': 1.7016},
    'right_s1': {'min': -2.147,  'max': 1.047},
    'right_e0': {'min': -3.0541, 'max': 3.0541},
    'right_e1': {'min': -0.05,   'max': 2.618},
    'right_w0': {'min': -3.059,  'max': 3.059},
    'right_w1': {'min': -1.5708, 'max': 2.094},
    'right_w2': {'min': -3.059,  'max': 3.059},
}

# Joint-limit margin (rad) we try to keep away from limits
JOINT_LIMIT_MARGIN = 0.05

# If two consecutive waypoints produce a very large change in any joint
# angle, we treat this as a "bad" configuration (simple singularity / safety heuristic).
MAX_JOINT_DELTA = 2.5  # radians (tune as needed)

# Pose comparison tolerances
POSITION_TOLERANCE = 0.01  # meters
ORIENTATION_TOLERANCE = 0.05  # quaternion component tolerance

# ---------------------------------------------------------------------------
# DATASET / CONFIG HELPERS
# ---------------------------------------------------------------------------

class TestConfig(object):
  """Container for test configuration loaded from JSON."""

  REQUIRED_FIELDS = ('init_pose', 'test_name', 'testrun_loop', 'waypoint_loop', 'waypoints')

  def __init__(self, config_path):
    self.config_path = config_path
    with open(config_path, 'r') as cfg_file:
      data = json.load(cfg_file)

    missing = [key for key in self.REQUIRED_FIELDS if key not in data]
    if missing:
      raise ValueError("Missing keys %s in %s" % (missing, config_path))

    self.init_pose = data['init_pose']
    self.test_name = data['test_name']
    self.testrun_loop = int(data['testrun_loop'])
    self.waypoint_loop = int(data['waypoint_loop'])
    self.waypoints = data['waypoints']

    if self.testrun_loop <= 0:
      raise ValueError("testrun_loop must be > 0 in %s" % config_path)
    if self.waypoint_loop <= 0:
      raise ValueError("waypoint_loop must be > 0 in %s" % config_path)
    if not isinstance(self.waypoints, list) or not self.waypoints:
      raise ValueError("waypoints must be a non-empty list in %s" % config_path)

  @property
  def test_label(self):
    if self.test_name.startswith('test_'):
      suffix = self.test_name.split('test_', 1)[1]
      if suffix:
        return 't%s' % suffix
    digits = ''.join(ch for ch in self.test_name if ch.isdigit())
    if digits:
      return 't%s' % digits
    return 't%s' % self.test_name

  def expanded_waypoints(self):
    expanded = []
    for _ in range(self.waypoint_loop):
      expanded.extend(copy.deepcopy(self.waypoints))
    return expanded


def get_dataset_dir():
  dataset_dir = os.path.join(BASE_ROOT, SESSION_NAME)
  if not os.path.isdir(dataset_dir):
    print("Dataset directory %s does not exist." % dataset_dir, file=sys.stderr)
    return None
  return dataset_dir


def find_test_directories(dataset_dir):
  test_dirs = []
  for entry in sorted(os.listdir(dataset_dir)):
    full_path = os.path.join(dataset_dir, entry)
    if os.path.isdir(full_path) and entry.startswith('test_'):
      test_dirs.append((entry, full_path))
  return test_dirs


def prompt_user(message):
  try:
    return USER_INPUT(message)
  except EOFError:
    return ''


def pose_matches(current_pose, target_pose):
  if current_pose is None or target_pose is None:
    return False
  if 'position' not in current_pose or 'orientation' not in current_pose:
    return False
  try:
    target_position = target_pose['position']
    target_orientation = target_pose['orientation']
  except KeyError:
    return False

  current_position = current_pose['position']
  current_orientation = current_pose['orientation']

  for axis in ('x', 'y', 'z'):
    if axis not in target_position:
      return False
    if abs(getattr(current_position, axis) - target_position[axis]) > POSITION_TOLERANCE:
      return False

  for axis in ('x', 'y', 'z', 'w'):
    if axis not in target_orientation:
      return False
    if abs(getattr(current_orientation, axis) - target_orientation[axis]) > ORIENTATION_TOLERANCE:
      return False

  return True


def move_limb_to_pose(limb, ik_service, joint_names, target_pose, description):
  rospy.loginfo("Moving limb to %s...", description)
  current_joints = limb.joint_angles()
  joint_solution = solve_ik_for_waypoint(ik_service, limb, target_pose, seed_angles=current_joints)
  if joint_solution is None:
    rospy.logerr("Unable to solve IK for %s.", description)
    return False
  if not within_joint_limits(joint_solution):
    rospy.logerr("%s violates joint limits.", description)
    return False
  if not configuration_delta_ok(current_joints, joint_solution):
    rospy.logerr("%s considered unsafe due to large configuration delta.", description)
    return False

  joint_waypoints = [current_joints, joint_solution]
  trajectory = build_timed_joint_space_trajectory(joint_waypoints,
                                                  joint_names,
                                                  TIME_PER_SEGMENT,
                                                  TRAJ_RATE_HZ)
  if trajectory is None:
    rospy.logerr("Failed to build trajectory to %s.", description)
    return False

  if EXECUTE_TRAJECTORY:
    execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ)
  else:
    rospy.loginfo("EXECUTE_TRAJECTORY disabled; skipping execution for %s.", description)
  return True


def ensure_robot_in_init_pose(limb, ik_service, joint_names, test_cfg):
  current_pose = limb.endpoint_pose()
  if pose_matches(current_pose, test_cfg.init_pose):
    rospy.loginfo("Robot already in init pose for %s.", test_cfg.test_name)
    return

  message = ("\nRobot is not at the correct initial position for %s.\n"
             "Press Enter to move the robot to the configured initial pose.\n"
             % test_cfg.test_name)
  prompt_user(message)
  move_limb_to_pose(limb, ik_service, joint_names, test_cfg.init_pose, "initial pose")


def build_rosbag_command(run_dir, bag_label):
  bag_path = os.path.join(run_dir, "%s.bag" % bag_label)
  command = "rosbag record %s -O %s" % (ROSBAG_TOPICS, bag_path)
  return command, bag_path


def ensure_directory(path):
  if not os.path.isdir(path):
    os.makedirs(path)


def write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                  bag_path, rosbag_cmd, status, notes=None):
  log_path = os.path.join(run_dir, "%s_run.log" % bag_label)
  log_data = {
      'timestamp': datetime.datetime.now().isoformat(),
      'test_name': test_cfg.test_name,
      'test_label': test_cfg.test_label,
      'run_index': run_idx,
      'run_label': bag_label,
      'status': status,
      'notes': notes or '',
      'bag_path': bag_path,
      'rosbag_command': rosbag_cmd,
      'waypoint_loop': test_cfg.waypoint_loop,
      'waypoint_count': waypoint_count,
      'testrun_loop': test_cfg.testrun_loop,
  }
  with open(log_path, 'w') as log_file:
    yaml.safe_dump(log_data, log_file, default_flow_style=False)
  rospy.loginfo("Saved run log to %s", log_path)
  return log_path


# ---------------------------------------------------------------------------
# IK + SAFETY HELPERS
# ---------------------------------------------------------------------------

def make_pose_stamped(x, y, z, qx, qy, qz, qw, frame_id='base'):
  pose_st = PoseStamped()
  pose_st.header.stamp = rospy.Time.now()
  pose_st.header.frame_id = frame_id
  pose_st.pose = Pose(
                      position=Point(x=x, y=y, z=z),
                      orientation=Quaternion(x=qx, y=qy, z=qz, w=qw)
  )
  return pose_st


def within_joint_limits(joint_dict):
  """
  Check if all joint values are within configured limits and margins.
  """
  for name, angle in joint_dict.items():
    if name not in JOINT_LIMITS:
      # If not in dict, we just skip the check (or you can fail)
      rospy.logwarn("No joint limit for '%s', skipping check." % name)
      continue
    jmin = JOINT_LIMITS[name]['min'] + JOINT_LIMIT_MARGIN
    jmax = JOINT_LIMITS[name]['max'] - JOINT_LIMIT_MARGIN
    if angle < jmin or angle > jmax:
      rospy.logwarn("Joint %s out of safe range: %.3f not in [%.3f, %.3f]" %
                    (name, angle, jmin, jmax))
      return False
  return True


def configuration_delta_ok(prev_joint_dict, joint_dict):
  """
  Simple safety / singularity heuristic:
    - Reject transitions where any |delta| > MAX_JOINT_DELTA.
  This is not a true manipulability metric, but it helps catch
  extreme, sudden configuration changes.
  """
  if prev_joint_dict is None:
    return True

  for name, angle in joint_dict.items():
    if name not in prev_joint_dict:
      continue
    delta = abs(angle - prev_joint_dict[name])
    if delta > MAX_JOINT_DELTA:
      rospy.logwarn("Large jump on joint %s: delta=%.3f rad" % (name, delta))
      return False
  return True


def solve_ik_for_waypoint(ik_service, limb, waypoint, seed_angles=None):
  """ Call Baxter IK service for one Cartesian waypoint.
    Returns:
      dict: {joint_name: angle} on success
      None: if no valid solution
  """
  x = waypoint['position']['x']
  y = waypoint['position']['y']
  z = waypoint['position']['z']
  qx = waypoint['orientation']['x']
  qy = waypoint['orientation']['y']
  qz = waypoint['orientation']['z']
  qw = waypoint['orientation']['w']

  pose_st = make_pose_stamped(x, y, z, qx, qy, qz, qw)
  req = SolvePositionIKRequest()
  req.pose_stamp.append(pose_st)

  # If you want to bias IK with seed, you can add it here using
  # req.seed_angles, but Baxter’s IK service may already use current state.

  try:
    resp = ik_service(req)
  except rospy.ServiceException as e:
    rospy.logerr("IK service call failed: %s" % str(e))
    return None

  if not resp.isValid[0]:
    rospy.logwarn("No valid IK solution for waypoint: %s" % str(waypoint))
    return None

  solution = resp.joints[0]
  joint_names = solution.name
  joint_positions = solution.position

  joint_dict = {}
  for i, name in enumerate(joint_names):
    joint_dict[name] = joint_positions[i]

  # Ensure only current limb’s joints are kept, and ordered like limb.joint_names()
  limb_joint_names = limb.joint_names()
  filtered = {}
  for name in limb_joint_names:
    if name in joint_dict:
      filtered[name] = joint_dict[name]
    else:
      rospy.logwarn("IK solution missing joint %s, using current angle." % name)
      filtered[name] = limb.joint_angle(name)

  return filtered


# ---------------------------------------------------------------------------
# TRAJECTORY GENERATION
# ---------------------------------------------------------------------------

def interpolate_joint_segment(q0, q1, joint_names, duration, rate_hz):
  """
  Linearly interpolate joint angles from q0 to q1.
  q0, q1: dict(name -> angle)
  Returns list of (t, {name->angle}) for this segment, where t is
  time from segment start (0 .. duration).
  """
  steps = int(max(1, duration * rate_hz))
  segment = []
  for i in range(1, steps + 1):
    alpha = float(i) / float(steps)
    t = alpha * duration
    q = {}
    for name in joint_names:
      a0 = q0[name]
      a1 = q1[name]
      q[name] = (1.0 - alpha) * a0 + alpha * a1
    segment.append((t, q))
  return segment


def build_full_trajectory(joint_waypoints, joint_names, time_per_segment, rate_hz):
  """
  Build a full time-parameterized trajectory from a list of joint-space waypoints.
  Returns:
      list of dicts: [{'time': t_global, 'positions': [..angles..]}, ...]
  """
  trajectory = []
  t_offset = 0.0
  for idx in range(len(joint_waypoints) - 1):
    q0 = joint_waypoints[idx]
    q1 = joint_waypoints[idx + 1]
    segment = interpolate_joint_segment(q0, q1, joint_names,
                                        time_per_segment, rate_hz)
    for t_local, q in segment:
      t_global = t_offset + t_local
      trajectory.append({
                        'time': float(t_global),
                        'positions': [q[name] for name in joint_names]
      })
    t_offset += time_per_segment
  return trajectory


# ---------------------------------------------------------------------------
# EXECUTION + SAVE
# ---------------------------------------------------------------------------

def execute_trajectory(limb, joint_names, trajectory, rate_hz):
  """
  Stream the joint-space trajectory to Baxter by calling set_joint_positions
  at a fixed rate. This approximates smooth motion.
  """
  r = rospy.Rate(rate_hz)
  t_start = rospy.Time.now().to_sec()

  for point in trajectory:
    if rospy.is_shutdown():
      break

    # Basic time sync – can be improved by looking at point['time']
    now = rospy.Time.now().to_sec() - t_start
    # If you want more precise timing, you could busy-wait until now >= point['time'].

    cmd = {}
    for i, name in enumerate(joint_names):
        cmd[name] = point['positions'][i]

    limb.set_joint_positions(cmd)
    r.sleep()


def save_trajectory_to_yaml(joint_names, trajectory, file_path):
    data = {
        'joint_names': list(joint_names),
        'points': trajectory
    }
    with open(file_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    rospy.loginfo("Saved trajectory to %s" % file_path)


def compute_joint_space_waypoints(limb, ik_service, waypoints):
  joint_waypoints = []
  prev_joint = None
  rospy.loginfo("Solving IK for %d waypoints..." % len(waypoints))

  for idx, wp in enumerate(waypoints):
    rospy.loginfo("Waypoint %d: %s" % (idx, str(wp)))
    seed = limb.joint_angles() if idx == 0 else joint_waypoints[-1]
    q = solve_ik_for_waypoint(ik_service, limb, wp, seed_angles=seed)
    if q is None:
      rospy.logerr("Failed to find IK solution for waypoint %d, aborting." % idx)
      return

    # Joint limit check
    if not within_joint_limits(q):
      rospy.logerr("Waypoint %d IK solution violates joint limits, aborting." % idx)
      return

    # Simple configuration jump check
    if not configuration_delta_ok(prev_joint, q):
      rospy.logerr("Waypoint %d solution considered unsafe (large jump), aborting." % idx)
      return

    joint_waypoints.append(q)
    prev_joint = q
  rospy.loginfo("IK solved for all waypoints.")
  return joint_waypoints

def build_timed_joint_space_trajectory(joint_waypoints,
                                       joint_names,
                                       TIME_PER_SEGMENT,
                                       TRAJ_RATE_HZ):
  if len(joint_waypoints) < 2:
    rospy.logwarn("Only one joint waypoint, nothing to interpolate.")
    return
  rospy.loginfo("Building joint-space trajectory...")
  trajectory = build_full_trajectory(joint_waypoints,
                                      joint_names,
                                      TIME_PER_SEGMENT,
                                      TRAJ_RATE_HZ)
  rospy.loginfo("Trajectory has %d points, total time ~%.2f s" %
                (len(trajectory), trajectory[-1]['time']))
  return trajectory


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
  dataset_dir = get_dataset_dir()
  if dataset_dir is None:
    return

  test_directories = find_test_directories(dataset_dir)
  if not test_directories:
    print("No test directories found in %s." % dataset_dir, file=sys.stderr)
    return

  rospy.init_node('baxter_waypoint_ik_trajectory')
  # Enable robot
  rs = baxter_interface.RobotEnable()
  init_state = rs.state().enabled
  if not init_state:
      rospy.loginfo("Enabling robot...")
      rs.enable()
      rs.enable()

  limb = baxter_interface.Limb(ARM)
  joint_names = limb.joint_names()

  # IK service for chosen arm
  ik_service_name = "/ExternalTools/%s/PositionKinematicsNode/IKService" % ARM
  rospy.loginfo("Waiting for IK service: %s" % ik_service_name)
  rospy.wait_for_service(ik_service_name)
  ik_service = rospy.ServiceProxy(ik_service_name, SolvePositionIK)
  rospy.loginfo("IK service ready.")

  rospy.loginfo("Starting dataset session at %s", dataset_dir)

  for dir_name, dir_path in test_directories:
    config_path = os.path.join(dir_path, "%s_config.json" % dir_name)
    if not os.path.isfile(config_path):
      rospy.logwarn("Skipping %s: config file %s not found.", dir_name, config_path)
      continue
    try:
      test_cfg = TestConfig(config_path)
    except (IOError, ValueError) as exc:
      rospy.logerr("Failed to load config %s: %s", config_path, exc)
      continue

    rospy.loginfo("Loaded test %s from %s", test_cfg.test_name, config_path)

    for run_idx in range(1, test_cfg.testrun_loop + 1):
      run_label = "r%03d" % run_idx
      bag_label = "%s_%s" % (test_cfg.test_label, run_label)
      run_dir = os.path.join(dir_path, bag_label)
      ensure_directory(run_dir)

      ensure_robot_in_init_pose(limb, ik_service, joint_names, test_cfg)

      message = ("\nRobot is ready for data collection episode [%s: %s]."
                 % (test_cfg.test_label, run_label))
      print(message)
      rosbag_cmd, bag_path = build_rosbag_command(run_dir, bag_label)
      print("Run rosbag command for this episode:\n  %s" % rosbag_cmd)
      prompt_user("Press Enter when you are ready to execute run %s... " % bag_label)

      waypoints = test_cfg.expanded_waypoints()
      waypoint_count = len(waypoints)
      joint_waypoints = compute_joint_space_waypoints(limb, ik_service, waypoints)
      if joint_waypoints is None:
        write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                      bag_path, rosbag_cmd, status='failed',
                      notes='IK solution unavailable for planned waypoints.')
        rospy.logerr("Failed to compute joint waypoints for %s. Skipping remaining runs.", test_cfg.test_name)
        break

      trajectory = build_timed_joint_space_trajectory(joint_waypoints,
                                                      joint_names,
                                                      TIME_PER_SEGMENT,
                                                      TRAJ_RATE_HZ)
      if trajectory is None:
        write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                      bag_path, rosbag_cmd, status='failed',
                      notes='Trajectory generation failed.')
        rospy.logerr("Failed to build trajectory for %s. Skipping remaining runs.", test_cfg.test_name)
        break

      trajectory_file = None
      if SAVE_TO_FILE:
        trajectory_file = os.path.join(run_dir, "%s_trajectory.yaml" % bag_label)
        save_trajectory_to_yaml(joint_names, trajectory, trajectory_file)

      if EXECUTE_TRAJECTORY:
        rospy.loginfo("Executing run %s (%s)...", bag_label, test_cfg.test_name)
        execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ)
        rospy.loginfo("Run %s execution done. Recording stored at %s", bag_label, bag_path)
      else:
        rospy.loginfo("EXECUTE_TRAJECTORY disabled; skipping execution for %s.", bag_label)

      move_limb_to_pose(limb, ik_service, joint_names,
                        test_cfg.init_pose,
                        "initial pose after %s" % bag_label)

      note_msg = ''
      if trajectory_file:
        note_msg = "Trajectory saved to %s" % trajectory_file
      write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                    bag_path, rosbag_cmd, status='success', notes=note_msg)

  rospy.loginfo("All requested tests complete.")


if __name__ == '__main__':
  try:
    main()
  except rospy.ROSInterruptException:
    pass
