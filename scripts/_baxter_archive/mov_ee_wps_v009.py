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
import signal
import random
import rospy
import datetime

import baxter_interface
# CHECK_VERSION may not be exposed by this baxter_interface version; use RobotEnable() without it.
# from baxter_interface import CHECK_VERSION

from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from sensor_msgs.msg import JointState
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest

try:
  USER_INPUT = raw_input
except NameError:
  USER_INPUT = input

_SHUTDOWN_REQUESTED = False


def request_shutdown(reason="Shutdown requested"):
  """
  Mark that we should exit soon and notify ROS if initialized.
  """
  global _SHUTDOWN_REQUESTED
  if _SHUTDOWN_REQUESTED:
    return
  _SHUTDOWN_REQUESTED = True
  if hasattr(rospy, 'core') and rospy.core.is_initialized():
    rospy.signal_shutdown(reason)
  else:
    print(reason)


def _handle_sigint(signum, frame):
  request_shutdown("SIGINT received; shutting down.")


signal.signal(signal.SIGINT, _handle_sigint)


def shutdown_requested():
  return _SHUTDOWN_REQUESTED or rospy.is_shutdown()

# ---------------------------------------------------------------------------
# STATIC CONFIGURATION
# ---------------------------------------------------------------------------

# Which arm to use: 'left' or 'right'


ARM = 'left'

SESSION_NAME = "dataset_session_001" # Session name and base directory (under user home)
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions
OUTPUT_DIR = os.path.join(BASE_ROOT, SESSION_NAME, "trajectories")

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
EXECUTION_COMPLETION_TOLERANCE = 0.05  # radians difference allowed at goal
EXECUTION_COMPLETION_TIMEOUT   = 20.0  # seconds to wait for final convergence
INITIAL_POSE_MAX_ATTEMPTS      = 3     # how many times to retry initial pose correction
INITIAL_POSE_CHECK_RATE_HZ     = 5.0   # polling rate when verifying initial pose
IK_ATTEMPTS_PER_PHASE          = 8     # attempts per automatic IK solving phase
IK_SEED_VARIATION_BASE         = 0.50  # base magnitude (rad) for jittered IK seeds
IK_SEED_VARIATION_SCALE        = 0.12  # incremental scaling per solver attempt
IK_MAX_SEED_CANDIDATES         = 20    # max number of seed variations to try
JOINT_RECONFIG_OFFSET          = 0.08  # radian joint wiggle during auto reconfiguration
IK_POSITION_VARIATION_BASE     = 0.10  # meters positional jitter
IK_POSITION_VARIATION_SCALE    = 0.04  # growth per solver attempt
IK_ORIENTATION_VARIATION_BASE  = 0.10  # quaternion component jitter
IK_ORIENTATION_VARIATION_SCALE = 0.05
IK_MAX_POSE_VARIATIONS         = 20
WAYPOINT_RELAXED_POSITION_TOL  = 0.05  # meters allowed deviation for relaxed waypoints
WAYPOINT_RELAXED_ORIENT_TOL    = 0.35  # quaternion component tolerance for relaxed waypoints
STRAIGHT_LINE_STEPS            = 5     # intermediate cartesian steps between waypoints

# Joint-limit margin (rad) we try to keep away from limits
JOINT_LIMIT_MARGIN = 0.02

# If two consecutive waypoints produce a very large change in any joint
# angle, we treat this as a "bad" configuration (simple singularity / safety heuristic).
MAX_JOINT_DELTA = 2.5  # radians (tune as needed)

# Pose comparison tolerances
POSITION_TOLERANCE = 0.3  # meters
ORIENTATION_TOLERANCE = 0.5  # quaternion component tolerance
INIT_POSITION_TOLERANCE = 0.3  # meters (more relaxed for init pose check)
INIT_ORIENTATION_TOLERANCE = 0.50  # quaternion component tolerance for init pose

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


def build_repeated_waypoint_plan(base_waypoints, loops, init_pose):
  """
  Use only the base waypoints, repeating them per loop and returning to init pose between loops.
  """
  if not base_waypoints:
    return []
  plan = []
  relaxed_init = dict(init_pose, relaxed_init_pose=True)
  for _ in range(loops):
    for wp in base_waypoints:
      plan.append(copy.deepcopy(wp))
    plan.append(copy.deepcopy(relaxed_init))
  return plan


def prompt_user(message):
  if shutdown_requested():
    return ''
  try:
    return USER_INPUT(message)
  except EOFError:
    return ''
  except KeyboardInterrupt:
    request_shutdown("User requested shutdown via keyboard interrupt.")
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

  position_tolerance = INIT_POSITION_TOLERANCE if target_pose.get('relaxed_init_pose', False) else POSITION_TOLERANCE
  orientation_tolerance = INIT_ORIENTATION_TOLERANCE if target_pose.get('relaxed_init_pose', False) else ORIENTATION_TOLERANCE

  for axis in ('x', 'y', 'z'):
    if axis not in target_position:
      return False
    if abs(getattr(current_position, axis) - target_position[axis]) > position_tolerance:
      return False

  for axis in ('x', 'y', 'z', 'w'):
    if axis not in target_orientation:
      return False
    if abs(getattr(current_orientation, axis) - target_orientation[axis]) > orientation_tolerance:
      return False

  return True


def move_limb_to_pose(limb, ik_service, joint_names, target_pose, description,
                      verify_pose=False):
  rospy.loginfo("Moving limb to %s...", description)
  if shutdown_requested():
    rospy.logwarn("Shutdown requested; skipping move to %s.", description)
    return False
  current_joints = limb.joint_angles()
  joint_solution = solve_ik_for_waypoint(ik_service, limb, target_pose, seed_angles=current_joints)
  if joint_solution is None:
    rospy.logerr("Unable to solve IK for %s.", description)
    return False
  if not within_joint_limits(joint_solution):
    rospy.logerr("%s violates joint limits.", description)
    return False

  if not configuration_delta_ok(current_joints, joint_solution):
    rospy.logwarn("%s requires a large configuration change; creating safe intermediate steps.",
                  description)

  joint_waypoints = build_safe_transition_waypoints(current_joints,
                                                    joint_solution,
                                                    joint_names,
                                                    MAX_JOINT_DELTA)
  if joint_waypoints is None or len(joint_waypoints) < 2:
    rospy.logerr("Failed to build safe transition to %s.", description)
    return False

  trajectory = build_timed_joint_space_trajectory(joint_waypoints,
                                                  joint_names,
                                                  TIME_PER_SEGMENT,
                                                  TRAJ_RATE_HZ)
  if trajectory is None:
    rospy.logerr("Failed to build trajectory to %s.", description)
    return False

  if EXECUTE_TRAJECTORY:
    if not execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ):
      rospy.logerr("Execution failed while moving to %s.", description)
      return False
  else:
    rospy.loginfo("EXECUTE_TRAJECTORY disabled; skipping execution for %s.", description)

  if verify_pose:
    if wait_until_pose_matches(limb, target_pose, INITIAL_POSE_CHECK_RATE_HZ):
      return True
    rospy.logwarn("%s pose verification failed; target pose not reached.", description)
    return False

  return True


def move_limb_to_joint_target(limb,
                              joint_names,
                              joint_target,
                              description,
                              verify_pose=False,
                              target_pose=None):
  """
  Move using a precomputed joint target (no IK).
  """
  rospy.loginfo("Moving limb to %s (precomputed joints)...", description)
  if shutdown_requested():
    rospy.logwarn("Shutdown requested; skipping move to %s.", description)
    return False

  current_joints = limb.joint_angles()
  joint_waypoints = build_safe_transition_waypoints(current_joints,
                                                    joint_target,
                                                    joint_names,
                                                    MAX_JOINT_DELTA)
  if joint_waypoints is None or len(joint_waypoints) < 2:
    rospy.logerr("Failed to build safe transition to %s.", description)
    return False

  trajectory = build_timed_joint_space_trajectory(joint_waypoints,
                                                  joint_names,
                                                  TIME_PER_SEGMENT,
                                                  TRAJ_RATE_HZ)
  if trajectory is None:
    rospy.logerr("Failed to build trajectory to %s.", description)
    return False

  if EXECUTE_TRAJECTORY:
    if not execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ):
      rospy.logerr("Execution failed while moving to %s.", description)
      return False
  else:
    rospy.loginfo("EXECUTE_TRAJECTORY disabled; skipping execution for %s.", description)

  if verify_pose and target_pose:
    if wait_until_pose_matches(limb, target_pose, INITIAL_POSE_CHECK_RATE_HZ):
      return True
    rospy.logwarn("%s pose verification failed; target pose not reached.", description)
    return False

  return True


def ensure_robot_in_init_pose(limb, ik_service, joint_names, test_cfg, init_joint_target=None):
  attempts = 0
  while not shutdown_requested():
    current_pose = limb.endpoint_pose()
    init_pose_relaxed = copy.deepcopy(test_cfg.init_pose)
    init_pose_relaxed['relaxed_init_pose'] = True
    if pose_matches(current_pose, init_pose_relaxed):
      if attempts == 0:
        rospy.loginfo("Robot already in init pose for %s.", test_cfg.test_name)
      else:
        rospy.loginfo("Robot reached init pose for %s after %d attempt(s).",
                      test_cfg.test_name, attempts)
      return True

    if attempts == 0:
      message = ("\nRobot is not at the correct initial position for %s.\n"
                 "Press Enter to move the robot to the configured initial pose.\n"
                 % test_cfg.test_name)
      prompt_user(message)

    rospy.loginfo("Attempting to move robot to init pose (attempt %d)...", attempts + 1)
    attempts += 1
    if init_joint_target:
      success = move_limb_to_joint_target(limb,
                                          joint_names,
                                          init_joint_target,
                                          "initial pose (precomputed joints)",
                                          verify_pose=True,
                                          target_pose=init_pose_relaxed)
    else:
      success = move_limb_to_pose(limb, ik_service, joint_names,
                                  init_pose_relaxed,
                                  "initial pose",
                                  verify_pose=True)
    if success:
      continue

    if attempts >= INITIAL_POSE_MAX_ATTEMPTS:
      rospy.logerr("Failed to reach initial pose for %s after %d attempts.",
                   test_cfg.test_name, attempts)
      return False
    rospy.logwarn("Initial pose attempt %d failed; retrying.",
                  attempts)

  return False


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


def build_safe_transition_waypoints(start_joints, goal_joints, joint_names, max_delta):
  """
  Create intermediate joint waypoints so that each consecutive step is within max_delta.
  """
  if start_joints is None or goal_joints is None:
    return None

  waypoints = [dict(start_joints)]

  max_steps = 1
  for name in joint_names:
    if name not in start_joints or name not in goal_joints:
      continue
    delta = abs(goal_joints[name] - start_joints[name])
    steps = int(math.ceil(delta / max_delta)) if max_delta > 0 else 1
    if steps > max_steps:
      max_steps = steps

  if max_steps < 1:
    max_steps = 1

  for step in range(1, max_steps + 1):
    alpha = float(step) / float(max_steps)
    q = {}
    for name in joint_names:
      start_val = start_joints.get(name, goal_joints.get(name, 0.0))
      goal_val = goal_joints.get(name, start_val)
      q[name] = (1.0 - alpha) * start_val + alpha * goal_val
    waypoints.append(q)

  return waypoints


def clamp_joint_value(name, value):
  """
  Clamp a joint angle to remain inside configured limits with margin.
  """
  if name not in JOINT_LIMITS:
    return value
  jmin = JOINT_LIMITS[name]['min'] + JOINT_LIMIT_MARGIN
  jmax = JOINT_LIMITS[name]['max'] - JOINT_LIMIT_MARGIN
  return max(jmin, min(jmax, value))


def generate_seed_variation(base_seed, solver_attempt_index):
  """
  Create a jittered seed dictionary to encourage alternate IK solutions.
  """
  if base_seed is None:
    return None
  variation = {}
  scale = IK_SEED_VARIATION_BASE + solver_attempt_index * IK_SEED_VARIATION_SCALE
  for name, angle in base_seed.items():
    jitter = random.uniform(-scale, scale)
    variation[name] = clamp_joint_value(name, angle + jitter)
  return variation


def build_seed_candidates(base_seed, limb_joint_names, solver_attempt_index):
  """
  Build a list of seed dictionaries to pass into the IK solver.
  """
  seeds = []
  if base_seed:
    seeds.append(dict(base_seed))
  else:
    seeds.append({})

  variations = min(IK_MAX_SEED_CANDIDATES - 1,
                   max(2, solver_attempt_index + 2))
  for _ in range(variations):
    jittered = generate_seed_variation(base_seed, solver_attempt_index)
    if jittered:
      seeds.append(jittered)

  # Ensure each seed has entries for all limb joints
  normalized = []
  for seed in seeds:
    normalized_seed = {}
    for name in limb_joint_names:
      if seed and name in seed:
        normalized_seed[name] = seed[name]
      elif base_seed and name in base_seed:
        normalized_seed[name] = base_seed[name]
      else:
        normalized_seed[name] = 0.0
    normalized.append(normalized_seed)
  return normalized


def normalize_quaternion_components(quat_dict):
  x = quat_dict['x']
  y = quat_dict['y']
  z = quat_dict['z']
  w = quat_dict['w']
  norm = math.sqrt(x * x + y * y + z * z + w * w)
  if norm <= 1e-6:
    quat_dict['x'] = 0.0
    quat_dict['y'] = 0.0
    quat_dict['z'] = 0.0
    quat_dict['w'] = 1.0
    return
  quat_dict['x'] = x / norm
  quat_dict['y'] = y / norm
  quat_dict['z'] = z / norm
  quat_dict['w'] = w / norm


def build_waypoint_variations(waypoint, solver_attempt_index):
  """
  Generate slight pose variations for IK attempts.
  """
  variations = [copy.deepcopy(waypoint)]
  pos_scale = IK_POSITION_VARIATION_BASE + solver_attempt_index * IK_POSITION_VARIATION_SCALE
  orient_scale = IK_ORIENTATION_VARIATION_BASE + solver_attempt_index * IK_ORIENTATION_VARIATION_SCALE
  num_variations = min(IK_MAX_POSE_VARIATIONS - 1, solver_attempt_index + 4)

  for _ in range(num_variations):
    variant = copy.deepcopy(waypoint)
    for axis in ('x', 'y', 'z'):
      variant['position'][axis] += random.uniform(-pos_scale, pos_scale)
    quat = variant['orientation']
    quat['x'] += random.uniform(-orient_scale, orient_scale)
    quat['y'] += random.uniform(-orient_scale, orient_scale)
    quat['z'] += random.uniform(-orient_scale, orient_scale)
    quat['w'] += random.uniform(-orient_scale, orient_scale)
    normalize_quaternion_components(quat)
    variations.append(variant)

  return variations


def solve_waypoint_with_seed_variations(ik_service,
                                        limb,
                                        waypoint,
                                        base_seed,
                                        solver_attempt_index):
  """
  Attempt to solve IK for the waypoint using multiple seed variations.
  """
  limb_joint_names = limb.joint_names()
  seed_candidates = build_seed_candidates(base_seed, limb_joint_names, solver_attempt_index)

  pose_candidates = build_waypoint_variations(waypoint, solver_attempt_index)

  for pose_variant in pose_candidates:
    for seed in seed_candidates:
      q = solve_ik_for_waypoint(ik_service, limb, pose_variant, seed_angles=seed)
      if q is not None:
        return q
  return None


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
  try:
    req.tip_names.append("%s_hand" % ARM)
  except AttributeError:
    # Some Baxter SDK versions do not expose tip_names; fall back to default tip
    pass

  # If you want to bias IK with seed, you can add it here using
  # req.seed_angles, but Baxter’s IK service may already use current state.
  if seed_angles:
    seed_state = JointState()
    seed_state.name = limb.joint_names()
    seed_state.position = [seed_angles.get(name, limb.joint_angle(name))
                           for name in seed_state.name]
    req.seed_angles.append(seed_state)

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
  if not trajectory:
    rospy.logwarn("Empty trajectory received; nothing to execute.")
    return False

  r = rospy.Rate(rate_hz)
  t_start = rospy.Time.now().to_sec()

  for point in trajectory:
    if rospy.is_shutdown():
      break
    if shutdown_requested():
      rospy.loginfo("Shutdown requested; stopping trajectory execution.")
      break

    # Basic time sync – can be improved by looking at point['time']
    now = rospy.Time.now().to_sec() - t_start
    # If you want more precise timing, you could busy-wait until now >= point['time'].

    cmd = {}
    for i, name in enumerate(joint_names):
        cmd[name] = point['positions'][i]

    limb.set_joint_positions(cmd)
    r.sleep()

  return wait_for_execution_complete(limb,
                                     joint_names,
                                     trajectory[-1]['positions'],
                                     EXECUTION_COMPLETION_TOLERANCE,
                                     EXECUTION_COMPLETION_TIMEOUT)


def wait_for_execution_complete(limb,
                                joint_names,
                                goal_positions,
                                tolerance,
                                timeout):
  """
  Wait until the measured joint angles are within tolerance of the goal.
  """
  start_time = rospy.Time.now().to_sec()
  rate = rospy.Rate(20.0)

  while not rospy.is_shutdown():
    if shutdown_requested():
      rospy.loginfo("Shutdown requested while waiting for execution completion.")
      return False
    current_positions = limb.joint_angles()
    deltas = []
    all_within_tolerance = True

    for idx, name in enumerate(joint_names):
      delta = abs(current_positions[name] - goal_positions[idx])
      deltas.append(delta)
      if delta > tolerance:
        all_within_tolerance = False

    max_delta = max(deltas) if deltas else 0.0
    if all_within_tolerance:
      rospy.loginfo("Final joint positions reached (max delta=%.4f rad).", max_delta)
      return True

    elapsed = rospy.Time.now().to_sec() - start_time
    if elapsed > timeout:
      rospy.logwarn("Timeout waiting for execution to finish (max delta=%.4f rad).", max_delta)
      return False

    rate.sleep()

  return False


def wait_until_pose_matches(limb, target_pose, rate_hz, timeout=None):
  """
  Block until the limb endpoint pose matches the target_pose (within pose tolerance).
  If timeout is None, wait indefinitely unless shutdown is requested.
  """
  start_time = rospy.Time.now().to_sec()
  rate = rospy.Rate(rate_hz)

  while not rospy.is_shutdown():
    if shutdown_requested():
      rospy.loginfo("Shutdown requested while waiting for pose match.")
      return False

    current_pose = limb.endpoint_pose()
    if pose_matches(current_pose, target_pose):
      rospy.loginfo("Target pose reached.")
      return True

    if timeout is not None:
      elapsed = rospy.Time.now().to_sec() - start_time
      if elapsed > timeout:
        rospy.logwarn("Timeout waiting for target pose.")
        return False

    rate.sleep()

  return False


def save_trajectory_to_yaml(joint_names, trajectory, file_path):
    data = {
        'joint_names': list(joint_names),
        'points': trajectory
    }
    with open(file_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    rospy.loginfo("Saved trajectory to %s" % file_path)


def compute_joint_space_waypoints(limb,
                                  ik_service,
                                  waypoints,
                                  solver_attempt_index=0,
                                  initial_seed=None):
  joint_waypoints = []
  prev_joint = None
  rospy.loginfo("Solving IK for %d waypoints..." % len(waypoints))

  for idx, wp in enumerate(waypoints):
    if shutdown_requested():
      rospy.loginfo("Shutdown requested; stopping IK solving.")
      return None
    rospy.loginfo("Waypoint %d: %s" % (idx, str(wp)))
    if idx == 0 and initial_seed is not None:
      seed = initial_seed
    else:
      seed = limb.joint_angles() if idx == 0 else joint_waypoints[-1]
    q = solve_waypoint_with_seed_variations(ik_service,
                                            limb,
                                            wp,
                                            seed,
                                            solver_attempt_index)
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


def try_compute_joint_waypoints(limb,
                                ik_service,
                                waypoints,
                                solver_attempt_offset,
                                initial_seed=None):
  """
  Attempt to compute IK for all waypoints multiple times.
  """
  for attempt in range(IK_ATTEMPTS_PER_PHASE):
    solver_attempt_index = solver_attempt_offset + attempt
    result = compute_joint_space_waypoints(limb,
                                           ik_service,
                                           waypoints,
                                           solver_attempt_index=solver_attempt_index,
                                           initial_seed=initial_seed)
    if result is not None:
      return result
    rospy.logwarn("IK computation attempt %d failed.", solver_attempt_index + 1)
    if shutdown_requested():
      return None
  return None


def reconfigure_joints_for_ik(limb, ik_service, joint_names, init_pose):
  """
  Move joints through small offsets and return to init pose to escape singularities.
  """
  if shutdown_requested():
    return False
  rospy.logwarn("Attempting automatic joint reconfiguration to improve IK conditioning.")
  current_joints = limb.joint_angles()
  wiggle_sequence = [JOINT_RECONFIG_OFFSET, -JOINT_RECONFIG_OFFSET]
  for delta in wiggle_sequence:
    target = {}
    for idx, name in enumerate(joint_names):
      direction = 1 if (idx % 2 == 0) else -1
      target[name] = clamp_joint_value(name,
                                       current_joints[name] + direction * delta)
    limb.move_to_joint_positions(target)
    rospy.sleep(0.5)
  limb.move_to_joint_positions(current_joints)
  return move_limb_to_pose(limb,
                           ik_service,
                           joint_names,
                           init_pose,
                           "initial pose after joint reconfiguration",
                           verify_pose=True)


def prepare_joint_waypoints_with_recovery(limb,
                                          ik_service,
                                          joint_names,
                                          test_cfg,
                                          waypoints,
                                          initial_seed=None):
  """
  Compute joint-space waypoints with automatic retries, reconfiguration, and manual fallback.
  """
  solver_offset = 0
  result = try_compute_joint_waypoints(limb, ik_service, waypoints, solver_offset, initial_seed)
  if result is not None:
    return result

  solver_offset += IK_ATTEMPTS_PER_PHASE
  if reconfigure_joints_for_ik(limb, ik_service, joint_names, test_cfg.init_pose):
    result = try_compute_joint_waypoints(limb, ik_service, waypoints, solver_offset, initial_seed)
    if result is not None:
      return result
    solver_offset += IK_ATTEMPTS_PER_PHASE

  while not shutdown_requested():
    user_prompt = ("\nIK solver is still failing after automatic recovery.\n"
                   "Please gently move the joints while keeping the TCP at the initial pose,\n"
                   "then press Enter to retry (or type 'abort' to stop this test): ")
    response = prompt_user(user_prompt)
    if shutdown_requested():
      return None
    if response.strip().lower() == 'abort':
      rospy.logerr("User aborted further IK retries.")
      return None

    if not ensure_robot_in_init_pose(limb, ik_service, joint_names, test_cfg):
      return None

    result = try_compute_joint_waypoints(limb, ik_service, waypoints, solver_offset, initial_seed)
    if result is not None:
      return result
    solver_offset += IK_ATTEMPTS_PER_PHASE
    rospy.logwarn("IK still failing after manual adjustment; will prompt again.")

  return None


def compute_init_joint_solution(limb, ik_service, test_cfg, base_seed=None):
  """
  Precompute a joint configuration for the initial pose using the same solver stack.
  Returns the solution closest to base_seed (or current joints) among attempts.
  """
  init_pose_relaxed = copy.deepcopy(test_cfg.init_pose)
  init_pose_relaxed['relaxed_init_pose'] = True
  solver_offset = 0
  seed = base_seed if base_seed else limb.joint_angles()

  best_solution = None
  best_score = None
  max_attempts = IK_ATTEMPTS_PER_PHASE * 6

  for attempt in range(max_attempts):
    solver_attempt_index = solver_offset + attempt
    q = solve_waypoint_with_seed_variations(ik_service,
                                            limb,
                                            init_pose_relaxed,
                                            seed,
                                            solver_attempt_index)
    if q is not None:
      score = sum(abs(q[name] - seed.get(name, 0.0)) for name in q)
      if best_score is None or score < best_score:
        best_score = score
        best_solution = q
      rospy.loginfo("Init pose IK attempt %d succeeded (score=%.4f).", attempt + 1, score)
    else:
      rospy.logwarn("Init pose IK attempt %d failed.", attempt + 1)

    if shutdown_requested():
      return best_solution

  if best_solution is None:
    rospy.logwarn("No precomputed init joint solution found after retries.")
  else:
    rospy.loginfo("Selected best init joint solution with score %.4f.", best_score)
  return best_solution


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
    if shutdown_requested():
      rospy.loginfo("Shutdown requested; exiting test directory loop.")
      return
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
    init_joint_target = compute_init_joint_solution(limb, ik_service, test_cfg)

    for run_idx in range(1, test_cfg.testrun_loop + 1):
      if shutdown_requested():
        rospy.loginfo("Shutdown requested; exiting run loop for %s.", test_cfg.test_name)
        return
      run_label = "r%03d" % run_idx
      bag_label = "%s_%s" % (test_cfg.test_label, run_label)
      run_dir = os.path.join(dir_path, bag_label)
      ensure_directory(run_dir)
      rosbag_cmd, bag_path = build_rosbag_command(run_dir, bag_label)

      if not ensure_robot_in_init_pose(limb,
                                       ik_service,
                                       joint_names,
                                       test_cfg,
                                       init_joint_target=init_joint_target):
        rospy.logerr("Unable to place robot in initial pose for %s; aborting run loop.", test_cfg.test_name)
        return

      base_waypoints = copy.deepcopy(test_cfg.waypoints[:2])
      if len(test_cfg.waypoints) > 2:
        rospy.logwarn("Using only the first two waypoints for trajectory planning.")
      waypoints = build_repeated_waypoint_plan(base_waypoints,
                                               test_cfg.waypoint_loop,
                                               test_cfg.init_pose)
      waypoint_count = len(waypoints)
      joint_waypoints = prepare_joint_waypoints_with_recovery(limb,
                                                              ik_service,
                                                              joint_names,
                                                              test_cfg,
                                                              waypoints,
                                                              initial_seed=init_joint_target)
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

      message = ("\nRobot is ready for data collection episode [%s: %s]."
                 % (test_cfg.test_label, run_label))
      print(message)
      print("Run rosbag command for this episode:\n  %s" % rosbag_cmd)
      prompt_user("Press Enter when you are ready to execute run %s... " % bag_label)
      if shutdown_requested():
        rospy.loginfo("Shutdown requested; aborting remaining runs.")
        return

      trajectory_file = None
      if SAVE_TO_FILE:
        trajectory_file = os.path.join(run_dir, "%s_trajectory.yaml" % bag_label)
        save_trajectory_to_yaml(joint_names, trajectory, trajectory_file)

      if EXECUTE_TRAJECTORY:
        rospy.loginfo("Executing run %s (%s)...", bag_label, test_cfg.test_name)
        if not execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ):
          rospy.logerr("Execution did not complete for run %s; aborting remaining runs.", bag_label)
          write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                        bag_path, rosbag_cmd, status='failed',
                        notes='Execution did not finish successfully.')
          return
        rospy.loginfo("Run %s execution done. Recording stored at %s", bag_label, bag_path)
      else:
        rospy.loginfo("EXECUTE_TRAJECTORY disabled; skipping execution for %s.", bag_label)

      relaxed_init_pose = dict(test_cfg.init_pose, relaxed_init_pose=True)
      if init_joint_target:
        move_limb_to_joint_target(limb,
                                  joint_names,
                                  init_joint_target,
                                  "initial pose after %s" % bag_label,
                                  verify_pose=True,
                                  target_pose=relaxed_init_pose)
      else:
        move_limb_to_pose(limb, ik_service, joint_names,
                          relaxed_init_pose,
                          "initial pose after %s" % bag_label,
                          verify_pose=True)

      note_msg = ''
      if trajectory_file:
        note_msg = "Trajectory saved to %s" % trajectory_file
      write_run_log(run_dir, bag_label, test_cfg, run_idx, waypoint_count,
                    bag_path, rosbag_cmd, status='success', notes=note_msg)

  rospy.loginfo("All requested tests complete.")


if __name__ == '__main__':
  try:
    main()
  except KeyboardInterrupt:
    request_shutdown("Keyboard interrupt received.")
  except rospy.ROSInterruptException:
    pass
