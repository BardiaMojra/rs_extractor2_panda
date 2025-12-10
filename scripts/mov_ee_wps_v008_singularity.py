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

import sys
import math
import copy
import yaml
import rospy

import baxter_interface
# CHECK_VERSION may not be exposed by this baxter_interface version; use RobotEnable() without it.
# from baxter_interface import CHECK_VERSION

from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest

# ---------------------------------------------------------------------------
# STATIC CONFIGURATION
# ---------------------------------------------------------------------------

# Which arm to use: 'left' or 'right'
ARM = 'left'

loop_en = True
loop = 5
run_loop = 3
WAYPOINTS = [
  {
    'position': {'x': 0.5, 'y': 1.0, 'z': 0.65},
    'orientation': {'x': -0.58, 'y': 0.41, 'z': 0.27, 'w': 0.65}
  },
  {
    'position': {'x': 0.5, 'y': 1.15, 'z': 0.65},
    'orientation': {'x': -0.58, 'y': 0.41, 'z': 0.27, 'w': 0.65}
  },
  {
    'position': {'x': 0.5, 'y': 1.3, 'z': 0.65},
    'orientation': {'x': -0.58, 'y': 0.41, 'z': 0.27, 'w': 0.65}
  },
]

if loop_en:
  WAYPOINTS = WAYPOINTS * loop  # repeat waypoints


# Execution / output options
session_ID          = 'mov_ee_wps_v008_singularity'
test_run_ID         = 't001_r001' # can be argin if needed
EXECUTE_TRAJECTORY  = True      # If True: stream trajectory to the arm
SAVE_TO_FILE        = True      # If True: save trajectory to YAML
OUTPUT_HOME_DIR     = '/home/bags/' + session_ID + '/'
OUTPUT_TRAJ_FILE_PATH    = OUTPUT_HOME_DIR + test_run_ID + '/' + test_run_ID + '_trajectory.yaml'
OUTPUT_LOG_FILE_PATH    = OUTPUT_HOME_DIR + test_run_ID + '/' + test_run_ID + '_log.yaml'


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


def compute_joint_space_waypoints(limb, ik_service):
  joint_waypoints = []
  prev_joint = None
  rospy.loginfo("Solving IK for %d waypoints..." % len(WAYPOINTS))

  for idx, wp in enumerate(WAYPOINTS):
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
  rospy.init_node('baxter_waypoint_ik_trajectory')
  # Enable robot
  # Some baxter_interface versions don't expose CHECK_VERSION; call RobotEnable() without it.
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

  # ----------------------------------------------------------------------
  # 1) Compute joint-space waypoints via IK
  # ----------------------------------------------------------------------

  joint_waypoints = compute_joint_space_waypoints(limb, ik_service)

  # ----------------------------------------------------------------------
  # 2) Build time-parameterized joint-space trajectory
  # ----------------------------------------------------------------------

  trajectory = build_timed_joint_space_trajectory(joint_waypoints,
                                                  joint_names,
                                                  TIME_PER_SEGMENT,
                                                  TRAJ_RATE_HZ)

  # ----------------------------------------------------------------------
  # 3) Execute and/or save
  # ----------------------------------------------------------------------
  if SAVE_TO_FILE:
    save_trajectory_to_yaml(joint_names, trajectory, OUTPUT_TRAJ_FILE_PATH)

  if EXECUTE_TRAJECTORY:
    rospy.loginfo("Executing trajectory on %s arm..." % ARM)
    execute_trajectory(limb, joint_names, trajectory, TRAJ_RATE_HZ)
    rospy.loginfo("Trajectory execution done.")

  rospy.loginfo("Done.")


if __name__ == '__main__':
  try:
    main()
  except rospy.ROSInterruptException:
    pass
