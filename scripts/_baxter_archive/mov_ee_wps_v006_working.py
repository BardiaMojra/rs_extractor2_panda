#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
  Baxter move end effector to 6D pose based on test name and waypoint dictionary.
  Loads trajectories.json, extracts the test waypoint, and moves automatically.
  Compatible with ROS Melodic (Python 2.7)
"""

import sys
import json
import rospy
import os
import baxter_interface
import numpy as np
import struct
import ast
from trac_ik_python.trac_ik import IK
from tf.transformations import quaternion_matrix
import tf
from tf.transformations import quaternion_from_euler
from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion

from geometry_msgs.msg import (
  PoseStamped,
  Pose,
  Point,
  Quaternion,
)
from std_msgs.msg import Header
from baxter_core_msgs.srv import (
  SolvePositionIK,
  SolvePositionIKRequest,
)

# ---------------------------------------------------------------- Config
limb = "left"
mov_speed = 0.3
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1
loop_lim = 5
TRAJ_FILE = "/home/smerx/ros_ws/src/rs_extractor2/scripts/trajectories.json"
INTERPOLATION_STEP = 0.05  # meters
# Fixed gripper orientation
rot_x = -0.583
rot_y = 0.407
rot_z = 0.269
rot_w = 0.649

x_min = 0.35
x_max = 0.75
y_min = 0.25
y_max = 0.95
z_min = 0.10
z_max = 0.70

# ------------------------------------------------------- Manipulation Class
class WaypointManager(object):
  def __init__(self):
    # Config
    self._speed = mov_speed
    self._accuracy = accuracy
    self.waypoints = list()
    self._x_min, self._x_max = x_min, x_max
    self._y_min, self._y_max = y_min, y_max
    self._z_min, self._z_max = z_min, z_max

    # Limb + enable
    self._arm = limb
    self._limb = baxter_interface.Limb(self._arm)
    self._rs = baxter_interface.RobotEnable()
    if not self._rs.state().enabled:
      rospy.loginfo("Enabling Baxter...")
      self._rs.enable()
    rospy.loginfo("[INFO] Robot Enabled")

    # IK solver setup
    self.base_link = "base"
    self.tip_link  = "left_gripper"  # adjust if using different tool
    from trac_ik_python.trac_ik import IK
    self.ik_solver = IK(self.base_link, self.tip_link)

    # Baxter IK service fallback
    self.ik_nodespace = "ExternalTools/" + limb + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

    self.joint_names = self._limb.joint_names()

  # --------------------- Helpers ------------------------

  def _waypoint_reachable_hint(self, pos):
    x_ok = 0.15 <= pos[0] <= 0.85
    y_ok = 0.20 <= pos[1] <= 1.15
    z_ok = 0.10 <= pos[2] <= 0.90
    return x_ok and y_ok and z_ok

  def solve_with_baxter_ik(self, pos, quat):
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    req = SolvePositionIKRequest()
    pose = PoseStamped(
      header=hdr,
      pose=Pose(
        position=Point(x=pos[0], y=pos[1], z=pos[2]),
        orientation=Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3])
      )
    )
    req.pose_stamp = [pose]
    try:
      rospy.wait_for_service(self.ik_nodespace, 2.0)
      resp = self.iksvc(req)
      if not resp.isValid or len(resp.joints) == 0:
        return None
      return list(resp.joints[0].position)
    except Exception as e:
      rospy.logwarn("Baxter IK service failed: %s" % str(e))
      return None

  # ------------------- IK + Trajectory -------------------

  def compute_joint_trajectory(self, waypoints):
    # Warm-up: ensure Baxter joint states are ready
    timeout = rospy.Time.now() + rospy.Duration(5)
    while rospy.Time.now() < timeout:
      angles = [self._limb.joint_angle(j) for j in self.joint_names]
      if all(a is not None for a in angles):
        break
      rospy.sleep(0.1)
    traj = []
    if waypoints is None or len(waypoints) == 0:
      rospy.logerr("compute_joint_trajectory(): empty waypoint list.")
      return np.asarray(traj)

    seed = [self._limb.joint_angle(j) for j in self.joint_names]
    pos_tol = (0.005, 0.005, 0.005)
    rpy_tol = (0.05, 0.05, 0.05)

    for i, wp in enumerate(waypoints):
      pos = [float(wp[0]), float(wp[1]), float(wp[2])]
      if not self._waypoint_reachable_hint(pos):
        rospy.logwarn("Waypoint %d likely outside workspace: %.3f, %.3f, %.3f" %
                      (i, pos[0], pos[1], pos[2]))

      # Vary orientation slightly to avoid singularities
      pitch_delta = 0.05 if (i % 2 == 0) else -0.05
      q_var = quaternion_from_euler(-1.0, 0.8 + pitch_delta, 0.3)
      quat = [q_var[0], q_var[1], q_var[2], q_var[3]]


      # --- Safe seed joint vector ---
      seed = []
      try:
        seed = [self._limb.joint_angle(j) for j in self.joint_names]
        if any(a is None for a in seed):
          rospy.logwarn("Joint states not yet available; using last known or zero seed.")
          if hasattr(self, 'last_valid_seed') and len(self.last_valid_seed) == len(self.joint_names):
            seed = self.last_valid_seed
          else:
            seed = [0.0] * len(self.joint_names)
      except Exception as e:
        rospy.logwarn("Error reading joint states (%s); using zero seed." % str(e))
        seed = [0.0] * len(self.joint_names)

      # Store valid seed for reuse
      self.last_valid_seed = seed
      sol = self.ik_solver.get_ik(
        seed,
        pos[0], pos[1], pos[2],
        quat[0], quat[1], quat[2], quat[3],
        pos_tol[0], pos_tol[1], pos_tol[2],
        rpy_tol[0], rpy_tol[1], rpy_tol[2]
      )
      # Safe initialization of seed angles
      seed = [self._limb.joint_angle(j) for j in self.joint_names]

      # If any joint state missing, use zeros as fallback
      if any(a is None for a in seed):
        rospy.logwarn("Some joint angles unavailable; using zeros as fallback seed.")
        seed = [0.0] * len(self.joint_names)

      # Retry with previous seed
      if sol is None and len(traj) > 0:
        rospy.logwarn("Retrying with previous valid seed for waypoint %d..." % i)
        sol = self.ik_solver.get_ik(
          traj[-1],
          pos[0], pos[1], pos[2],
          quat[0], quat[1], quat[2], quat[3],
          pos_tol[0], pos_tol[1], pos_tol[2],
          rpy_tol[0], rpy_tol[1], rpy_tol[2]
        )

      # Fallback to Baxter IK
      if sol is None:
        rospy.logwarn("TRAC-IK failed at waypoint %d, trying Baxter IK..." % i)
        quat_fixed = [rot_x, rot_y, rot_z, rot_w]
        sol = self.solve_with_baxter_ik(pos, quat_fixed)

      if sol is not None:
        traj.append(sol)
        seed = list(sol)
      else:
        rospy.logwarn("Both IK solvers failed at waypoint %d" % i)

    if not traj:
      rospy.logerr("No valid IK points found.")
      return np.asarray(traj)

    return np.asarray(traj)

  def exec_joint_trajectory(self, joint_traj):
    if joint_traj is None or len(joint_traj) == 0:
      rospy.logerr("exec_joint_trajectory(): Empty trajectory; skipping.")
      return False

    self._limb.set_joint_position_speed(self._speed)
    joint_names = self._limb.joint_names()
    total = len(joint_traj)
    success_count = 0

    rospy.loginfo("Starting joint trajectory execution (%d points)" % total)
    for i, q in enumerate(joint_traj):
      q_cmd = dict(zip(joint_names, q))
      rospy.loginfo("  -> Moving to point %d/%d" % (i + 1, total))
      try:
        self._limb.move_to_joint_positions(
          q_cmd,
          timeout=10.0,
          threshold=self._accuracy
        )
        success_count += 1
      except Exception as e:
        rospy.logwarn("Move failed at point %d: %s" % (i, str(e)))
      rospy.sleep(0.25)

    rospy.loginfo("Completed %d/%d trajectory points." %
                  (success_count, total))
    return success_count == total
  # -------------------- Housekeeping ---------------------

  def clean_shutdown(self):
    print("\nExiting example...")
    if not self._rs.state().enabled:
      print("Disabling robot...")
      self._rs.disable()
    return True

# ---------------------------------------------------- Helper Functions
def extract_waypoints(test_name, traj_dict):
  """Extract and return waypoints as numpy array"""
  if test_name not in traj_dict:
    print("[ERROR] Test name '%s' not found in trajectories." % test_name)
    print("Available keys: %s" % ", ".join(sorted(traj_dict.keys())))
    sys.exit(1)
  waypoints = np.array(traj_dict[test_name], dtype=float)
  print("[INFO] Waypoints for %s:\n%s" % (test_name, waypoints))
  return waypoints


def parse_test_name():
  if len(sys.argv) < 2:
    print("[ERROR] No test name provided.")
    print("Usage: rosrun rs_extractor2 mov_ee_wps.py test_001")
    sys.exit(1)
  return sys.argv[1]

def load_trajectories(path):
  if not os.path.exists(path):
    rospy.logerr("Trajectory file not found: %s" % path)
    sys.exit(1)
  with open(path, "r") as f:
    return json.load(f)

def pose_to_mat(p, q):
  T = quaternion_matrix(q)
  T[0, 3] = p[0]
  T[1, 3] = p[1]
  T[2, 3] = p[2]
  return T

def interpolate_waypoints(points, step=0.01):
  """
  Generate interpolated waypoints spaced ~step meters apart
  between each consecutive pair of input waypoints.
  """
  interp_points = []
  for i in range(len(points) - 1):
    p1 = np.array(points[i])
    p2 = np.array(points[i + 1])
    vec = p2 - p1
    dist = np.linalg.norm(vec)
    if dist < 1e-6:
      interp_points.append(p1)
      continue
    num_steps = int(dist / step)
    for j in range(num_steps + 1):
      alpha = float(j) / num_steps
      interp_points.append(p1 + alpha * vec)
  interp_points.append(points[-1])  # ensure last point included
  return np.array(interp_points)

# ----------------------------------------------------------- Main
def main():
  # Parse test name (e.g. "test_001")
  test_name = parse_test_name()

  # Load trajectory dictionary and extract points
  traj_dict = load_trajectories(TRAJ_FILE)
  if test_name not in traj_dict:
    rospy.logerr("Test name '%s' not found in trajectories file." % test_name)
    sys.exit(1)

  waypoints = np.array(traj_dict[test_name])
  rospy.loginfo("[INFO] Loaded %d base waypoints for %s" %
                (len(waypoints), test_name))

  # Initialize ROS node
  rospy.loginfo("[%s]: Initializing node: %s ..." % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manip = WaypointManager()

  # Extend trajectory (loop waypoints)
  wps_extended = np.tile(waypoints, (loop_lim, 1))
  rospy.loginfo("[INFO] Total repeated waypoints: %d (looped %d×)" %
                (len(wps_extended), loop_lim))

  rospy.sleep(post_wp_gen_sleep_secs)

  # Compute and execute joint trajectory
  joint_traj = manip.compute_joint_trajectory(wps_extended)
  rospy.loginfo("[INFO] Generated joint trajectory with %d valid points." %
                len(joint_traj))

  if joint_traj is not None and len(joint_traj) > 0:
    success = manip.exec_joint_trajectory(joint_traj)
  else:
    rospy.logerr("[ERROR] exec_joint_trajectory(): Empty trajectory.")
    success = False

  if not success:
    rospy.logwarn("[%s]: Some waypoints failed IK or motion execution." %
                  script_name)

  manip.clean_shutdown()
  rospy.on_shutdown(manip.clean_shutdown)
  rospy.loginfo("[%s]: Completed execution for %s" % (script_name, test_name))


if __name__ == '__main__':
  main()
