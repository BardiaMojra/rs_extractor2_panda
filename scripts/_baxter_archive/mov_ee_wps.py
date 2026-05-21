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
from datetime import datetime
from trac_ik_python.trac_ik import IK
from tf.transformations import quaternion_matrix
import tf
from tf.transformations import quaternion_from_euler
from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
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
timestamp = datetime.now().strftime("[%Y_%m_%d]")
OUTPUT_DIR = "/home/smerx/bags/" + "session_" + timestamp
limb = "left"
mov_speed = 0.3
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # type: ignore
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
    self._limb = baxter_interface.Limb(self._arm) # type: ignore
    self._rs = baxter_interface.RobotEnable() # type: ignore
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
    self.last_valid_mask = []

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
    """
    Compute joint trajectory from Cartesian waypoints.
    Uses TRAC-IK primarily, with Baxter's built-in IK as fallback.
    Tracks per-waypoint IK validity in self.last_valid_mask.
    """
    if not hasattr(self, "ik_solver"):
      rospy.logwarn("TRAC-IK solver not initialized — using Baxter IK only.")
      self.ik_solver = None

    # Ensure this always exists
    self.last_valid_mask = []

    # --- Ensure joint state readiness ---
    rospy.loginfo("Waiting for valid joint states ...")
    timeout = rospy.Time.now() + rospy.Duration(5)
    while rospy.Time.now() < timeout:
      joints = [self._limb.joint_angle(j) for j in self.joint_names]
      if all(a is not None for a in joints):
          break
      rospy.sleep(0.1)

    # --- Build trajectory list ---
    joint_traj = []
    rpy_tol = [0.01, 0.01, 0.01]
    pos_tol = [0.005, 0.005, 0.005]

    for i, wp in enumerate(waypoints):
      x, y, z = wp[:3]
      roll, pitch, yaw = -2.08, 1.29, 0.04  # Baxter fixed orientation

      if not (self._x_min <= x <= self._x_max and
              self._y_min <= y <= self._y_max and
              self._z_min <= z <= self._z_max):
        rospy.logwarn("Waypoint %d likely outside workspace: %.3f, %.3f, %.3f"
                      % (i, x, y, z))

      # --- Build pose ---
      pose = Pose()
      pose.position.x = x
      pose.position.y = y
      pose.position.z = z
      q = quaternion_from_euler(roll, pitch, yaw)
      pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q

      # --- Safe seed vector ---
      seed = [self._limb.joint_angle(j) for j in self.joint_names]
      if any(a is None for a in seed):
        rospy.logwarn("Joint states not yet available; using previous or zero seed.")
        if hasattr(self, "last_valid_seed") and len(self.last_valid_seed) == len(self.joint_names):
          seed = self.last_valid_seed
        else:
          seed = [0.0] * len(self.joint_names)
      self.last_valid_seed = seed

      # --- Try TRAC-IK first ---
      solution = None
      try:
        if self.ik_solver:
          sol = self.ik_solver.get_ik(
            seed,
            pose.position.x, pose.position.y, pose.position.z,
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w,
            pos_tol[0], pos_tol[1], pos_tol[2],
            rpy_tol[0], rpy_tol[1], rpy_tol[2]
          )
          if sol is not None and len(sol) == len(self.joint_names):
            solution = sol
          else:
            rospy.logwarn("TRAC-IK failed at waypoint %d" % i)
      except Exception as e:
        rospy.logwarn("TRAC-IK exception at waypoint %d: %s" % (i, e))

      # --- Fallback: Baxter IK service ---
      if solution is None:
        rospy.logwarn("TRAC-IK failed at waypoint %d, trying Baxter IK..." % i)
        try:
          if not hasattr(self, "iksvc"):
            self.ik_nodespace = "ExternalTools/%s/PositionKinematicsNode/IKService" % self._arm
            self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
            self.ikreq = SolvePositionIKRequest()
          hdr = Header(stamp=rospy.Time.now(), frame_id="base")
          self.ikreq.pose_stamp = [PoseStamped(header=hdr, pose=pose)]
          rospy.wait_for_service(self.ik_nodespace, 2.0)
          resp = self.iksvc(self.ikreq)
          if resp.isValid[0]:
            solution = list(resp.joints[0].position)
          else:
            rospy.logwarn("Baxter IK invalid at waypoint %d" % i)
        except Exception as e:
          rospy.logwarn("Baxter IK service failed: %s" % str(e))

      # --- Record outcome ---
      if solution is not None:
        joint_traj.append(solution)
        self.last_valid_mask.append(True)
      else:
        rospy.logwarn("Both IK solvers failed at waypoint %d" % i)
        self.last_valid_mask.append(False)

    # --- Summary ---
    valid_count = sum(self.last_valid_mask)
    rospy.loginfo("IK Summary: %d/%d waypoints valid." % (valid_count, len(waypoints)))

    if valid_count == 0:
      rospy.logerr("No valid IK solutions found.")
    else:
      rospy.loginfo("Generated joint trajectory with %d valid points." % valid_count)

    return joint_traj



  def exec_joint_trajectory(self, joint_traj):
    if joint_traj is None or len(joint_traj) == 0:
      rospy.logerr("exec_joint_trajectory(): Empty trajectory; skipping.")
      return False

    self._limb.set_joint_position_speed(self._speed)
    joint_names = self._limb.joint_names()
    total = len(joint_traj)
    success_count = 0
    exec_success_mask = [False] * total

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
        exec_success_mask[i] = True
      except Exception as e:
        rospy.logwarn("Move failed at point %d: %s" % (i, str(e)))
      rospy.sleep(0.25)

    rospy.loginfo("Completed %d/%d trajectory points." % (success_count, total))

    # Combine with IK validity if available
    if hasattr(self, "last_valid_mask") and len(self.last_valid_mask) == total:
      self.last_valid_mask = [
        ik_valid and exec_ok
        for ik_valid, exec_ok in zip(self.last_valid_mask, exec_success_mask)
      ]
    else:
      self.last_valid_mask = exec_success_mask

    all_success = success_count == total
    if all_success:
      rospy.loginfo("All trajectory points executed successfully.")
    else:
      rospy.logwarn("Some trajectory points failed to execute.")

    return all_success
  # -------------------- Housekeeping ---------------------

  def clean_shutdown(self):
    print("\nExiting example...")
    if not self._rs.state().enabled:
      print("Disabling robot...")
      self._rs.disable()
    return True



def write_test_log(test_name, results):
  log_path = OUTPUT_DIR + "/test_%s.log" % test_name
  with open(log_path, "w") as f:
    for i, res in enumerate(results):
      f.write("Waypoint %d: %s\n" % (i, "SUCCESS" if res else "FAILED"))
    overall = "SUCCESS" if all(results) else "FAILED"
    f.write("RESULT: %s\n" % overall)
  print("[INFO] Test log written to %s" % log_path)
  return overall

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

def ensure_dir(path):
  if not os.path.exists(path):
    try:
      os.makedirs(path)
    except OSError:
      pass

def write_detailed_test_log(test_name, waypoints, joint_traj, ik_mask, exec_success):
  """
  Writes a detailed per-test log:
    - Each waypoint: SUCCESS/FAILED, XYZ, IK validity
    - If available, logs corresponding joint trajectory values
    - Final RESULT line (PASS/FAIL)
  """
  ensure_dir(OUTPUT_DIR)
  log_path = os.path.join(OUTPUT_DIR, "test_%s.log" % test_name)
  all_ok = bool(ik_mask) and all(ik_mask) and bool(exec_success)

  with open(log_path, "w") as f:
    f.write("=== Test Log for %s ===\n" % test_name)
    f.write("Total waypoints: %d\n" % len(waypoints))
    f.write("Joint trajectory points: %d\n\n" %
            (0 if joint_traj is None else len(joint_traj)))

    for i, pt in enumerate(waypoints):
      status = "SUCCESS" if ik_mask[i] else "FAILED"
      f.write("Waypoint %03d: %-7s  (x=%.3f, y=%.3f, z=%.3f)\n" %
              (i, status, pt[0], pt[1], pt[2]))

    f.write("\n--- Joint Trajectory Data ---\n")
    if joint_traj:
      for j, joints in enumerate(joint_traj):
        jdata = ", ".join(["%.4f" % val for val in joints])
        f.write("  Point %03d: %s\n" % (j, jdata))
    else:
      f.write("  [No valid joint trajectory]\n")

    f.write("\nRESULT: %s\n" % ("PASS" if all_ok else "FAIL"))

  rospy.loginfo("[INFO] Detailed log written: %s" % log_path)
  return log_path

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

  # Initialize ROS node and manipulator
  rospy.loginfo("[%s]: Initializing node: %s ..." % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manip = WaypointManager()

  # Extend trajectory (loop waypoints)
  wps_extended = np.tile(waypoints, (loop_lim, 1))
  rospy.loginfo("[INFO] Total repeated waypoints: %d (looped %d×)" %
                (len(wps_extended), loop_lim))

  rospy.sleep(post_wp_gen_sleep_secs)

  # Compute joint trajectory
  joint_traj = manip.compute_joint_trajectory(wps_extended)
  jt_len = 0 if joint_traj is None else len(joint_traj)
  rospy.loginfo("[INFO] Generated joint trajectory with %d valid points." % jt_len)

  # Try to get per-waypoint IK validity
  if hasattr(manip, "last_valid_mask") and isinstance(manip.last_valid_mask, (list, np.ndarray)):
    ik_mask = list(bool(x) for x in manip.last_valid_mask)
    if len(ik_mask) != len(wps_extended):
      rospy.logwarn("[WARN] IK mask length (%d) != waypoints length (%d); rebuilding fallback mask."
                    % (len(ik_mask), len(wps_extended)))
      ik_mask = [True if i < jt_len else False for i in range(len(wps_extended))]
  else:
    ik_mask = [True if i < jt_len else False for i in range(len(wps_extended))]

  # Execute joint trajectory if any
  if jt_len > 0:
    exec_success = manip.exec_joint_trajectory(joint_traj)
  else:
    rospy.logerr("[ERROR] exec_joint_trajectory(): Empty trajectory.")
    exec_success = False

  if not exec_success:
    rospy.logwarn("[%s]: Some waypoints failed IK or motion execution." % script_name)

  # Write detailed log including all trajectories and pass/fail status
  write_detailed_test_log(test_name, wps_extended, joint_traj, ik_mask, exec_success)

  manip.clean_shutdown()
  rospy.on_shutdown(manip.clean_shutdown)
  rospy.loginfo("[%s]: Completed execution for %s" % (script_name, test_name))


if __name__ == '__main__':
  main()
