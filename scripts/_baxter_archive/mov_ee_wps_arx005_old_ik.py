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


# ---------------------------------------------------- Helper Functions
def parse_test_name():
  """Read the test name from command line"""
  if len(sys.argv) < 2:
    print("[ERROR] No test name provided.")
    print("Usage: rosrun rs_extractor2 mov_ee_wps.py test_001")
    sys.exit(1)
  test_name = sys.argv[1].strip()
  print("[INFO] Selected test: %s" % test_name)
  return test_name


def load_trajectories(file_path):
  """Load JSON dictionary of trajectories"""
  if not os.path.exists(file_path):
    print("[ERROR] Trajectories file not found: %s" % file_path)
    sys.exit(1)
  with open(file_path, "r") as f:
    data = json.load(f)
  print("[INFO] Loaded %d trajectories." % len(data))
  return data


def extract_waypoints(test_name, traj_dict):
  """Extract and return waypoints as numpy array"""
  if test_name not in traj_dict:
    print("[ERROR] Test name '%s' not found in trajectories." % test_name)
    print("Available keys: %s" % ", ".join(sorted(traj_dict.keys())))
    sys.exit(1)
  waypoints = np.array(traj_dict[test_name], dtype=float)
  print("[INFO] Waypoints for %s:\n%s" % (test_name, waypoints))
  return waypoints


# ------------------------------------------------------- Manipulation Class
class WaypointManager(object):
  def __init__(self):
    self._speed = mov_speed
    self._accuracy = accuracy
    self._arm = limb
    self._limb = baxter_interface.Limb(self._arm)
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Getting robot state... ")
    print("Enabling robot... ")
    self._rs.enable()
    self.ik_nodespace = "ExternalTools/" + limb + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

  def exec_wp(self, waypoint):
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    pose = PoseStamped(
      header=hdr,
      pose=Pose(
        position=Point(x=waypoint[0], y=waypoint[1], z=waypoint[2]),
        orientation=Quaternion(x=rot_x, y=rot_y, z=rot_z, w=rot_w)
      )
    )
    print("ee pose -> x: %.3f, y: %.3f, z: %.3f" % (waypoint[0], waypoint[1], waypoint[2]))
    self.ikreq.pose_stamp = [pose]

    try:
      rospy.wait_for_service(self.ik_nodespace, 5.0)
      resp = self.iksvc(self.ikreq)
    except (rospy.ServiceException, rospy.ROSException) as e:
      rospy.logerr("Service call failed: %s" % (e,))
      return False

    if not resp.isValid[0]:
      print("INVALID POSE - No valid IK solution found.")
      return False

    limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
    self._limb.set_joint_position_speed(self._speed)
    self._limb.move_to_joint_positions(limb_joints, timeout=20.0, threshold=self._accuracy)
    print("MOVED.\n")
    return True

  def exec_all_wps(self, waypoints):
    ok = True
    for waypoint in waypoints:
      success = self.exec_wp(waypoint)
      if not success:
        ok = False
    return ok

  def clean_shutdown(self):
    # print("\nExiting example...")
    if not self._init_state:
      print("Disabling robot...")
      self._rs.disable()
    return True

  def compute_joint_trajectory(self, waypoints):
    """
    Compute joint-space trajectory by solving IK for each waypoint.
    Returns an array of joint angle vectors (Nx7).
    """
    joint_traj = []
    for i, wp in enumerate(waypoints):
      hdr = Header(stamp=rospy.Time.now(), frame_id='base')
      pose = PoseStamped(
        header=hdr,
        pose=Pose(
          position=Point(x=wp[0], y=wp[1], z=wp[2]),
          orientation=Quaternion(x=rot_x, y=rot_y, z=rot_z, w=rot_w)
        )
      )
      self.ikreq.pose_stamp = [pose]
      try:
        rospy.wait_for_service(self.ik_nodespace, 3.0)
        resp = self.iksvc(self.ikreq)
        if not resp.isValid[0]:
          rospy.logwarn("Invalid IK at waypoint %d" % i)
          continue
        joint_angles = np.array(resp.joints[0].position)
        joint_traj.append(joint_angles)
      except (rospy.ServiceException, rospy.ROSException) as e:
        rospy.logerr("IK service failed at wp %d: %s" % (i, e))
        continue
    if not joint_traj:
      rospy.logerr("No valid joint trajectory points computed!")
    return np.array(joint_traj)
  def exec_joint_trajectory(self, joint_traj):
    """
    Executes precomputed joint-space trajectory sequentially.
    """
    if joint_traj is None or len(joint_traj) == 0:
      rospy.logwarn("No valid joint trajectory to execute.")
      return False

    joint_names = self._limb.joint_names()
    self._limb.set_joint_position_speed(self._speed)

    for idx, q in enumerate(joint_traj):
      limb_joints = dict(zip(joint_names, q))
      print("Moving to joint point %d/%d" % (idx + 1, len(joint_traj)))
      self._limb.move_to_joint_positions(limb_joints, timeout=15.0,
                                        threshold=self._accuracy)
    print("Joint trajectory complete.")
    return True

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
  # Parse test name from CLI
  test_name = parse_test_name()

  # Load trajectory dictionary and extract test waypoints
  traj_dict = load_trajectories(TRAJ_FILE)
  waypoints = extract_waypoints(test_name, traj_dict)

  print("[INFO] Loaded %d base waypoints for %s" %
        (len(waypoints), test_name))

  # Initialize ROS node and manipulator
  rospy.loginfo("[%s]: Initializing node: %s ..." %
                (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manip = WaypointManager()

  # Repeat the trajectory (looping)
  wps_extended = np.tile(waypoints, (loop_lim, 1))
  print("[INFO] Total repeated waypoints: %d (looped %d×)" %
        (len(wps_extended), loop_lim))
  rospy.sleep(post_wp_gen_sleep_secs)

  # Compute joint-space trajectory
  joint_traj = manip.compute_joint_trajectory(wps_extended)
  print("[INFO] Generated joint trajectory with %d valid points." % len(joint_traj))

  # Execute motion in joint space
  success = manip.exec_joint_trajectory(joint_traj)
  if not success:
    rospy.logwarn("[%s]: Some waypoints failed IK or motion execution." % script_name)

  # Clean shutdown
  manip.clean_shutdown()
  rospy.on_shutdown(manip.clean_shutdown)
  rospy.loginfo("[%s]: Completed execution for %s" %
                (script_name, test_name))


if __name__ == '__main__':
  main()
