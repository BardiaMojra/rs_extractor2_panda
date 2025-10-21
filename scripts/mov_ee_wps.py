#!/usr/bin/env python


"""
  Baxter move end effector to 6d pose and computer inverse kinematics
  automatically.
"""

# dep
import argparse
from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import json
import pandas as pd
import rospy
import os
import baxter_interface
import numpy as np
import struct
import ast
import pdb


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


# --------------------------------------------------------------------- config
limb = "left" # right or left
mov_speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"
init_pose_xyz = [0.467657276182, 1.03632715358, 0.562434023692] # center center

# ---- IK/motion tunables ----
ik_timeout = 5.0        # seconds to wait for IK service each query
ik_retry_dz = 0.01      # meters to nudge Z up/down on retry (0 disables)
ik_max_retries = 2      # first: +dz, second: -dz


# ------------------------------------------------- test waypoints
# test 08 - left center top - left center down
# bags/test_008_lct-lcd_r001.bag
loop_lim = 5
# test_waypoints = np.array([
# [0.223168858916, 1.03632715358, 0.55], # - left center top
# [0.223168858916, 1.03632715358, 0.30], # - left center bottom
# ])


# lattice_pts = 10
# wps_a = test_waypoints[0,:]
# wps_b = test_waypoints[1,:]

# ------------------------------------------------ gripper orientation - fixed

rot_x =-0.583 #028843698
rot_y = 0.407 #520456862
rot_z = 0.269 #104916197
rot_w = 0.649 #297303809


# -------------------------------------------------------- waypoint boundaries
x_min = 0
x_max = 1
y_min = 0
y_max = 1
z_min = 0
z_max = 1


# ----------------------------------------------------- waypoint manager class
class waypoint_manipulation_manager(object): # waypoint manager
  def __init__(self):
    # ------------------------------------------- General
    self._speed = mov_speed
    self._accuracy = accuracy
    self.waypoints = list()
    self._x_min = x_min # boundaries (m meters)
    self._x_max = x_max
    self._y_min = y_min
    self._y_max = y_max
    self._z_min = z_min
    self._z_max = z_max

    # ------------- Create baxter_interface limb instance
    self._arm = limb
    self._limb = baxter_interface.Limb(self._arm)

    # --------------------------  Verify robot is enabled
    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()

    # -----------------------------  Create Navigator I/O
    self._navigator_io = baxter_interface.Navigator(self._arm)

    # --------------------  create IK service client node
    # rospy.init_node("rsdk_ik_service_client")
    self.ik_nodespace = "ExternalTools/" + limb \
                        + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

  def load_init_pose_fromVar(self):
    xyz = np.array(init_pose_xyz)
    xyz = xyz.reshape(1,-1)
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    self.waypoints = xyzxyzw.transpose()
    return self.waypoints

  # def parse_waypoints(self, waypoints_input):
  #   # Try parsing JSON string
  #   try:
  #     wps = json.loads(waypoints_input)
  #     return np.array(wps)
  #   except:
  #     # Otherwise, assume it's a file path
  #     try:
  #       wps = np.loadtxt(waypoints_input, delimiter=",")
  #       return np.array(wps)
  #     except Exception as e:
  #       print("ERROR: Cannot parse waypoints input: %s" % e)
  #       sys.exit(1)



  def load_waypoints_var(self, test_waypoints, loop_lim):
    xyz = np.array(test_waypoints)
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    wps = xyzxyzw.copy()
    for i in range(loop_lim-1):
      wps = np.vstack((wps, xyzxyzw))
    self.waypoints = wps
    print("mov_ee_wps[ln:0175]: loaded waypoints: %s:" % self.waypoints )
    return self.waypoints

  def load_init_pose_fromFile(self):
    xyz = np.loadtxt(waypoints_npfile, delimiter=",")
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    self.waypoints = xyzxyzw[0,:]
    return self.waypoints

  def load_waypoints(self):
    xyz = np.loadtxt(waypoints_npfile, delimiter=",")
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    self.waypoints = xyzxyzw
    return self.waypoints

  def gen_waypoints(self):
    Xs = list()
    Ys = list()
    Zs = list()
    for i in range(waypoints_num):
      # ------------------------------  cartesian constraint
      x = np.random.uniform(x_min, x_max)
      y = np.random.uniform(y_min, y_max)
      z = np.random.uniform(z_min, z_max)
      Xs.append(x)
      Ys.append(y)
      Zs.append(z)
    xyz = np.vstack((Xs,Ys,Zs)).transpose()
    self.waypoints = xyz
    # df = pd.DataFrame(df, columns=(['x','y','z']))
    return self.waypoints
    # end of gen_waypoints()


  def exec_wp(self, waypoint):
    """Compute IK and move to a single 6D pose, with small Z retries if needed."""
    base_xyz = np.array([waypoint[0], waypoint[1], waypoint[2]], dtype=float)

    def _attempt_move(xyz):
      hdr = Header(stamp=rospy.Time.now(), frame_id='base')
      pose = PoseStamped(
        header=hdr,
        pose=Pose(
          position=Point(x=xyz[0], y=xyz[1], z=xyz[2]),
          orientation=Quaternion(x=rot_x, y=rot_y, z=rot_z, w=rot_w),
        ),
      )
      print("ee pose -> %s" % _fmt_pos(xyz))

      self.ikreq.pose_stamp = [pose]
      try:
        rospy.wait_for_service(self.ik_nodespace, ik_timeout)
        resp = self.iksvc(self.ikreq)
      except (rospy.ServiceException, rospy.ROSException) as e:
        rospy.logerr("IK service call failed: %s" % (e,))
        return False

      # Baxter IK returns arrays
      if not getattr(resp, "isValid", None) or len(resp.isValid) == 0:
        print("INVALID POSE - IK returned empty/invalid response.")
        return False

      if not resp.isValid[0]:
        return False

      # Move
      self._limb.set_joint_position_speed(self._speed)
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      self._limb.move_to_joint_positions(limb_joints, timeout=20.0,
                                        threshold=self._accuracy)
      print("MOVED")
      return True

    # 1) Try the requested waypoint
    if _attempt_move(base_xyz):
      return True

    # 2) If IK failed and retries are enabled, try small Z nudges
    if ik_retry_dz > 0.0 and ik_max_retries > 0:
      # First nudge: +dz
      if ik_max_retries >= 1:
        xyz_up = base_xyz.copy()
        xyz_up[2] += ik_retry_dz
        print("IK retry (+dz): %s" % _fmt_pos(xyz_up))
        if _attempt_move(xyz_up):
          return True
      # Second nudge: -dz
      if ik_max_retries >= 2:
        xyz_dn = base_xyz.copy()
        xyz_dn[2] -= ik_retry_dz
        print("IK retry (-dz): %s" % _fmt_pos(xyz_dn))
        if _attempt_move(xyz_dn):
          return True

    print("INVALID POSE - No Valid IK after retries for %s" % _fmt_pos(base_xyz))
    return False


  def exec_all_wps(self, waypoints):
    all_ok = True
    for waypoint in waypoints:
      ok = self.exec_wp(waypoint)
      if not ok:
        all_ok = False
        # If you prefer to stop on first failure, `return False` here instead.
    return all_ok

  def exec_traj(self):
    rospy.sleep(1.0)
    rospy.loginfo("[%s]:Waypoint execution started.\n" % (script_name))
    print("  Press Ctrl-C to stop...")

    # Set joint position speed ratio for execution
    self._limb.set_joint_position_speed(self._speed)
    loop_cntr = 0
    # Loop until program is exited
    while not rospy.is_shutdown():
      loop_cntr += 1
      print("Waypoint playback loop #%d " % (loop_cntr,))
      if rospy.is_shutdown():
        break
      self._limb.move_to_joint_positions(self.waypoints, timeout=20.0,
                                            threshold=self._accuracy)
      rospy.sleep(3.0)
    self._limb.set_joint_position_speed(mov_speed)

  def clean_shutdown(self):
      print("\nExiting example...")
      if not self._init_state:
          print("Disabling robot...")
          self._rs.disable()
      return True

# def parse_waypoints():
#   if len(sys.argv) < 2:
#     print("[ERROR] No waypoints provided.")
#     print("Usage: rosrun rs_extractor2 mov_ee_wps.py '[[x1,y1,z1],[x2,y2,z2]]'")
#     sys.exit(1)
#   arg_str = sys.argv[1]
#   # Try JSON first, fallback to literal_eval
#   try:
#     waypoints = json.loads(arg_str)
#   except Exception:
#     try:
#       waypoints = ast.literal_eval(arg_str)
#     except Exception as e:
#       print("[ERROR] Failed to parse waypoints: %s" % e)
#       print("Received string: %s" % arg_str)
#       sys.exit(1)
#   # Validate structure
#   if not isinstance(waypoints, list) or not all(isinstance(w, list) for w in waypoints):
#     print("[ERROR] Invalid waypoint format. Expected [[x,y,z], [x,y,z], ...]")
#     sys.exit(1)
#   print("[INFO] Parsed waypoints: %s" % waypoints)
#   return waypoints

def parse_waypoints():
  if len(sys.argv) < 2:
    print("[ERROR] No waypoints provided.")
    print("Usage: rosrun rs_extractor2 mov_ee_wps.py '[[x1,y1,z1],[x2,y2,z2]]'")
    sys.exit(1)
  arg_str = sys.argv[1]
  # Try JSON first, then Python literal as fallback
  try:
    waypoints = json.loads(arg_str)
  except Exception:
    try:
      waypoints = ast.literal_eval(arg_str)
    except Exception as e:
      print("[ERROR] Failed to parse waypoints: %s" % e)
      print("Received string: %s" % arg_str)
      sys.exit(1)
  if (not isinstance(waypoints, list) or
      not all(isinstance(w, list) and len(w) == 3 for w in waypoints)):
    print("[ERROR] Invalid waypoint format. Expected [[x,y,z], [x,y,z], ...]")
    sys.exit(1)
  print("[INFO] Parsed waypoints: %s" % waypoints)
  return waypoints

def _fmt_pos(p):
  return "x: %.3f, y: %.3f, z: %.3f" % (p[0], p[1], p[2])


def main():
  waypoints = parse_waypoints()
  rospy.loginfo("[%s]:Parsed waypoints: %s" % (script_name, waypoints))
  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manipulator = waypoint_manipulation_manager()
  manipulator.load_waypoints_var(waypoints, loop_lim)
  rospy.sleep(post_wp_gen_sleep_secs)
  # manipulator.exec_all_wps(manipulator.waypoints)
  ok = manipulator.exec_all_wps(manipulator.waypoints)
  if not ok:
    rospy.logwarn("[%s]: Some waypoints could not be reached." % script_name)

  rospy.loginfo("[%s]: Node initialized successfully." % script_name)
  # Register clean shutdown
  manipulator.clean_shutdown()
  rospy.on_shutdown(manipulator.clean_shutdown)


if __name__ == '__main__':
  main()
