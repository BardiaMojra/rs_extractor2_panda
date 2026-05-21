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

  def parse_waypoints(self, waypoints_input):
    # Try parsing JSON string
    try:
      wps = json.loads(waypoints_input)
      return np.array(wps)
    except:
      # Otherwise, assume it's a file path
      try:
        wps = np.loadtxt(waypoints_input, delimiter=",")
        return np.array(wps)
      except Exception as e:
        print("ERROR: Cannot parse waypoints input: %s" % e)
        sys.exit(1)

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
    """ Computes inverse kinematics for a given 6D pose """
    # pdb.set_trace()

    # create the ROS msg
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    poses = {
      'left': PoseStamped(
        header=hdr,
        pose=Pose(
          position=Point(
            x = waypoint[0],
            y = waypoint[1],
            z = waypoint[2],
          ),
          orientation=Quaternion(
            x = rot_x, #waypoint[3],
            y = rot_y, #waypoint[4],
            z = rot_z, #waypoint[5],
            w = rot_w, #waypoint[6],
          ),
        ),
      ),
    }

    print("ee pose: %s" % str(poses['left'].pose.position) )

    # ---------------------------- move end-effector
    # self.ikreq.pose_stamp = []
    # self.ikreq.pose_stamp.append(poses[limb])
    self.ikreq.pose_stamp = [poses[limb]]
    try:
      rospy.wait_for_service(self.ik_nodespace, 5.0)
      resp = self.iksvc(self.ikreq)
      # print("try:")
      # print(" IK resp: %s" % str(resp))
      IK_jointangles_names = resp.joints[0].name
      # pdb.set_trace()
      IK_jointangles = resp.joints[0].position
      IK_solValid = resp.isValid
      # print("IK solution: joint names: %s" % str(IK_jointangles_names))
      # print("IK solution: joint angles: %s" % str(IK_jointangles))
      # print("IK solution: valid: %s" % str(IK_solValid))
      # print("\n\nMove to: joint angles: %s" % str(IK_jointangles))
      # Set joint position speed ratio for execution
      self._limb.set_joint_position_speed(self._speed)
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      self._limb.move_to_joint_positions(limb_joints, timeout=20.0,
                                            threshold=self._accuracy)
      print("MOVED???\n\n\n")

    except (rospy.ServiceException, rospy.ROSException), e: # type: ignore
      rospy.logerr("Service call failed: %s" % (e,)) # type: ignore
      print("except: %s", e) # type: ignore
      print("except: %s", rospy.ServiceException)
      print("except: %s", rospy.ROSException)
      return 1

    # Check if result valid, and type of seed ultimately used to get solution
    # convert rospy's string representation of uint8[]'s to int's
    resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
    if (resp_seeds[0] != resp.RESULT_INVALID):
      print("IK valid: ") # %s" % str(IK_solValid))
      seed_str = {
                  self.ikreq.SEED_USER: 'User Provided Seed',
                  self.ikreq.SEED_CURRENT: 'Current Joint Angles',
                  self.ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                  }.get(resp_seeds[0], 'None')
      print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" %
            (seed_str,))
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      # print("\nIK Joint Solution:\n %s", limb_joints)
      print("------------------")
    else:
      print("INVALID POSE - No Valid Joint Solution Found.")
    return
    # end of exec_wp()


  def exec_all_wps(self, waypoints):
    for waypoint in waypoints:
      self.exec_wp(waypoint)
    return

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

def parse_waypoints():
  if len(sys.argv) < 2:
    print("[ERROR] No waypoints provided.")
    print("Usage: rosrun rs_extractor2 mov_ee_wps.py '[[x1,y1,z1],[x2,y2,z2]]'")
    sys.exit(1)

  arg_str = sys.argv[1]

  # Try JSON first, fallback to literal_eval
  try:
    waypoints = json.loads(arg_str)
  except Exception:
    try:
      waypoints = ast.literal_eval(arg_str)
    except Exception as e:
      print("[ERROR] Failed to parse waypoints: %s" % e)
      print("Received string: %s" % arg_str)
      sys.exit(1)

  # Validate structure
  if not isinstance(waypoints, list) or not all(isinstance(w, list) for w in waypoints):
    print("[ERROR] Invalid waypoint format. Expected [[x,y,z], [x,y,z], ...]")
    sys.exit(1)

  print("[INFO] Parsed waypoints: %s" % waypoints)
  return waypoints


def main():
  # waypoints = parse_waypoints()
  rospy.loginfo("[%s]:Parsed waypoints: %s" % (script_name, waypoints))
  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manipulator = waypoint_manipulation_manager()
  manipulator.load_waypoints_var(waypoints, loop_lim)
  rospy.sleep(post_wp_gen_sleep_secs)
  manipulator.exec_all_wps(manipulator.waypoints)
  rospy.loginfo("[%s]: Node initialized successfully." % script_name)
  # Register clean shutdown
  manipulator.clean_shutdown()
  rospy.on_shutdown(manipulator.clean_shutdown)


if __name__ == '__main__':
  main()
