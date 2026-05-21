#!/usr/bin/env python


"""
  Baxter move end effector to 6d pose and computer inverse kinematics
  automatically.
"""

# dep
import argparse
from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys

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
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"
init_pose_xyz = [0.467657276182, 1.03632715358, 0.562434023692] # center center



## test to reach all waypoints in dlo set 001
# waypoints
l1 = [0.35, 1.10, 0.60]
l2 = [0.35, 1.15, 0.60]
l3 = [0.35, 1.30, 0.60]
l4 = [0.35, 1.10, 0.45]
l5 = [0.35, 1.15, 0.45]
l6 = [0.35, 1.30, 0.45]
l7 = [0.35, 1.00, 0.30]
l8 = [0.35, 1.15, 0.30]
l9 = [0.35, 1.30, 0.30]

# all center have x = 0.50
c1 = [0.50, 1.10, 0.65]
c2 = [0.50, 1.15, 0.65]
c3 = [0.50, 1.30, 0.65]
c4 = [0.50, 1.10, 0.50]
c5 = [0.50, 1.15, 0.50]
c6 = [0.50, 1.30, 0.50]
c7 = [0.50, 1.10, 0.30]
c8 = [0.50, 1.15, 0.30]
c9 = [0.50, 1.30, 0.30]

# all right have x = 0.65
r1 = [0.65, 1.10, 0.70]
r2 = [0.65, 1.25, 0.70]
r3 = [0.60, 1.30, 0.70] #
r4 = [0.65, 1.10, 0.50]
r5 = [0.65, 1.25, 0.50]
r6 = [0.60, 1.30, 0.50] #
r7 = [0.65, 1.10, 0.30]
r8 = [0.65, 1.25, 0.30]
r9 = [0.60, 1.30, 0.30] #

wpoints = [l1, l2, l3, l4, l5, l6, l7, l8, l9,
           c1, c2, c3, c4, c5, c6, c7, c8, c9,
           r1, r2, r3, r4, r5, r6, r7, r8, r9]
# wpoints = [ r3, r6, r9]
# ------------------------------------------------- test waypoints
# test 08 - left center top - left center down
# bags/test_008_lct-lcd_r001.bag
loop_lim = 1
test_waypoints = np.array(wpoints)


# lattice_pts = 10
# wps_a = test_waypoints[0,:]
# wps_b = test_waypoints[1,:]

# ------------------------------------------------ gripper orientation - fixed
rot_x =-0.583028843698
rot_y = 0.407520456862
rot_z = 0.269104916197
rot_w = 0.649297303809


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
    self._speed = speed
    self._accuracy = accuracy
    self.waypoints = list()
    self._x_min = x_min # boundaries (m meters)
    self._x_max = x_max
    self._y_min = y_min
    self._y_max = y_max
    self._z_min = z_min
    self._z_max = z_max


    # ------------- init mov_ee node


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
    # pdb.set_trace()

    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    self.waypoints = xyzxyzw.transpose()
    return self.waypoints

  def load_waypoints_var(self, test_waypoints, loop_lim):
    # xyz = np.loadtxt(waypoints_npfile, delimiter=",")
    xyz = np.array(test_waypoints)





    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))


    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    wps = xyzxyzw.copy()

    for i in range(loop_lim-1):
      wps = np.vstack((wps, xyzxyzw))
    self.waypoints = wps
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
    """
    Generate 6D waypoints with xyz constraints.
    """
    # if value:
    #   print("Waypoint Recorded")
    #   self._waypoints.append(self._limb.joint_angles())
    Xs = list()
    Ys = list()
    Zs = list()
    for i in range(waypoints_num):
      # ------------------------------  cartesian constraint
      x = np.random.uniform(x_min, x_max)
      y = np.random.uniform(y_min, y_max)
      z = np.random.uniform(z_min, z_max)
      # ---------------------------------  radial constraint
      # x = np.random.uniform(x_min, x_max)
      # y_max = math.sqrt( r**2 - x**2 )
      # y_min = -y_max
      # y = np.random.uniform(y_min, y_max)
      # z_max = math.sqrt( r**2 - y**2 - x**2 )
      # z_min = -z_max
      # z = np.random.uniform(z_min, z_max)
      Xs.append(x)
      Ys.append(y)
      Zs.append(z)
    xyz = np.vstack((Xs,Ys,Zs)).transpose()
    self.waypoints = xyz
    # df = pd.DataFrame(df, columns=(['x','y','z']))
    return self.waypoints
    # end of gen_waypoints()


  def exec_wp(self, waypoint):
    """
    Computes inverse kinematics for a given 6D pose
    """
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
      # 'right': PoseStamped(
      #   header=hdr,
      #   pose=Pose(
      #     position=Point(
      #       x = waypoint[0],
      #       y = waypoint[1],
      #       z = waypoint[2],
      #     ),
      #     orientation=Quaternion(
      #       x = rot_x, #waypoint[3],
      #       y = rot_y, #waypoint[4],
      #       z = rot_z, #waypoint[5],
      #       w = rot_w, #waypoint[6],
      #     ),
      #   ),
      # ),
    }

    print("ee pose: %s" % str(poses))

    # ---------------------------- move end-effector
    # self.ikreq.pose_stamp = []
    # self.ikreq.pose_stamp.append(poses[limb])
    self.ikreq.pose_stamp = [poses[limb]]
    try:
      rospy.wait_for_service(self.ik_nodespace, 5.0)
      resp = self.iksvc(self.ikreq)

      print("try:")
      print(" IK resp: %s" % str(resp))
      IK_jointangles_names = resp.joints[0].name
      # pdb.set_trace()
      IK_jointangles = resp.joints[0].position
      IK_solValid = resp.isValid

      # print("IK solution: joint names: %s" % str(IK_jointangles_names))
      # print("IK solution: joint angles: %s" % str(IK_jointangles))
      # print("IK solution: valid: %s" % str(IK_solValid))


      # pdb.set_trace()

      print("\n\nMove to: joint angles: %s" % str(IK_jointangles))

      # Set joint position speed ratio for execution
      self._limb.set_joint_position_speed(self._speed)

      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      self._limb.move_to_joint_positions(limb_joints, timeout=20.0,
                                            threshold=self._accuracy)

      print("MOVED???\n\n\n")

      # pdb.set_trace()

      #

    except (rospy.ServiceException, rospy.ROSException), e: # type: ignore
      rospy.logerr("Service call failed: %s" % (e,)) # type: ignore
      print("except: %s", e) # type: ignore
      print("except: %s", rospy.ServiceException)
      print("except: %s", rospy.ROSException)




      return 1

    # Check if result valid, and type of seed ultimately used to get solution
    # convert rospy's string representation of uint8[]'s to int's
    resp_seeds = struct.unpack('<%dB' % len(resp.result_type),
                               resp.result_type)
    if (resp_seeds[0] != resp.RESULT_INVALID):

      print("IK valid: %s" % str(IK_solValid))

      seed_str = {
                  self.ikreq.SEED_USER: 'User Provided Seed',
                  self.ikreq.SEED_CURRENT: 'Current Joint Angles',
                  self.ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                  }.get(resp_seeds[0], 'None')
      print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" %
            (seed_str,))
      # Format solution into Limb API-compatible dictionary
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      print("\nIK Joint Solution:\n %s", limb_joints)
      print("------------------")
      print("Response Message:\n %s", resp)
    else:
      print("INVALID POSE - No Valid Joint Solution Found.")
    return
    # end of exec_wp()


  def exec_all_wps(self, waypoints):
    """
    Computes joint angles for a given list of 6D poses
    """
    # joint_angles = list()
    # pdb.set_trace()

    for waypoint in waypoints:
      self.exec_wp(waypoint)

    return

  def exec_traj(self):
    """
    Loops playback of recorded joint position waypoints until program is
    exited
    """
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
      # for waypoint in self.waypoints:
      if rospy.is_shutdown():
        break

      # pdb.set_trace()

      self._limb.move_to_joint_positions(self.waypoints, timeout=20.0,
                                            threshold=self._accuracy)
      # Sleep for a few seconds between playback loops
      rospy.sleep(3.0)

    # Set joint position speed back to default
    self._limb.set_joint_position_speed(0.3)

  def clean_shutdown(self):
      print("\nExiting example...")
      if not self._init_state:
          print("Disabling robot...")
          self._rs.disable()
      return True




def main():


  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manipulator = waypoint_manipulation_manager()

  # manipulator.gen_waypoints()
  # manipulator.load_waypoints()
  # manipulator.load_init_pose_fromFile()
  # pdb.set_trace()
  # manipulator.load_init_pose_fromVar()
  manipulator.load_waypoints_var(test_waypoints, loop_lim)



  rospy.loginfo("[%s]:Generated %s waypoints and joint angles successfully. \
    \n In %s seconds will begin arm movement.\n" % (script_name, waypoints_num, \
      post_wp_gen_sleep_secs))

  rospy.sleep(post_wp_gen_sleep_secs)

  # manipulaor.gen_traj()
  # manipulator.exec_all_wps(manipulator.waypoints)
  manipulator.exec_all_wps(manipulator.waypoints)

  # manipulator.exec_traj()

  rospy.loginfo("[%s]: Node initialized successfully." % script_name)
  # manipulator = Waypoints(args.limb, args.speed, args.accuracy)


  # Begin example program
  # manipulator.record()
  # manipulator.playback()

  # Register clean shutdown
  manipulator.clean_shutdown()
  rospy.on_shutdown(manipulator.clean_shutdown)




if __name__ == '__main__':
    main()
