#!/usr/bin/env python

# Copyright (c) 2013-2015, Rethink Robotics
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. Neither the name of the Rethink Robotics nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import argparse
import math
import random
from tkinter import N

import pandas as pd

import rospy

from std_msgs.msg import (
    UInt16,
)

import baxter_interface
import baxter_pykdl
from baxter_interface import CHECK_VERSION
import os

import numpy as np
import pdb



# --------------------------------------------------------------------- config
limb = "left" # right or left
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints
x_err_tol = 0.02
x_step = 0.1
lattice_pts = 10
loop_lim = 0
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"
home_wp = np.array([[0.467657276182, 1.03632715358, 0.562434023692]]) # center center




# ----------------------- test waypoints

# test 02 - back top - back bottom
# bags/test_002_bt-bb_r001.bag
test_loop = 5
test_waypoints = np.array([
[0.467657276182, 1.03632715358, 0.849581371762], # - back center top
[0.467657276182, 1.03632715358, 0.178372998695] # - back center bottom
])





wps_a = test_waypoints[0,:]
wps_b = test_waypoints[1,:]

# ------------------------------------------------ gripper orientation - fixed
rot_x =-0.583028843698
rot_y = 0.407520456862
rot_z = 0.269104916197
rot_w = 0.649297303809

# --------------------------------------------------------------------
class arm_controller(object):
  def __init__(self):
    """
    Joint velocity controller with inverse jacobian for end effector control.
    """
    self._arm = limb

    self._pub_rate = rospy.Publisher('robot/joint_state_publish_rate',
                                      UInt16, queue_size=10)
    self._left_arm = baxter_interface.limb.Limb(self._arm)
    # self._right_arm = baxter_interface.limb.Limb("right")
    self._left_joint_names = self._left_arm.joint_names()
    # self._right_joint_names = self._right_arm.joint_names()

    # control parameters
    self._rate = 500.0  # Hz

    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable(CHECK_VERSION)
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()

    # set joint state publishing to 500Hz
    self._pub_rate.publish(self._rate)


    # -----------------------------------------  baxter kinematics and dynamics
    self.bax_kdl = baxter_pykdl.baxter_kinematics(self._arm)

  def _reset_control_modes(self):
    rate = rospy.Rate(self._rate)
    for _ in xrange(100):
      if rospy.is_shutdown():
          return False
      self._left_arm.exit_control_mode()
      # self._right_arm.exit_control_mode()
      self._pub_rate.publish(100)  # 100Hz default joint state rate
      rate.sleep()
    return True

  def set_neutral(self):
    """
    Sets both arms back into a neutral pose.
    """
    print("Moving to neutral pose...")
    self._left_arm.move_to_neutral()
    # self._right_arm.move_to_neutral()

  def clean_shutdown(self):
    print("\nExiting example...")
    #return to normal
    self._reset_control_modes()
    self.set_neutral()
    if not self._init_state:
      print("Disabling robot...")
      self._rs.disable()
    return True


  def load_wps(self, mode=None):
    if mode == None:
      print("Error: no waypoint load mode given")
    elif mode == "local":
      xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (test_waypoints.shape[0],1))
      xyzxyzw = np.hstack((test_waypoints, xyzw))
      self.wps = xyzxyzw
      self.wps_a = xyzxyzw[0,:]
      self.wps_b = xyzxyzw[1,:]
      self.wps = [self.wps_a, self.wps_b]
      xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (home_wp.shape[0],1))
      self.home_wp = np.hstack((home_wp, xyzw))
      self.test_loop = test_loop
      # self.lattice_pts = lattice_pts
    return self.wps

  # def run(self):
  #   self.set_neutral()
  #   rate = rospy.Rate(self._rate)
  #   start = rospy.Time.now()
  #   def make_v_func():
  #     period_factor = random.uniform(0.3, 0.5)
  #     amplitude_factor = random.uniform(0.1, 0.2)
  #     def v_func(elapsed):
  #       w = period_factor * elapsed.to_sec()
  #       return amplitude_factor * math.cos(w * 2 * math.pi)
  #     return v_func
  #   v_funcs = [make_v_func() for _ in self._left_joint_names]
  #   def make_cmd(joint_names, elapsed):
  #     return dict([(joint, v_funcs[i](elapsed))
  #                  for i, joint in enumerate(joint_names)])
  #   print("Wobbling. Press Ctrl-C to stop...")
  #   while not rospy.is_shutdown():
  #     self._pub_rate.publish(self._rate)
  #     elapsed = rospy.Time.now() - start
  #     cmd = make_cmd(self._left_joint_names, elapsed)
  #     self._left_arm.set_joint_velocities(cmd)
  #     # cmd = make_cmd(self._right_joint_names, elapsed)
  #     # self._right_arm.set_joint_velocities(cmd)
  #     rate.sleep()



  def make_jvel_cmd(self, q_dot):
    joint_names = self._left_arm.joint_names()
    # pdb.set_trace()
    cmd = dict([(joint, q_dot[i]) for i, joint in enumerate(joint_names)])
    # pdb.set_trace()
    return cmd


  def mov_to_wp(self, x_des):
    # pdb.set_trace()
    ee_pose = self._left_arm.endpoint_pose()
    x = np.hstack((np.array(ee_pose["position"]), np.array(ee_pose["orientation"])))
    # j_angles = self._left_arm.joint_angles()
    # q = np.array(j_angles.values())
    x_err = np.linalg.norm(x_des - x)
    while not rospy.is_shutdown() and not x_err < x_err_tol:
      self._pub_rate.publish(self._rate)
      # elapsed = rospy.Time.now() - start
      ee_pose = self._left_arm.endpoint_pose()
      x = np.hstack((np.array(ee_pose["position"]), np.array(ee_pose["orientation"])))
      x_dot = ((x_des - x)/np.linalg.norm(x_des - x)) * x_step
      x_dot = x_dot.reshape((-1,1))
      x_dot = x_dot[:-1,:] # remove w
      j_angles = self._left_arm.joint_angles()
      # q = np.array(j_angles.values())# j_mppinv = self.get_jacobian_mppinv(q)
      j_pinv = self.bax_kdl.jacobian_pseudo_inverse(j_angles)
      q_dot = np.dot(j_pinv, x_dot)
      # q = q + (j_pinv @ x_dot)
      cmd = self.make_jvel_cmd(q_dot)
      self._left_arm.set_joint_velocities(cmd)
      # rate.sleep()
      ee_pose = self._left_arm.endpoint_pose()
      x = np.hstack((np.array(ee_pose["position"]), np.array(ee_pose["orientation"])))
      x_err = np.linalg.norm(x_des - x)

    print("x_err: ", x_err)
    # print("x_des: ", x_des)
    # print("x: ", x)
    # pdb.set_trace()
    return # end of mov_to_wp()


  def run_wps(self, wps):
    print("Press Ctrl-C to stop...")
    for i in range(self.test_loop):
      print("loop: ", i)
      # self._pub_rate.publish(self._rate)
      # elapsed = rospy.Time.now() - start
      # cmd = make_cmd(self._left_joint_names, elapsed)
      # self._left_arm.set_joint_velocities(cmd)
      # rate.sleep()
      for wp in wps:
        self.mov_to_wp(wp)
      # pause

    self.mov_to_wp(self.home_wp)

    return # end of run_wps()



def main():
    """ Joint velocity controller """
    arg_fmt = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(formatter_class=arg_fmt,
                                     description=main.__doc__)
    parser.parse_args(rospy.myargv()[1:])



    print("Initializing node... ")
    rospy.init_node("arm_controller")

    left_arm_control = arm_controller()

    wps = left_arm_control.load_wps(mode="local")

    left_arm_control.mov_to_wp(left_arm_control.home_wp)

    # left_arm_control.run_wps(wps)

    print("Done.")

if __name__ == '__main__':
    main()
