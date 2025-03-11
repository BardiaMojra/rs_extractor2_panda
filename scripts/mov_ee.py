#!/usr/bin/env python
"""
  Baxter move end effector to 6d pose and computer inverse kinematics
  automatically.
"""

# dep
import argparse
from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import rospy
import os
import baxter_interface


# config
limb = "left" # right or left
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)

# waypoint boundaries
x_min = 0
x_max = 1
y_min = 0
y_max = 1
z_min = 0
z_max = 1

# ----------------------------------------------------- waypoint manager class
class wpm(object): # waypoint manager
  def __init__(self):
    # Create baxter_interface limb instance
    self._arm = limb
    self._limb = baxter_interface.Limb(self._arm)
    self._speed = speed
    self._accuracy = accuracy
    self._waypoints = list()
    self._x_min = x_min # boundaries (m meters)
    self._x_max = x_max
    self._y_min = y_min
    self._y_max = y_max
    self._z_min = z_min
    self._z_max = z_max


    # Verify robot is enabled
    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()

    # Create Navigator I/O
    self._navigator_io = baxter_interface.Navigator(self._arm)

  def gen_waypoints(self, value):



  def get_IK(self, waypoint):
    """
    Computes inverse kinematics for a given 6D pose
    """

    return IK

  def get_joint_angles(self, waypoints):
    """
    Computes joint angles for a given list of 6D poses
    """
    joint_angles = list()
    for waypoint in waypoints:
      joint_angles.append(self.get_IK(waypoint))
    return joint_angles



    Stores joint position waypoints
    """
    if value:
      print("Waypoint Recorded")
      self._waypoints.append(self._limb.joint_angles())




def main():


  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))


    waypoints = Waypoints(args.limb, args.speed, args.accuracy)

    # Register clean shutdown
    rospy.on_shutdown(waypoints.clean_shutdown)

    # Begin example program
    waypoints.record()
    waypoints.playback()

if __name__ == '__main__':
    main()
