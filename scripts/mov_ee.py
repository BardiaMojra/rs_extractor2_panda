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
import numpy as np


# config
limb = "left" # right or left
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 10 # seconds
waypoints_num = 100 # number of 6D waypoints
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
      # ---------------------  cartesian constraint
      x = np.random.uniform(x_min, x_max)
      y = np.random.uniform(y_min, y_max)
      z = np.random.uniform(z_min, z_max)
      # ---------------------  radial constraint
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
    self._waypoints = xyz
    # df = pd.DataFrame(df, columns=(['x','y','z']))
    return self._waypoints
    # end of gen_waypoints()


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

  def exec_traj(self):


    def playback(self):
        """
        Loops playback of recorded joint position waypoints until program is
        exited
        """
        rospy.sleep(1.0)

        rospy.loginfo("Waypoint Playback Started")
        print("  Press Ctrl-C to stop...")

        # Set joint position speed ratio for execution
        self._limb.set_joint_position_speed(self._speed)

        # Loop until program is exited
        loop = 0
        while not rospy.is_shutdown():
            loop += 1
            print("Waypoint playback loop #%d " % (loop,))
            for waypoint in self._waypoints:
                if rospy.is_shutdown():
                    break
                self._limb.move_to_joint_positions(waypoint, timeout=20.0,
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

  waypoints = wpm()
  waypoints.gen_waypoints()
  waypoints.get_joint_angles(waypoints._waypoints)

  rospy.loginfo("[%s]:Generated %s waypoints and joint angles successfully. \
    In %s seconds will begin arm movement.\n" % (script_name, waypoints_num, \
      post_wp_gen_sleep_secs))

  rospy.sleep(post_wp_gen_sleep_secs)

  waypoints.exec_traj()

  rospy.loginfo("[%s]: Node initialized successfully." % script_name)
    waypoints = Waypoints(args.limb, args.speed, args.accuracy)

    # Register clean shutdown
    rospy.on_shutdown(waypoints.clean_shutdown)

    # Begin example program
    waypoints.record()
    waypoints.playback()

if __name__ == '__main__':
    main()
