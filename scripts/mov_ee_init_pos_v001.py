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
import struct


import pdb


from geometry_msgs.msg import (
    PoseStamped,
    Pose,
    Point,
    Quaternion,
)
from std_msgs.msg import Header
from sensor_msgs.msg import JointState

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
loop_lim = 0
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"
init_pose_xyz = [0.467657276182, 1.03632715358, 0.562434023692] # center center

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
    # Use the current joint state as the IK seed to improve solution rate
    self.ikreq.seed_mode = self.ikreq.SEED_CURRENT


  def load_init_pose_fromVar(self):
    xyz = np.array(init_pose_xyz, dtype=float).flatten()
    xyzw = np.array([rot_x, rot_y, rot_z, rot_w], dtype=float)
    self.waypoints = np.hstack((xyz, xyzw))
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


  def exec_wp(self, waypoint, allow_fallback=True):
    """
    Computes inverse kinematics for a given 6D pose
    """
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    ps = PoseStamped(
      header=hdr,
      pose=Pose(
        position=Point(
          x=float(waypoint[0]),
          y=float(waypoint[1]),
          z=float(waypoint[2]),
        ),
        orientation=Quaternion(
          x=rot_x,
          y=rot_y,
          z=rot_z,
          w=rot_w,
        ),
      ),
    )

    print("Requesting IK for pose:\n  position=({:.3f}, {:.3f}, {:.3f})\n  orientation=({:.3f}, {:.3f}, {:.3f}, {:.3f})".format(
      float(waypoint[0]), float(waypoint[1]), float(waypoint[2]), rot_x, rot_y, rot_z, rot_w))

    # Build IK request with a fresh seed each time
    ikreq = SolvePositionIKRequest()
    ikreq.pose_stamp = [ps]
    ikreq.seed_mode = ikreq.SEED_CURRENT

    # Use current joint state as seed angles
    current_js = self._limb.joint_angles()
    seed = JointState()
    seed.name = list(current_js.keys())
    seed.position = [current_js[n] for n in seed.name]
    ikreq.seed_angles = [seed]

    try:
      rospy.wait_for_service(self.ik_nodespace, 5.0)
      resp = self.iksvc(ikreq)
    except (rospy.ServiceException, rospy.ROSException) as e:
      rospy.logerr("Service call failed: %s" % (e,))
      return 1

    # convert rospy's string representation of uint8[]'s to int's
    resp_seeds = struct.unpack('<%dB' % len(resp.result_type),
                               resp.result_type)
    if not resp.isValid or resp_seeds[0] == resp.RESULT_INVALID:
      seed_str = {
                  ikreq.SEED_USER: 'User Provided Seed',
                  ikreq.SEED_CURRENT: 'Current Joint Angles',
                  ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                 }.get(resp_seeds[0], 'None/invalid')
      rospy.logwarn("IK failed (seed used: %s). Pose may be unreachable in sim. Response: %s" %
                    (seed_str, resp))

      # One retry with a safer, clipped pose for simulation reachability
      if allow_fallback:
        fallback = np.array(waypoint, dtype=float)
        fallback[0] = np.clip(fallback[0], 0.3, 0.8)  # x
        fallback[1] = np.clip(fallback[1], -0.6, 0.6) # y
        fallback[2] = np.clip(fallback[2], 0.1, 0.8)  # z
        if not np.allclose(fallback[:3], waypoint[:3], atol=1e-4):
          rospy.logwarn("Retrying IK with clipped pose for sim reachability: (%0.3f, %0.3f, %0.3f)" %
                        (fallback[0], fallback[1], fallback[2]))
          return self.exec_wp(fallback, allow_fallback=False)

      return 1

    limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
    seed_str = {
                ikreq.SEED_USER: 'User Provided Seed',
                ikreq.SEED_CURRENT: 'Current Joint Angles',
                ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
               }.get(resp_seeds[0], 'None')
    print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" % seed_str)
    print("Target joints: %s" % limb_joints)

    # Set joint position speed ratio for execution
    self._limb.set_joint_position_speed(self._speed)
    self._move_slowly(limb_joints)
    return 0
    # end of exec_wp()


  def exec_all_wps(self, waypoints):
    """
    Computes joint angles for a given list of 6D poses
    """
    joint_angles = list()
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

  def _move_slowly(self, target_joints, steps=10, timeout=5.0):
      """
      Linearly interpolate joint positions from current to target to keep motion slow/safe.
      """
      start_joints = self._limb.joint_angles()
      names = target_joints.keys()
      for i in range(1, steps + 1):
          alpha = float(i) / steps
          interp = {n: start_joints[n] + alpha * (target_joints[n] - start_joints[n]) for n in names}
          self._limb.move_to_joint_positions(interp, timeout=timeout, threshold=self._accuracy)




def main():


  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  manipulator = waypoint_manipulation_manager()

  # manipulator.gen_waypoints()
  # manipulator.load_waypoints()
  # manipulator.load_init_pose_fromFile()
  # pdb.set_trace()
  manipulator.load_init_pose_fromVar()



  rospy.loginfo("[%s]:Generated %s waypoints and joint angles successfully. \
    \n In %s seconds will begin arm movement.\n" % (script_name, waypoints_num, \
      post_wp_gen_sleep_secs))

  rospy.sleep(post_wp_gen_sleep_secs)

  # manipulaor.gen_traj()
  # manipulator.exec_all_wps(manipulator.waypoints)
  manipulator.exec_wp(manipulator.waypoints)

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
