#!/usr/bin/env python


"""
  Baxter move end effector to 6d pose and computer inverse kinematics
  automatically.
"""

# dep
# from abc import ABC
import argparse
from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import matplotlib.pyplot as plt
import rospy
import os
import baxter_interface
import numpy as np
import struct
from mpl_toolkits.mplot3d import Axes3D

# interpolation
from scipy.interpolate import RegularGridInterpolator

# moveit
import moveit_commander
import moveit_msgs.msg
from geometry_msgs.msg import Pose
from std_msgs.msg import String
import moveit
import moveit_commander.roscpp_initializer
import copy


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


# ----------------------- test waypoints
# test 02 - back top - back bottom
# bags/test_002_bt-bb_r001.bag
test_loop = 5
test_waypoints = np.array([
[0.467657276182, 1.03632715358, 0.849581371762], # - back center top
[0.467657276182, 1.03632715358, 0.178372998695] # - back center bottom
])





lattice_pts = 10
wps_a = test_waypoints[0,:]
wps_b = test_waypoints[1,:]


# key waypoints interpolation config
xGrid_min = 0
xGrid_max = 1
xGrid_lattices = lattice_pts
yGrid_min = .5
yGrid_max = 1.5
yGrid_lattices = lattice_pts
zGrid_min = 0
zGrid_max = 1
zGrid_lattices = lattice_pts



# --------------------------------------------------------------------- config
limb = "left" # right or left
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints

waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"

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
    self.wp_a = wps_a
    self.wp_b = wps_b
    self.lattice_pts = lattice_pts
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
    rospy.init_node("rsdk_ik_service_client")
    self.ik_nodespace = "ExternalTools/" + limb \
                        + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

  def plot_scatter_2traj_3d(self, x1, y1, z1, x2, y2, z2, rgb1='red', rgb2='blue'):
    fig = plt.figure()  # ------------------------------------ Create a 3D plot
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x1, y1, z1, c=rgb1 ,marker='.')
    ax.scatter(x2, y2, z2, c=rgb2 ,marker='.')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_aspect('equal', 'box')
    ax.set_title("trajectory")
    ax.legend(['forward', 'backward'])
    plt.show()
    return

  def traj_lin_wps(self, xyz1, xyz2, lattice_pts, plot=False):
    x1 = np.linspace(xyz1[0], xyz2[0], lattice_pts)
    y1 = np.linspace(xyz1[1], xyz2[1], lattice_pts)
    z1 = np.linspace(xyz1[2], xyz2[2], lattice_pts)
    x2 = np.linspace(xyz2[0], xyz1[0], lattice_pts)
    y2 = np.linspace(xyz2[1], xyz1[1], lattice_pts)
    z2 = np.linspace(xyz2[2], xyz1[2], lattice_pts)
    if plot:
      self.plot_scatter_2traj_3d(x1, y1, z1, x2, y2, z2)
    xyz1_interp = np.vstack((x1, y1, z1))
    xyz2_interp = np.vstack((x2, y2, z2))
    self.traj = np.vstack((xyz1_interp.T, xyz2_interp.T))
    # pdb.set_trace()
    return self.traj

  def interpolate_waypoints(self, xyz):
    x = np.linspace(xGrid_min, xGrid_max, xGrid_lattices)
    y = np.linspace(yGrid_min, yGrid_max, yGrid_lattices)
    z = np.linspace(zGrid_min, zGrid_max, zGrid_lattices)
    xGrid, yGrid, zGrid = np.meshgrid(x, y, z, indexing='ij', sparse=True)
    xyz_interp = RegularGridInterpolator((x, y, z), xyz)
    pdb.set_trace()
    return xyz_interp

  def load_test_waypoints(self):
    xyz = np.array(test_waypoints)
    xyz = self.interpolate_waypoints(xyz)

    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    new_xyzxyzw = xyzxyzw
    for i in range(test_loop-1):
      new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
    self.waypoints = new_xyzxyzw
    # pdb.set_trace()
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
    return self.waypoints # end of gen_waypoints()

  def exec_wp(self, waypoint):
    """
    Computes inverse kinematics for a given 6D pose
    """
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
    except (rospy.ServiceException, rospy.ROSException), e:
      rospy.logerr("Service call failed: %s" % (e,))
      print("except: %s", e)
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
    # Loop until program is exited
    while not rospy.is_shutdown():
      # loop = 0
      # while loop < test_loop:
      #   loop += 1
        # print("Waypoint playback loop #%d " % (loop,))
      for waypoint in self.waypoints:
        # pdb.set_trace()
        if rospy.is_shutdown():
          break
        self._limb.move_to_joint_positions(waypoint, timeout=20.0,
                                            threshold=self._accuracy)
      # Sleep for a few seconds between playback loops
      rospy.sleep(3.0)
    # Set joint position speed back to default
    self._limb.set_joint_position_speed(0.3)
    return

  def clean_shutdown(self):
    print("\nExiting example...")
    if not self._init_state:
      print("Disabling robot...")
      self._rs.disable()
    return True

  def moveit_planner(self, waypoints):
    pdb.set_trace()
    moveit_commander.roscpp_initialize([])
    # rospy.init_node('baxter_left_arm_moveit', anonymous=True)
    left_arm = moveit_commander.MoveGroupCommander("left_arm")

    for waypoint in waypoints:
      # Create a Pose object
      pose = Pose()
      pose.position.x = waypoint[0]
      pose.position.y = waypoint[1]
      pose.position.z = waypoint[2]
      pose.orientation.x = waypoint[3]
      pose.orientation.y = waypoint[4]
      pose.orientation.z = waypoint[5]
      pose.orientation.w = waypoint[6]
      left_arm.set_goal_position_tolerance(.1)
      # Set the target pose
      left_arm.set_pose_target(pose)
      # Plan and execute the motion
      plan = left_arm.plan()
      left_arm.execute(plan, wait=True)
    return # end of moveit_planner()

  def moveit_planner_02(self, waypoints):
    moveit_commander.roscpp_initialize([])
    rospy.init_node('move_group_python_interface_tutorial', anonymous=True)
    robot = moveit_commander.RobotCommander()
    scene = moveit_commander.PlanningSceneInterface()
    group_name = "left_arm"
    left_arm = moveit_commander.MoveGroupCommander(group_name)
    display_trajectory_publisher = rospy.Publisher('/move_group/display_planned_path', moveit_msgs.msg.DisplayTrajectory, queue_size=20)
    for waypoint in waypoints:
      current_state = left_arm.get_current_state()
      # Create a Pose object
      pose = Pose()
      pose.position.x = waypoint[0]
      pose.position.y = waypoint[1]
      pose.position.z = waypoint[2]
      pose.orientation.x = waypoint[3]
      pose.orientation.y = waypoint[4]
      pose.orientation.z = waypoint[5]
      pose.orientation.w = waypoint[6]
      left_arm.set_goal_position_tolerance(.1)
      left_arm.set_pose_target(pose)
      # Plan and execute
      plan = left_arm.go(wait=True)
    left_arm.stop()
    left_arm.clear_pose_targets()
    moveit_commander.roscpp_shutdown()
    return # end of moveit_planner_02()

  def load_wps_n_gen_etraj(self):
    # pdb.set_trace()
    xyz = self.traj_lin_wps(self.wp_a, self.wp_b, self.lattice_pts, plot=True)
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1)) # tile orientation
    xyzxyzw = np.hstack((xyz, xyzw))
    new_xyzxyzw = xyzxyzw
    for i in range(test_loop-1):
      new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
    self.etraj = new_xyzxyzw
    # pdb.set_trace()
    return self.etraj

  def cartesian_planner(self):
        # pdb.set_trace()
    xyz = self.traj_lin_wps(self.wp_a, self.wp_b, self.lattice_pts, plot=True)
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1)) # tile orientation
    xyzxyzw = np.hstack((xyz, xyzw))
    new_xyzxyzw = xyzxyzw
    for i in range(test_loop-1):
      new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
    self.etraj = new_xyzxyzw
    # pdb.set_trace()

    """
    Computes joint angles for a given list of 6D poses
    """
    joint_angles = list()
    for waypoint in waypoints:
      self.exec_wp(waypoint)
    # return

    """
    Computes inverse kinematics for a given 6D pose
    """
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
    except (rospy.ServiceException, rospy.ROSException), e:
      rospy.logerr("Service call failed: %s" % (e,))
      print("except: %s", e)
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
    # end of cartesian_planner()

def moveit_cart_planner(wps_a, wps_b, test_loop):
  # init
  moveit_commander.roscpp_initialize([])
  rospy.init_node('move_group_python_interface_tutorial', anonymous=True)
  robot = moveit_commander.RobotCommander()
  scene = moveit_commander.PlanningSceneInterface()
  group_name = "left_arm"
  left_arm = moveit_commander.MoveGroupCommander(group_name)
  # display_trajectory_publisher = rospy.Publisher('/move_group/display_planned_path',
  display_trajectory_publisher = rospy.Publisher('/robot/limb/left/command_joint_position',
                                                  moveit_msgs.msg.DisplayTrajectory,
                                                  queue_size=20)
  # rospy.spin()
  # construct waypoints
  h_wpose = left_arm.get_current_pose().pose
  waypoints = get_waypoints(h_wpose, wps_a, wps_b, test_loop)


  (planABC,fraction) = left_arm.compute_cartesian_path(waypoints, 0.01, 0.0)

  print("graph planABC: %s \n\n" % str(planABC))
  # print("planABC.shape: %s", str(planABC.shape))
  pdb.set_trace()


  left_arm.go(planABC) # execute the plan

  print("path executed.\n\n")
  return # end of moveit_cart_planner()

def get_waypoints(h_wpose, wps_a, wps_b, test_loop):
  waypoints = []
  # home h_pose
  waypoints.append(h_wpose)
  # A
  a_wpose = Pose()
  a_wpose.position.x = wps_a[0]
  a_wpose.position.y = wps_a[1]
  a_wpose.position.z = wps_a[2]
  a_wpose.orientation.x = rot_x
  a_wpose.orientation.y = rot_y
  a_wpose.orientation.z = rot_z
  a_wpose.orientation.w = rot_w
  waypoints.append(copy.deepcopy(a_wpose))
  # B
  b_wpose = Pose()
  b_wpose.position.x = wps_b[0]
  b_wpose.position.y = wps_b[1]
  b_wpose.position.z = wps_b[2]
  b_wpose.orientation.x = rot_x
  b_wpose.orientation.y = rot_y
  b_wpose.orientation.z = rot_z
  b_wpose.orientation.w = rot_w
  waypoints.append(copy.deepcopy(b_wpose))
  for i in range(test_loop-1):
    waypoints.append(copy.deepcopy(a_wpose))
    waypoints.append(copy.deepcopy(b_wpose))
  waypoints.append(copy.deepcopy(h_wpose)) # return to home
  return waypoints


def jtraj_cart_planner(wps_a, wps_b, test_loop):
  # init
  # moveit_commander.roscpp_initialize([])
  # rospy.init_node('move_group_python_interface_tutorial', anonymous=True)
  # robot = moveit_commander.RobotCommander()
  # scene = moveit_commander.PlanningSceneInterface()
  # group_name = "left_arm"
  # left_arm = moveit_commander.MoveGroupCommander(group_name)
  # # display_trajectory_publisher = rospy.Publisher('/move_group/display_planned_path',
  # display_trajectory_publisher = rospy.Publisher('/robot/limb/left/command_joint_position',
  #                                                 moveit_msgs.msg.DisplayTrajectory,
  #                                                 queue_size=20)


  moveit_commander.roscpp_initialize(sys.argv)
  rospy.init_node('move_group_python_interface_tutorial',
                  anonymous=True)
  robot = moveit_commander.RobotCommander()
  scene = moveit_commander.PlanningSceneInterface()
  group = moveit_commander.MoveGroupCommander("left_arm")
  display_trajectory_publisher = rospy.Publisher(
                                      '/move_group/display_planned_path',
                                      moveit_msgs.msg.DisplayTrajectory)


  # rospy.spin()
  # construct waypoints
  h_wpose = left_arm.get_current_pose().pose









def main():

  # wps_a = test_waypoints[0,:]
  # wps_b = test_waypoints[1,:]

  # rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  # rospy.init_node(node_name, anonymous=True)

  manipulator = waypoint_manipulation_manager()

  # manipulator.gen_waypoints()
  # manipulator.load_waypoints()
  manipulator.load_test_waypoints()
  # etraj = manipulator.load_wps_n_gen_etraj()

  # manipulaor.gen_traj()
  # manipulator.exec_all_wps(etraj)
  manipulator.exec_traj()
  # manipulator.moveit_planner(manipulator.waypoints)

  # moveit_cart_planner(wps_a, wps_b, test_loop)
  # jtraj_cart_planner(wps_a, wps_b, test_loop)



  # rospy.loginfo("[%s]: Node initialized successfully." % script_name)
  # manipulator = Waypoints(args.limb, args.speed, args.accuracy)


  # Begin example program
  # manipulator.record()
  # manipulator.playback()

  # Register clean shutdown
  # manipulator.clean_shutdown()
  # rospy.on_shutdown(manipulator.clean_shutdown)




if __name__ == '__main__':
    main()
