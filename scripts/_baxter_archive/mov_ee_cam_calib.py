#!/usr/bin/env python


"""
  RealSense Camera Baxter End-Effector Calibration Script
"""

# ------------------------------------------------------------------------- dep
import argparse
from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import pandas as pd
import rospy
import os
import baxter_interface
import numpy as np
import struct
import time
import threading
import rospy
from sensor_msgs.msg import PointCloud2
from baxter_core_msgs.msg import DigitalIOState
from cv_bridge import CvBridge, CvBridgeError
import pypcd
import argparse
import os
from datetime import datetime
# nbug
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
# limb = "right" # right or left
speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_cam_auto_calibration_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints
# loop_lim = 0
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "pcd"
topic_pcd = "/camera/depth/color/points"
topic_dio = "/robot/digital_io/left_button_show/state"
init_pose_xyz = [0.467657276182, 1.03632715358, 0.562434023692] # center center

# --- --------------------- waypoint file
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob_calib_wps_001.txt"
# lee_cam_calib_fname = "lee_rob_calib_wps_001.txt"


# ----------------------- test waypoints
# test 03 - forward top - forward bottom
# bags/test_003_ft-fb_r001.bag
test_loop = 5
test_waypoints = np.array([
[0.467657276182, 1.30792926588, 0.649581371762], # - forward center top
[0.467657276182, 1.30792926588, 0.562434023692], # - forward center
[0.467657276182, 1.30792926588, 0.178372998695] # - forward center bottom
])

lattice_pts = 10
wps_a = test_waypoints[0,:]
wps_b = test_waypoints[1,:]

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

# ------------------------------------------------------- pcd poller class
class pcd_poller:
  def __init__(self, topic_name=topic_pcd):
    self.topic_name = topic_name
    self.latest_msg = None
    self.lock = threading.Lock()

    rospy.Subscriber(self.topic_name, PointCloud2, self._callback)
    rospy.loginfo("Subscribed to point cloud topic: %s" % self.topic_name)

  def _callback(self, msg):
    with self.lock:
      self.latest_msg = msg
      rospy.logdebug("PointCloud2 message received.")







  def poll_pointcloud(self):
    with self.lock:
      if self.latest_msg is None:
        rospy.logwarn("No PointCloud2 message received yet.")
        return None
      # Convert to list of points (x, y, z) - ignore other fields for simplicity
      cloud_points = list(pc2.read_points(self.latest_msg, field_names=("x", "y", "z"), skip_nans=True))
      rospy.loginfo("Returning %d points from PointCloud2." % len(cloud_points))
      return cloud_points


# --------------------------------------------------- arm-cam calibration class
class arm_cam_calib_manager(object): # arm-cam calibration manager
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


    ## --------------------------------------------------------------- arm init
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


    # ---------------------------------------------------------- init output dir
    ## init dirs
    rospy.loginfo("%s:info_01>> use_time_for_extraction_dir: %s" % \
                 (script_name, str(use_stamp_for_extraction_dir)))
  if use_stamp_for_extraction_dir:
    now = datetime.now()
    dttag = now.strftime("_%Y-%m-%d_%H-%M")
    sav_dir = args.filename + dttag
  else:
    sav_dir = args.filename

  sav_path = os.path.join(sav_dir,frametype)

  if not os.path.exists(sav_path):
    os.makedirs(sav_path)
    rospy.loginfo("info_02>> make dir: %s" % sav_path)
    ## --------------------------------------------------------- realsense init

  listener = rs_pcd_dio_Listener(sav_path)
  rospy.spin()


    # end of __init__()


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

  def load_waypoints_var(self):
    # xyz = np.loadtxt(waypoints_npfile, delimiter=",")
    xyz = np.array(test_waypoints)

    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    self.waypoints = xyzxyzw
    return self.waypoints

  def load_init_pose_fromFile(self, waypoints_npfile=waypoints_npfile):
    xyz = np.loadtxt(waypoints_npfile, delimiter=",")
    xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
    xyzxyzw = np.hstack((xyz, xyzw))
    # print("load_waypoints(): xyz: %s:" % xyz )
    # print("load_waypoints(): xyzw: %s:" % xyzw )
    # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
    # pdb.set_trace()
    self.waypoints = xyzxyzw[0,:]
    return self.waypoints

  def load_waypoints_fromFile(self):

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



    except (rospy.ServiceException, rospy.ROSException) as e:
      rospy.logerr("Service call failed: %s" % (e,))
      print("waypoint failed IK: %s" % str(waypoint))
      print("except: %s" % e)
      print("except: %s" % rospy.ServiceException)
      print("except: %s" % rospy.ROSException)
      return 1
    # Check if result valid, and type of seed ultimately used to get solution
    # convert rospy's string representation of uint8[]'s to int's
    resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
    if (resp_seeds[0] != resp.RESULT_INVALID):
      print("IK valid: %s" % str(IK_solValid))
      seed_str = {self.ikreq.SEED_USER: 'User Provided Seed',
                  self.ikreq.SEED_CURRENT: 'Current Joint Angles',
                  self.ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                  }.get(resp_seeds[0], 'None')
      print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" % seed_str,)
      # Format solution into Limb API-compatible dictionary
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      print("\nIK Joint Solution:\n %s" % limb_joints)
      print("------------------")
      print("Response Message:\n %s" % resp)
    else:
      print("INVALID POSE - No Valid Joint Solution Found.")
    return
    # end of exec_wp()


  def exec_calibration(self, waypoints):
    """
    Computes joint angles for a given list of 6D poses
    """
    # joint_angles = list()
    pdb.set_trace()
    for waypoint in waypoints:
      self.exec_wp(waypoint)
      self.calib_wp_pcd_perception(waypoint)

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

pcd_topic

class pcd_manager:
  def __init__(self, topic_name=pcd_topic):
        self.topic_name = topic_name
        self.latest_msg = None
        self.lock = threading.Lock()

        rospy.Subscriber(self.topic_name, PointCloud2, self._callback)
        rospy.loginfo("Subscribed to point cloud topic: %s" % self.topic_name)

    def _callback(self, msg):
        with self.lock:
            self.latest_msg = msg
            rospy.logdebug("PointCloud2 message received.")

    def poll_pointcloud(self):
        with self.lock:
            if self.latest_msg is None:
                rospy.logwarn("No PointCloud2 message received yet.")
                return None

            # Convert to list of points (x, y, z) - ignore other fields for simplicity
            cloud_points = list(pc2.read_points(self.latest_msg, field_names=("x", "y", "z"), skip_nans=True))
            rospy.loginfo("Returning %d points from PointCloud2." % len(cloud_points))
            return cloud_points



def main():

  ## -------------------------------------------------------------- init node
  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)


  calibrator = arm_cam_calib_manager()
  pcd_man = pcd_manager()
  # manipulator.gen_waypoints()
  # manipulator.load_waypoints()
  # manipulator.load_init_pose_fromFile()
  # pdb.set_trace()
  # manipulator.load_init_pose_fromVar()

  calibrator.load_waypoints_fromFile()

  calibrator.exec_calibration(calibrator.waypoints, pcd_man)


  rospy.loginfo("[%s]: Baxter arm camera calibration completed successfully." % script_name)

  # Register clean shutdown
  calibrator.clean_shutdown()
  rospy.on_shutdown(calibrator.clean_shutdown)


if __name__ == '__main__':
  start_time = time.time() # time init
  main() # ------------------------------------------------------------- main()
  end_time = time.time() # time end
  print("Total time: ", end_time - start_time)
