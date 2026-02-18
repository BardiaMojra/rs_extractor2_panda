#!/usr/bin/env python
"""
Baxter waypoint runner with DLS (MoveIt compute_ik) IK or IKBiRRT motion planning
and repeatable playback.

Usage:
  rosrun rs_extractor2 mov_ee_wps_v029.py dir test_001

Looks for config at:
  <BASE_ROOT>/<SESSION_NAME>/<test_name>/<test_name>_config.json
Config format matches v009 (init_pose, test_name, testrun_loop, waypoint_loop, waypoints).
Computes IK once using MoveIt DLS (fallback to Baxter IK) or plans a MoveIt
trajectory with the IKBiRRT planner, saves the trajectory, and replays the same
motion for each testrun_loop without redoing planning.
Logs to both terminal and a per-run log file in the run directory.
"""

from __future__ import print_function

import os
import sys
from pkg_resources import ensure_directory
import test
import yaml
import pdb
import datetime
import argparse


from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import pandas as pd
import rospy
import os
import baxter_interface
import baxter_pykdl
try:
  # Prefer PyKDL for rotations; fall back to baxter_pykdl's wrapper if needed.
  from PyKDL import Rotation
except ImportError:
  Rotation = baxter_pykdl.Rotation
import numpy as np
import struct

# In Python2 `input()` evals the input, so alias to `raw_input` to avoid
# SyntaxError on blank lines and keep prompts safe across Py2/Py3.
try:  # pragma: no cover
  input = raw_input  # type: ignore
except NameError:
  pass


import math
import numbers
import sys
import time

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState

import moveit_commander

import pdb



from geometry_msgs.msg import (
    PoseStamped,
    Pose,
    Point,
    Quaternion,
)
from std_msgs.msg import Header
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension
from baxter_core_msgs.srv import (
    SolvePositionIK,
    SolvePositionIKRequest,
)
from baxter_core_msgs.msg import SEAJointState
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest
from moveit_msgs.msg import MoveItErrorCodes, RobotState


from std_msgs.msg import (
    UInt16,
)

np.set_printoptions(formatter={'float': '{:.2g}'.format})
# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """

"""

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
# SESSION_NAME = "dataset_session_004_newformat"
SESSION_NAME = "dataset_session_000_qual"
TEST_NAME = "test_001"

SESSION_DIR = "/home/smerx/bags/" + SESSION_NAME + "/"
script_name = os.path.basename(__file__)
limb = "left" # right or left
MOVER_NODE_NAME = "baxter_manipulator_%s" % limb
# rosbag record /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw -O bags/test_001_fc-bc_r002.bag
ROSBAG_TOPICS = " /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw "
# ROSBAG_NAME = TEST_NAME + ".bag"
# ROSBAG_PATH = os.path.join(SESSION_DIR, TEST_NAME, ROSBAG_NAME)
# ROSBAG_CMD = "rosbag record " + ROSBAG_TOPICS + " -O " + ROSBAG_PATH

ROS_RQT_TCP_POSE_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/limb/left/endpoint_state/pose/position"
ROS_RQT_TCP_ORIENTATION_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/limb/left/endpoint_state/pose/orientation"
ROS_RQT_JOINTANGLES_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/joint_states/position"

accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
FULL_JSPACE_ENABLE = False
DBGR_PUBLISH_RATE_HZ = 50  # Hz

##################################################################
# moveit manipulation planner config
##################################################################
WP_POSE_TOL = 0.03 # m
WP_QUAT_TOL = 0.01 # q
EEF_STEP = .01 # m - eef_step (resolution in meters)
JUMP_THRESHOLD = 0.0 # jump_threshold
CARTESIAN_FRACTION_REQUIRED = 0.999
EXEC_VEL_SCALE = 1.0
EXEC_ACC_SCALE = 0.10
TRAJ_POINT_EFFORT = None # default 2.0
TRAJ_POINT_EFFORT = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0] # default 2.0
AVOID_COLLISIONS = False
STATE_WAIT_TIMEOUT = 8.0  # seconds (wall time)
STATE_MAX_AGE = 1.0       # seconds (ROS time)
STATE_MAX_FUTURE_SKEW = 0.25  # seconds
JOINT_STATES_TOPIC = '/robot/joint_states'
LEFT_FJT_ACTION_NS = '/robot/limb/left/follow_joint_trajectory'
FJT_SERVER_WAIT_TIMEOUT = 5.0
FJT_EXEC_WAIT_TIMEOUT = 60.0
MOVE_GROUP_WAIT_FOR_SERVERS = 60.0


# FULL_JSPACE_ENABLE = True
# TCP_ROT_TOL = 0.50 # ~30 degrees
# TCP_DIST_TOL = .05 # 5 cm
# TCP_DIST_STEP = 0.001 # 1 cm
# TCP_QUAT_STEP = 0

# TCP_KP = 30.   # position gain
# TCP_KO = 30.1   # orientation gain
# TCP_SEG_LEN_ENABLE = True
# TCP_SEG_LEN = 0.03 # 3 cm

# Gravity compensation monitor
# GRAV_COMP_TIMEOUT_S = 10.0
# GRAV_COMP_REQUIRED = True





# BAXTER_IK_SERVICE_ENABLED = False
# if BAXTER_IK_SERVICE_ENABLED:
#   RSDK_IK_CLIENT_NS = "rsdk_ik_service_client"
#   RSDK_IK_NS = "ExternalTools/" + limb + "/PositionKinematicsNode/IKService"

# MOVEIT_IK_SERVICE_ENABLED = False
# if MOVEIT_IK_SERVICE_ENABLED:
#   IK_NS = "ExternalTools/" + limb + "/PositionKinematicsNode/IKService"
#   MOVEIT_IK_NS = "/compute_ik"
#   # IK_SERVICE_NODE_NAME = "baxter_ik_service_client_%s" % limb
#   MOVEIT_GROUP_NAME = "%s_arm" % limb
#   # IK tuning (looser tolerances + retry strategy for robustness)
#   IK_MAX_ATTEMPTS = 20               # number of IK retries per waypoint
#   IK_SERVICE_TIMEOUT = 15.0          # seconds to wait for IK service
#   IK_POS_JITTER = 0.06              # meters of positional jitter per retry
#   IK_ROT_JITTER_RAD = math.radians(8.0)  # radians of roll/pitch/yaw jitter
#   IK_MOVE_THRESHOLD = accuracy * 5.0     # relaxed joint tolerance when moving





# TESTSET_DIR = None
# TEST_NAME = None
# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

  # ['s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2']
# Stored waypoint order (matches the YAML files).
# jointangle_labels = [
#     'left_e0',
#     'left_e1',
#     'left_s0',
#     'left_s1',
#     'left_w0',
#     'left_w1',
#     'left_w2'
# ]

# Robot order (what the Baxter interfaces expect).
jointangle_labels = [
    'left_s0',
    'left_s1',
    'left_e0',
    'left_e1',
    'left_w0',
    'left_w1',
    'left_w2'
]

BLACK   = "\033[30m"
RED     = "\033[31m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
BLUE    = "\033[34m"
MAGENTA = "\033[35m"
CYAN    = "\033[36m"
WHITE   = "\033[37m"
RESET   = "\033[0m"
BOLD    = "\033[1m"

#print BOLD + GREEN + "Success!" + RESET



def reorder_joint_angles(joint_angles, from_labels, to_labels):
  """
  Map a list of joint angles from one ordering to another.
  Keeps data and labels in sync when config order differs from robot order.
  """
  if len(from_labels) != len(joint_angles):
    raise ValueError("Joint angle count (%d) does not match labels (%d)" %
                     (len(joint_angles), len(from_labels)))
  angle_map = dict(zip(from_labels, joint_angles))
  return [angle_map[name] for name in to_labels]

class debug_publisher(object):
  def __init__(self):
    # '/debug/x_err_mag/data/'
    # '/debug/q_err_mag/data/'
    # rqt_plot /debug/x_err_mag/data /debug/q_err_mag/data

    # Namespace is optional; use "~" (private) params if desired.
    self.pub_x_err   = rospy.Publisher('/debug/err_mag', Float64, queue_size=10)

    # self.pub_x_err   = rospy.Publisher('/debug/x_err_mag', Float64, queue_size=10)
    # self.pub_q_err   = rospy.Publisher('/debug/q_err_mag',   Float64, queue_size=10)
    # self.pub_meas  = rospy.Publisher('/debug/meas',  Float64, queue_size=10)

    # self.pub_pos  = rospy.Publisher('/debug/pos_xyz',    Float64MultiArray, queue_size=10)
    # self.pub_quat = rospy.Publisher('/debug/quat_xyzw',  Float64MultiArray, queue_size=10)
    # self.pub_rpy  = rospy.Publisher('/debug/rpy',        Float64MultiArray, queue_size=10)

    # rqt_plot  /debug/cur_pos_xyz/data[0]/ /debug/cur_pos_xyz/data[1] /debug/cur_pos_xyz/data[2]
    #           /debug/tar_pos_xyz/data[0] /debug/tar_pos_xyz/data[1] /debug/tar_pos_xyz/data[2]
    #           /debug/xyz_err/data[0] /debug/xyz_err/data[1] /debug/xyz_err/data[2]
    self.pub_cur_xyzxyzw  = rospy.Publisher('/debug/cur_xyzxyzw', Float64MultiArray, queue_size=10)
    self.pub_tar_xyzxyzw  = rospy.Publisher('/debug/tar_xyzxyzw', Float64MultiArray, queue_size=10)
    self.pub_arm_jpsj_mat = rospy.Publisher('/debug/arm_jpsj_mat', Float64MultiArray, queue_size=10)
    # Array topic: pose = [x, y, z]
    # self.pub_cur_pos_xyz  = rospy.Publisher('/debug/cur_pos_xyz', Float64MultiArray, queue_size=10)
    # self.pub_tar_pos_xyz  = rospy.Publisher('/debug/tar_pos_xyz', Float64MultiArray, queue_size=10)
    self.pub_xyz_err      = rospy.Publisher('/debug/xyz_err', Float64MultiArray, queue_size=10)
    self.pub_q_dot        = rospy.Publisher('/debug/q_dot', Float64MultiArray, queue_size=10)
    # if USE_RPY:
      # rqt_plot  /debug/cur_ori_rpy/data[0]/ /debug/cur_ori_rpy/data[1] /debug/cur_ori_rpy/data[2]
      #           /debug/tar_ori_rpy/data[0] /debug/tar_ori_rpy/data[1] /debug/tar_ori_rpy/data[2]
      #           /debug/rpy_err/data[0] /debug/rpy_err/data[1] /debug/rpy_err/data[2]
    # self.pub_cur_ori_rpy  = rospy.Publisher('/debug/cur_ori_rpy', Float64MultiArray, queue_size=10)
    # self.pub_tar_ori_rpy  = rospy.Publisher('/debug/tar_ori_rpy', Float64MultiArray, queue_size=10)
    # self.pub_rpy_err      = rospy.Publisher('/debug/rpy_err', Float64MultiArray, queue_size=10)
    # else:
      # rqt_plot  /debug/cur_ori_xyzw/data[0]/ /debug/cur_ori_xyzw/data[1] /debug/cur_ori_xyzw/data[2]
      #           /debug/tar_ori_xyzw/data[0] /debug/tar_ori_xyzw/data[1] /debug/tar_ori_xyzw/data[2]
      #           /debug/xyzw_err/data[0] /debug/xyzw_err/data[1] /debug/xyzw_err/data[2]
    # self.pub_cur_ori_xyzw = rospy.Publisher('/debug/cur_ori_xyzw', Float64MultiArray, queue_size=10)
    # self.pub_tar_ori_xyzw = rospy.Publisher('/debug/tar_ori_xyzw', Float64MultiArray, queue_size=10)
    # self.pub_xyzw_err     = rospy.Publisher('/debug/xyzw_err', Float64MultiArray, queue_size=10)


    self.rate_hz = rospy.get_param('~rate_hz', DBGR_PUBLISH_RATE_HZ)
    self.rate = rospy.Rate(self.rate_hz)
    # (Optional) pre-build layout metadata once

    # Pre-build layouts once
    # self.layout_pos  = self.make_layout("xyz", 3)
    # self.layout_quat = self.make_layout("xyzw", 4)
    # self.layout_rpy  = self.make_layout("rpy", 3)


    self.layout_cur_tcp_xyzxyzw  = self.make_layout("xyzxyzw", 7)
    self.layout_tar_tcp_xyzxyzw  = self.make_layout("xyzxyzw", 7)
    self.layout_arm_jpsj_mat  = self.make_layout("mat", 36)


    # self.layout_cur_tcp_xyz  = self.make_layout("xyz", 3)
    # self.layout_tar_tcp_xyz  = self.make_layout("xyz", 3)
    self.layout_err_tcp_xyz      = self.make_layout("xyz", 3)
    self.layout_q_dot      = self.make_layout("xyz", 7)

    # if USE_RPY:
    # self.layout_cur_tcp_rpy  = self.make_layout("rpy", 3)
    # self.layout_tar_tcp_rpy  = self.make_layout("rpy", 3)
    # self.layout_err_tcp_rpy  = self.make_layout("rpy", 3)
    # else:
    # Use quaternions (x,y,z,w) for rotation debug topics
    # self.layout_cur_tcp_xyzw = self.make_layout("quat", 4)
    # self.layout_tar_tcp_xyzw = self.make_layout("quat", 4)
    # self.layout_err_tcp_xyzw = self.make_layout("quat", 4)

    # return

  def make_layout(self, label, size):
    """ Creates a 1D MultiArray layout for rqt/debug readability."""
    dim = MultiArrayDimension()
    dim.label = label
    dim.size = size
    dim.stride = size
    return [dim]

  def pub_array(self, pub, layout, data_list):
    msg = Float64MultiArray()
    msg.layout.dim = layout
    msg.layout.data_offset = 0
    # Flatten any nested lists/arrays (e.g., matrices) so Float64MultiArray gets scalars
    msg.data = np.asarray(data_list, dtype=float).ravel().tolist()
    pub.publish(msg)


  def publish_nbg(self, err_mag,
                        tar_xyzxyzw,
                        cur_xyzxyzw,
                        jpsj_mat,
                        xyz_err,
                        q_dot):
    # publish floats
    self.pub_x_err.publish(Float64(err_mag))
    self.pub_array(self.pub_xyz_err, self.layout_err_tcp_xyz, xyz_err)
    self.pub_array(self.pub_q_dot, self.layout_q_dot, q_dot)

    self.pub_array(self.pub_tar_xyzxyzw, self.layout_tar_tcp_xyzxyzw, tar_xyzxyzw)
    self.pub_array(self.pub_cur_xyzxyzw, self.layout_cur_tcp_xyzxyzw, cur_xyzxyzw)
    self.pub_array(self.pub_arm_jpsj_mat, self.layout_arm_jpsj_mat, jpsj_mat)



    # self.pub_x_err.publish(Float64(err_mag))
    # self.pub_q_err.publish(Float64(q_err_mag))
    # self.pub_array(self.pub_cur_pos_xyz, self.layout_cur_tcp_xyz, cur_pos_xyz)
    # self.pub_array(self.pub_tar_pos_xyz, self.layout_tar_tcp_xyz, tar_pos_xyz)
    # self.pub_array(self.pub_xyz_err, self.layout_err_tcp_xyz, xyz_err)
    # if USE_RPY:
    # self.pub_array(self.pub_cur_ori_rpy, self.layout_cur_tcp_rpy, cur_ori_rpy)
    # self.pub_array(self.pub_tar_ori_rpy, self.layout_tar_tcp_rpy, tar_ori_rpy)
    # self.pub_array(self.pub_rpy_err, self.layout_err_tcp_rpy, rpy_err)
    # else:
    # self.pub_array(self.pub_cur_ori_xyzw, self.layout_cur_tcp_xyzw, cur_ori_xyzw)
    # self.pub_array(self.pub_tar_ori_xyzw, self.layout_tar_tcp_xyzw, tar_ori_xyzw)
    # self.pub_array(self.pub_xyzw_err, self.layout_err_tcp_xyzw, xyzw_err)
    return

# ----------------------------------------------------- end of ros debugger class

class waypoint_obj:
  def __init__(self, wp_number, wp_name, startend, tcp_xyz, tcp_xyzw, joint_angles):
    self.wp_number = int(wp_number)
    self.wp_name = wp_name
    self.startend = startend # "start" or "end"
    self.tcp_xyz = tcp_xyz
    self.tcp_xyzw = tcp_xyzw
    self.joint_angles = joint_angles
    self.jointangle_labels = jointangle_labels
    # self.wp_xyzxyzwja6d = tcp_xyz + tcp_xyzw + joint_angles

    print("Created waypoint_obj: %s" % self.wp_name)
    # print("  wp.wp_xyzxyzwja6d: %s" % str(self.wp_xyzxyzwja6d))
    # pdb.set_trace()



def load_wps_moveit(wps):
  waypoints = []
  for wp in wps:
    wpose = Pose()
    wpose.position.x = wp[WPLA_POSE_X]
    wpose.position.y = wp[WPLA_POSE_Y]
    wpose.position.z = wp[WPLA_POSE_Z]
    wpose.orientation.x = wp[WPLA_QUAT_X]
    wpose.orientation.y = wp[WPLA_QUAT_Y]
    wpose.orientation.z = wp[WPLA_QUAT_Z]
    wpose.orientation.w = wp[WPLA_QUAT_W]
    waypoints.append(wpose)
  return waypoints


def pose_position_error(a, b):
  dx = a.position.x - b.position.x
  dy = a.position.y - b.position.y
  dz = a.position.z - b.position.z
  return math.sqrt(dx * dx + dy * dy + dz * dz)


def pose_orientation_error_rad(a, b):
  dot = (
      a.orientation.x * b.orientation.x +
      a.orientation.y * b.orientation.y +
      a.orientation.z * b.orientation.z +
      a.orientation.w * b.orientation.w
  )
  dot = min(1.0, max(-1.0, abs(dot)))
  return 2.0 * math.acos(dot)


def get_joint_state_topics():
  try:
    topics = rospy.get_published_topics()
  except Exception:
    return []
  return [name for name, msg_type in topics if msg_type == 'sensor_msgs/JointState']


def build_roscpp_argv(argv):
  roscpp_argv = list(argv)
  has_joint_states_remap = any(
      arg.startswith('joint_states:=') or arg.startswith('/joint_states:=')
      for arg in roscpp_argv
  )
  if not has_joint_states_remap:
    roscpp_argv.append('joint_states:=%s' % JOINT_STATES_TOPIC)
  return roscpp_argv


def wait_for_fresh_robot_state(group, timeout_sec=STATE_WAIT_TIMEOUT, max_age_sec=STATE_MAX_AGE):
  start_wall = time.time()
  last_reason = "no joint state received yet"
  got_topic_sample = False

  while not rospy.is_shutdown() and (time.time() - start_wall) < timeout_sec:
    now = rospy.Time.now()
    use_sim_time = rospy.get_param('/use_sim_time', False)
    if use_sim_time and now.to_sec() == 0.0:
      last_reason = "ROS time is 0.0 while /use_sim_time is true (missing /clock)"
      rospy.sleep(0.1)
      continue

    # Ground truth freshness check from the actual JointState topic.
    try:
      js = rospy.wait_for_message(JOINT_STATES_TOPIC, JointState, timeout=0.25)
      got_topic_sample = True
    except rospy.ROSException:
      last_reason = "no messages on %s" % JOINT_STATES_TOPIC
      rospy.sleep(0.1)
      continue

    if not js.name:
      last_reason = "received empty JointState on %s" % JOINT_STATES_TOPIC
      rospy.sleep(0.1)
      continue

    stamp = js.header.stamp
    if stamp.to_sec() == 0.0:
      last_reason = "JointState stamp is 0.0 on %s" % JOINT_STATES_TOPIC
      rospy.sleep(0.1)
      continue

    age = (now - stamp).to_sec()
    if age < -STATE_MAX_FUTURE_SKEW:
      last_reason = "JointState timestamp is in the future by %.3fs" % (-age)
      rospy.sleep(0.1)
      continue
    if age < 0.0:
      age = 0.0
    if age > max_age_sec:
      last_reason = "JointState is stale by %.3fs (max %.3fs)" % (age, max_age_sec)
      rospy.sleep(0.1)
      continue

    # Then confirm MoveIt can actually read current joint values.
    try:
      joints = group.get_current_joint_values()
    except Exception as exc:
      last_reason = "MoveIt get_current_joint_values failed: %s" % exc
      rospy.sleep(0.1)
      continue
    if len(joints) == 0:
      last_reason = "MoveIt current joint vector is empty"
      rospy.sleep(0.1)
      continue

    return True, age, len(joints), "fresh"

  if got_topic_sample:
    last_reason = "%s; MoveIt did not become ready" % last_reason
  return False, None, None, last_reason





# ----------------------------------------------------- waypoint manipulation class
class manipulation_manager(object): # manipulation manager
  def __init__(self):
    # ------------------------------------------- General
    self._speed = mov_speed
    self._accuracy = accuracy
    self.waypoints = list()



    # ------------- Create baxter_interface limb instance
    self._arm = limb
    self._left_arm = baxter_interface.limb.Limb(self._arm)
    self._left_joint_names = self._left_arm.joint_names()
    # --------------------------  Verify robot is enabled
    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()

    # Gravity compensation should be active once the robot is enabled.
    # Subscribe to the torque stream and wait for a recent message so we
    # don't start moving with gravity compensation suppressed.
    self._grav_comp_active = False
    self._last_grav_comp_msg_time = None
    self._grav_topic = "/robot/limb/%s/gravity_compensation_torques" % self._arm
    self._grav_comp_sub = rospy.Subscriber(
        self._grav_topic, SEAJointState, self._grav_comp_cb, queue_size=1)
    self._wait_for_gravity_compensation(timeout=GRAV_COMP_TIMEOUT_S)

    # Jacobian helper for velocity control.
    self.bax_kdl = baxter_pykdl.baxter_kinematics(self._arm)
    # Cache joint order Baxter expects (s0, s1, e0, e1, w0, w1, w2).
    self._joint_names = list(getattr(self.bax_kdl, "_joint_names", self._left_arm.joint_names()))
    print("self._joint_names: %s  " % str(self._joint_names))
    # Sanity check: KDL joint order must match Limb joint order.
    limb_order = list(self._left_arm.joint_names())
    if self._joint_names != limb_order:
      rospy.logwarn("KDL joint order (%s) differs from Limb order (%s); velocity mapping could be wrong",
                    self._joint_names, limb_order)
    else:
      rospy.loginfo("Joint order OK: %s", self._joint_names)

    # rospy.init_node("rsdk_ik_service_client")
    if MOVEIT_IK_SERVICE_ENABLED:
      self.IK_ns = IK_NS
      self.iksvc = rospy.ServiceProxy(self.IK_ns, SolvePositionIK)
      self.ikreq = SolvePositionIKRequest()
      # MoveIt IK service (compute_ik)
      self.moveit_ik_ns = MOVEIT_IK_NS
      self.moveit_iksvc = rospy.ServiceProxy(self.moveit_ik_ns, GetPositionIK)


    # -----------------------------  Create Navigator I/O
    self._navigator_io = baxter_interface.Navigator(self._arm)

    if BAXTER_IK_SERVICE_ENABLED:
      # --------------------  create IK service client node
      rospy.init_node(RSDK_IK_CLIENT_NS)
      self.ik_nodespace = RSDK_IK_NS
      self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
      self.ikreq = SolvePositionIKRequest()



    self._pub_rate = rospy.Publisher('robot/joint_state_publish_rate',
                                      UInt16, queue_size=10)
    self.control_rate = CONTROL_FREQ_HZ  # Hz
    self.KP = TCP_KP # position gain
    self.KO = TCP_KO # orientation gain
    self.dist_tol = TCP_DIST_TOL # 5 cm
    self.rot_tol = TCP_ROT_TOL # ~30 degrees
    self.dist_step = TCP_DIST_STEP # 1 cm
    self.quat_step = TCP_QUAT_STEP #5
    self._pub_rate.publish(self.control_rate)

  def mov_wp_jacobian(self, wp, dbgr):

    tar_xyzxyzw = np.hstack((np.array(wp.get("tcp_xyz")), np.array(wp.get("tcp_xyzw"))))
    # x_err_tol = 0.01
    # pdb.set_trace()

    cur_pose = self._left_arm.endpoint_pose()
    cur_xyz  = np.array(cur_pose["position"])
    cur_xyzw = np.array(cur_pose["orientation"])
    # cur_xyzw_prev = cur_xyzw.copy()
    cur_xyzxyzw = np.hstack((cur_xyz, cur_xyzw))
    j_angles = self._left_arm.joint_angles()
    # q = np.array(j_angles.values())
    err_mag = np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)
    print("x_err: ", err_mag)
    print("x_des: ", tar_xyzxyzw)
    print("x: ", cur_xyzxyzw)
    while not rospy.is_shutdown() and not err_mag < self.dist_tol:
      self._pub_rate.publish(self.control_rate)
      # elapsed = rospy.Time.now() - start
      cur_pose = self._left_arm.endpoint_pose()

      cur_xyzw = np.array(cur_pose["orientation"])
      tar_u_xyzxyzw = tar_xyzxyzw.copy()
      tar_u_xyzxyzw[3:] = self.unroll_tar_quat(cur_xyzw, tar_xyzxyzw[3:])
      # cur_xyzw_prev = cur_xyzw.copy()
      cur_xyzxyzw = np.hstack((np.array(cur_pose["position"]), np.array(cur_pose["orientation"])))

      # x_dot = ((tar_xyzxyzw - cur_xyzxyzw)/np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)) * self.dist_step

      xyz_err = tar_u_xyzxyzw[:3] - cur_xyzxyzw[:3]
      x_dot_xyz = ((tar_u_xyzxyzw[:3] - cur_xyzxyzw[:3])/np.linalg.norm(tar_u_xyzxyzw[:3] - cur_xyzxyzw[:3])) * self.dist_step
      # x_dot_xyz = np.array([0, 0, 0]) * self.dist_step # nbug
      # x_dot_xyz = np.array([0, 0, 1]) * self.dist_step # nbug

      x_dot_xyzw = ((tar_u_xyzxyzw[3:] - cur_xyzxyzw[3:])/np.linalg.norm(tar_u_xyzxyzw[3:] - cur_xyzxyzw[3:])) * self.quat_step
      x_dot = np.hstack((x_dot_xyz, x_dot_xyzw))

      x_dot = x_dot.reshape((-1,1))
      x_dot = x_dot[:-1,:] # remove w
      j_angles = self._left_arm.joint_angles()
      print("j_angles: ", j_angles)
      print("j_angle_labels", self._left_arm.joint_names())
      # q = np.array(j_angles.values())# j_mppinv = self.get_jacobian_mppinv(q)
      j_pinv = self.bax_kdl.jacobian_pseudo_inverse(j_angles)
      jpsj_mat = np.dot(self.bax_kdl.jacobian(), self.bax_kdl.jacobian_pseudo_inverse())
      jpsj_mat = list(jpsj_mat)
      # pdb.set_trace()
      # self.bax_kdl.

      q_dot = np.dot(j_pinv, x_dot)
      # q = q + (j_pinv @ x_dot)
      cmd = self.make_jvel_cmd(q_dot)
      self._left_arm.set_joint_velocities(cmd)
      # rate.sleep()
      cur_pose = self._left_arm.endpoint_pose()
      cur_xyzxyzw = np.hstack((np.array(cur_pose["position"]), np.array(cur_pose["orientation"])))
      err_mag = np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)

      # print("x_err: ", err_mag)
      # print("x_des: ", tar_xyzxyzw)
      # print("x: ", cur_xyzxyzw)
      # pdb.set_trace()
      dbgr.publish_nbg(
                        err_mag,
                        tar_u_xyzxyzw,
                        cur_xyzxyzw,
                        jpsj_mat,
                        xyz_err,
                        q_dot.ravel().tolist()
      )

    return

  def quat_abs(self, quat):
    return quat if quat[3] >= 0.0 else -quat

  def unroll_tar_quat(self, cur_xyzw, tar_xyzw):
    n_tar_xyzw = np.array(tar_xyzw)
    # Make initial rotation be the "short way around"
    n_tar_xyzw = self.quat_abs(n_tar_xyzw)

    # If more than 180 degrees away from current frame
    # rotation then flip to opposite hemisphere
    if np.dot(n_tar_xyzw, cur_xyzw) < 0.0:
        n_tar_xyzw = -n_tar_xyzw

    return n_tar_xyzw

# void quat_unroll_inplace(slice1d<quat> rotations)
# {
#     // Make initial rotation be the "short way around"
#     rotations(0) = quat_abs(rotations(0));

#     // Loop over following rotations
#     for (int i = 1; i < rotations.size; i++)
#     {
#         // If more than 180 degrees away from previous frame
#         // rotation then flip to opposite hemisphere
#         if (quat_dot(rotations(i), rotations(i - 1)) < 0.0f)
#         {
#             rotations(i) = -rotations(i);
#         }
#     }
# }


  def make_jvel_cmd(self, q_dot):
    joint_names = self._left_arm.joint_names()


    joint_names = jointangle_labels # nbug
    # print()
    q_dot2 = np.array([q_dot[2], q_dot[3], q_dot[0], q_dot[1], q_dot[4], q_dot[5], q_dot[6]])
    # pdb.set_trace()
    cmd = dict([(joint, q_dot2[i]) for i, joint in enumerate(joint_names)])

    print("jvel cmd: ", cmd)
    return cmd

  def _reset_control_modes(self):
    rate = rospy.Rate(self.control_rate)
    for _ in range(100):
      if rospy.is_shutdown():
          return False
      self._left_arm.exit_control_mode()
      # self._right_arm.exit_control_mode()
      self._pub_rate.publish(100)  # 100Hz default joint state rate
      rate.sleep()
    return True

  def _grav_comp_cb(self, msg):
    """Callback for gravity compensation torques stream."""
    # Consider a message valid only if torque fields are populated for all joints.
    expected_len = len(getattr(self, "_joint_names", []))
    has_torques = False
    if expected_len == 0:
      has_torques = True  # fallback: any message counts if we don't know joint count yet
    else:
      # Accept either gravity_only or gravity_model_effort since some drivers fill only one.
      if msg.gravity_only and len(msg.gravity_only) == expected_len:
        has_torques = True
      elif msg.gravity_model_effort and len(msg.gravity_model_effort) == expected_len:
        has_torques = True
      elif msg.commanded_effort and len(msg.commanded_effort) == expected_len:
        has_torques = True
    if has_torques:
      self._last_grav_comp_msg_time = rospy.Time.now()
      self._grav_comp_active = True

  def _wait_for_gravity_compensation(self, timeout=GRAV_COMP_TIMEOUT_S):
    """
    Ensure gravity compensation torques are streaming before motion.
    If nothing arrives, continue but warn so operators know why motion may feel heavy.
    """
    # First try a direct blocking wait for a message on the gravity topic.
    try:
      msg = rospy.wait_for_message(self._grav_topic, SEAJointState, timeout=timeout)
      expected_len = len(getattr(self, "_joint_names", []))
      valid_len = expected_len if expected_len else len(msg.name or [])
      torques_len = len(msg.gravity_only or msg.gravity_model_effort or msg.commanded_effort or [])
      if torques_len == valid_len and torques_len > 0:
        self._last_grav_comp_msg_time = rospy.Time.now()
        self._grav_comp_active = True
        rospy.loginfo("Gravity compensation torques streaming on limb '%s'.", self._arm)
        return
      else:
        rospy.logwarn("Received gravity compensation message but torque vector size mismatch (%d vs expected %d).",
                      torques_len, valid_len)
    except rospy.ROSException:
      # Fall through to time-based retry logic
      pass

    # Fallback: allow some extra time for the subscriber callback to fire.
    start = rospy.Time.now()
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
      if (self._last_grav_comp_msg_time is not None and
          (rospy.Time.now() - self._last_grav_comp_msg_time).to_sec() < 1.0):
        rospy.loginfo("Gravity compensation torques streaming on limb '%s'.", self._arm)
        return
      if (rospy.Time.now() - start).to_sec() > timeout:
        msg = ("No gravity compensation torques received on /robot/limb/%s/gravity_compensation_torques "
               "within %.1f s." % (self._arm, timeout))
        if GRAV_COMP_REQUIRED:
          rospy.logerr(msg + " Aborting motion because GRAV_COMP_REQUIRED=True.")
          raise RuntimeError(msg)
        else:
          rospy.logwarn(msg + " Continuing without confirmation (GRAV_COMP_REQUIRED=False).")
          return
      rate.sleep()

  def set_neutral(self):

    """
    Sets both arms back into a neutral pose.
    """
    print("Moving to neutral pose...")
    self._left_arm.move_to_neutral()
    # self._right_arm.move_to_neutral()

  # def clean_shutdown(self):
  #   print("\nExiting example...")
  #   #return to normal
  #   self._reset_control_modes()
  #   # self.set_neutral()
  #   if not self._init_state:
  #     print("Disabling robot...")
  #     self._rs.disable()
  #   return True

  # def mov_wp_jacobian(self, wp, dbgr):
  #   rate = rospy.Rate(self.control_rate)
  #   joint_names = self._joint_names
  #   # rospy.loginfo("Starting Waypoint Mission...")
  #   rospy.loginfo("[mspace mover]> move to waypoint: %s" % wp.get("wp_name"))
  #   reached = False
  #   while not rospy.is_shutdown() and not reached:
  #     # Get command and status
  #     q_dot, reached = self.get_velocity_command(wp.get("tcp_xyz"), wp.get("tcp_xyzw"), dbgr)
  #     if reached:
  #       rospy.loginfo("Waypoint reached! $", wp.get("wp_name") )
  #       break

  #     print("joint names(rob): %s" % str(joint_names))
  #     print("joint names(wp): %s" % str(wp.get("jointangle_labels")))
  #     # print("q_dot: %s" % str(q_dot))
  #     # Flatten to a 1-D float list and publish in the robot's joint order.
  #     q_dot_flat = np.asarray(q_dot, dtype=float).reshape(-1)
  #     if q_dot_flat.size != len(joint_names):
  #       rospy.logwarn("q_dot size %d does not match joint_names %d; skipping velocity command",
  #                     q_dot_flat.size, len(joint_names))
  #       break
  #     cmd = dict(zip(joint_names, q_dot_flat))
  #     self._left_arm.set_joint_velocities(cmd)
  #     print("\n\n ")
  #     rate.sleep()

  #   # Stop residual motion.
  #   self._left_arm.set_joint_velocities(dict((jn, 0.0) for jn in joint_names))
  #   return


  def get_velocity_command(self, tar_xyz, tar_xyzw, dbgr):
    tar_xyz = np.array(tar_xyz)
    tar_xyzw = np.array(tar_xyzw)
    tar_rotm = Rotation.Quaternion(tar_xyzw[0],
                                   tar_xyzw[1],
                                   tar_xyzw[2],
                                   tar_xyzw[3])
    print("[get_velocity_command]>")
    print("[0377]> tar_xyz.shape: %s" % str(tar_xyz.shape))
    print("[0378]> tar_xyz: %s" % str(tar_xyz))
    print("[0379]> tar_xyzw.shape: %s" % str(tar_xyzw.shape))
    print("[0381]> tar_xyzw: %s" % str(tar_xyzw))
    # print("\n\n")

    """Calculates q_dot based on a specific target."""
    # Current Position & Orientation
    cur_pose = self._left_arm.endpoint_pose()
    cur_xyz = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
    cur_rotm = Rotation.Quaternion(cur_pose['orientation'].x,
                                  cur_pose['orientation'].y,
                                  cur_pose['orientation'].z,
                                  cur_pose['orientation'].w)
    # pdb.set_trace()
    print("[0395]> cur_xyz.shape: %s" % str(cur_xyz.shape))
    print("[0396]> cur_xyz: %s" % str(cur_xyz))
    # print("[0397]> cur_xyzw.shape: %s" % str(cur_rotm.GetQuaternion()))
    print("[0398]> cur_xyzw: %s" % str(cur_rotm.GetQuaternion()))
    # print("\n\n")

    # pdb.set_trace()

    print("x_err: %s" % str(cur_xyz - tar_xyz))
    print("x_dis (m): %s" % str(np.linalg.norm(cur_xyz - tar_xyz)))

    # 1. Linear Error & Velocity
    err_xyz = tar_xyz - cur_xyz
    dist_xyz = np.linalg.norm(err_xyz)
    print("dist_xyz: %s" % str(dist_xyz))
    print("err_xyz: %s" % str(err_xyz))
    print("err_xyz.shape: %s" % str(err_xyz.shape))

    # dist = .1 # 10 cm
    # pos_err = pos_err / np.linalg.norm(pos_err) * dist
    # pos_dir = np.array([ 1.0, 0.0, 0.0]) # +x
    # pos_dir = np.array([-1.0, 0.0, 0.0]) # -x
    # pos_dir = np.array([ 0.0, 1.0, 0.0]) # +y
    # pos_dir = np.array([ 0.0,-1.0, 0.0]) # -y
    # pos_dir = np.array([ 0.0, 0.0, 1.0]) # +z
    # pos_dir = np.array([ 0.0, 0.0,-1.0]) # -z
    # print("pos_dir: %s" % str(pos_dir))
    # err_xyz = pos_dir * dist

    print("err_xyz: %s" % str(err_xyz))
    # Scale by configured speed so the arm visibly moves toward the target.
    v_lin = self._speed * self.KP * err_xyz
    print("v_lin: %s" % str(v_lin))
    print("v_lin.shape: %s" % str(v_lin.shape))


    # Precompute target quaternion + RPY for debug/reached checks
    tar_rotm = Rotation.Quaternion(*tar_xyzw)

    rpy_cur = np.array(cur_rotm.GetRPY())
    rpy_tar = np.array(tar_rotm.GetRPY())
    rpy_err = rpy_tar - rpy_cur
    rpy_err = (rpy_err + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]

    print("rpy_err.shape: %s" % str(rpy_err.shape))


    # Compute quaternion error for debug and/or control
    # (target * current^-1) gives rotation that takes current -> target
    err_rotm = tar_rotm * cur_rotm.Inverse()

    # Quaternion "angles"/magnitude (useful for debugging)
    # PyKDL returns a Vector here, which numpy treats as dtype=object and breaks
    # np.linalg.norm (AttributeError: 'Vector' object has no attribute 'sqrt').
    # Cast to a plain float array first.
    err_rotv = err_rotm.GetRot()
    err_rotv = np.array([err_rotv[0], err_rotv[1], err_rotv[2]], dtype=float)
    print("err_rotv.shape: %s" % str(err_rotv.shape))
    err_rotv_rad = float(np.linalg.norm(err_rotv))  # rad

    print("err_rotv: %s" % str(err_rotv))
    print("err_rotv_rad: %s" % str(err_rotv_rad))


    # 2. Angular Error & Velocity
    # if USE_RPY:
    #   v_ang = self._speed * self.KO * rpy_err

    # else: # use_quat
    v_ang = self._speed * self.KO * err_rotv

    rpy_err_mag = float(np.linalg.norm(rpy_err))
    pos_err_mag = float(np.linalg.norm(err_xyz))

    print("v_ang: %s" % str(v_ang))
    print("v_ang.shape: %s" % str(v_ang.shape))
    print("pos_err_mag: %s" % str(pos_err_mag))
    print("rpy_err_mag: %s" % str(rpy_err_mag))



    # 2. Choose control mode (translation first, then orientation)
    V = np.array([v_lin[0], v_lin[1], v_lin[2], v_ang[0], v_ang[1], v_ang[2]])
    pos_only_thresh = 0.05  # [m] use pure translational control until this close
    lambda_dls = 0.05       # damping for pseudo-inverse

    self.bax_kdl.print_robot_description()
    self.bax_kdl.print_kdl_chain()

    J_full = self.bax_kdl.jacobian(self._left_arm.joint_angles())
    q_dot = None

    if dist_xyz > pos_only_thresh:
      # Translation-only: 3x7 pseudo-inverse with damping.
      J_lin = np.asarray(J_full)[0:3, :]
      J_lin_J_linT = np.dot(J_lin, J_lin.T)
      q_dot = np.dot(J_lin.T, np.linalg.solve(J_lin_J_linT + (lambda_dls ** 2) * np.eye(3), v_lin))
    else:
      # Full 6D with orientation (weighted toward position).
      W = np.diag([1.0, 1.0, 1.0, 0.3, 0.3, 0.3])
      JW = np.dot(W, np.asarray(J_full))
      VW = np.dot(W, V)
      JW_JW_T = np.dot(JW, JW.T)
      q_dot = np.dot(JW.T, np.linalg.solve(JW_JW_T + (lambda_dls ** 2) * np.eye(6), VW))

    q_dot = np.asarray(q_dot, dtype=float).reshape(-1)
    q_dot = np.clip(q_dot, -0.8, 0.8)

    # Extra quaternion debug (angles + error)
    # print("q_err: %s" % str(err_rotm))
    # print("q_rotvec: %s" % str(err_rotv))
    # print("q_err_angle (rad): %s" % str(err_rotv_rad))

    # 3. Check if target is reached
    # Use RPY magnitude for thresholding (consistent, wrapped) even if controlling with quaternion
    reached = (pos_err_mag < self.dist_tol) and (rpy_err_mag < self.rot_tol)

    print("q_dot: %s" % str(q_dot))
    print("reached: %s" % str(reached))
    print("\n\n")

    # NOTE: Your original publish call had a missing comma between q_err and rpy_tar.
    # dbgr.publish_nbg(
    #   pos_err_mag,
    #   err_rotv_rad,
    #   cur_xyz.tolist(),
    #   tar_xyz.tolist(),
    #   err_xyz.tolist(),
    #   list(cur_rotm.GetQuaternion()),
    #   list(tar_rotm.GetQuaternion()),
    #   list(err_rotm.GetQuaternion()),
    #   rpy_cur.tolist(),
    #   rpy_tar.tolist(),
    #   rpy_err.tolist()
    # )

    return q_dot, reached


  # def mov_wp_iks_segment(self, wp, dbgr):




  #   return

  # def mov_wp_ikservice(self, wp, dbgr):
  #   """
  #   MoveIt-based IK using /compute_ik with retries + jittered goals.
  #   Keeps the external interface unchanged.
  #   """
  #   base_xyz = np.array(wp.get("tcp_xyz"), dtype=float)
  #   base_xyzw = wp.get("tcp_xyzw")

  #   # Prepare seed options
  #   current_angles = self._left_arm.joint_angles()  # dict name->rad
  #   wp_seed_dict = None
  #   wp_joint_angles = wp.get("joint_angles")
  #   if wp_joint_angles is not None:
  #     ja_robot = reorder_joint_angles(wp_joint_angles,
  #                                     wp.get("jointangle_labels", jointangle_labels),
  #                                     self._joint_names)
  #     wp_seed_dict = dict(zip(self._joint_names, ja_robot))

  #   err_map = {
  #     MoveItErrorCodes.SUCCESS: "SUCCESS",
  #     MoveItErrorCodes.NO_IK_SOLUTION: "NO_IK_SOLUTION",
  #     MoveItErrorCodes.PLANNING_FAILED: "PLANNING_FAILED",
  #     MoveItErrorCodes.TIMED_OUT: "TIMED_OUT",
  #   }

  #   for attempt in range(IK_MAX_ATTEMPTS):
  #     req = GetPositionIKRequest()
  #     ikreq = req.ik_request
  #     ikreq.group_name = MOVEIT_GROUP_NAME
  #     ikreq.avoid_collisions = True
  #     ikreq.attempts = 1
  #     ikreq.timeout = rospy.Duration(min(2.0, IK_SERVICE_TIMEOUT))

  #     # --- pose with optional jitter to relax constraints
  #     hdr = Header(stamp=rospy.Time.now(), frame_id='base')
  #     if attempt == 0:
  #       pos = base_xyz
  #       quat = base_xyzw
  #       pos_jitter_norm = 0.0
  #       rot_jitter_deg = 0.0
  #     else:
  #       pos = base_xyz + np.random.uniform(-IK_POS_JITTER, IK_POS_JITTER, 3)
  #       base_rot = Rotation.Quaternion(base_xyzw[0], base_xyzw[1], base_xyzw[2], base_xyzw[3])
  #       delta_rpy = np.random.uniform(-IK_ROT_JITTER_RAD, IK_ROT_JITTER_RAD, 3)
  #       jitter_rot = Rotation.RPY(delta_rpy[0], delta_rpy[1], delta_rpy[2])
  #       rot = base_rot * jitter_rot
  #       quat = rot.GetQuaternion()
  #       pos_jitter_norm = np.linalg.norm(pos - base_xyz)
  #       rot_jitter_deg = math.degrees(max(abs(delta_rpy)))

  #     ikreq.pose_stamped = PoseStamped(
  #       header=hdr,
  #       pose=Pose(
  #         position=Point(x=pos[0], y=pos[1], z=pos[2]),
  #         orientation=Quaternion(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
  #       )
  #     )

  #     # --- seed selection per attempt
  #     seed = JointState()
  #     seed.name = self._joint_names
  #     if attempt == 0 and current_angles:
  #       seed.position = [current_angles[name] for name in self._joint_names]
  #     elif attempt == 1 and wp_seed_dict:
  #       seed.position = [wp_seed_dict[name] for name in self._joint_names]
  #     else:
  #       jitter = np.random.uniform(-0.25, 0.25, len(self._joint_names))
  #       if current_angles:
  #         seed.position = [current_angles[name] + jitter[i] for i, name in enumerate(self._joint_names)]
  #       else:
  #         seed.position = jitter.tolist()
  #     ikreq.robot_state = RobotState(joint_state=seed)

  #     try:
  #       rospy.wait_for_service(self.moveit_ik_ns, IK_SERVICE_TIMEOUT)
  #       resp = self.moveit_iksvc(req)
  #     except (rospy.ServiceException, rospy.ROSException), e: # type: ignore
  #       rospy.logerr("MoveIt IK call failed (attempt %d/%d): %s" %
  #                    (attempt + 1, IK_MAX_ATTEMPTS, e)) # type: ignore
  #       continue

  #     err_name = err_map.get(resp.error_code.val, "CODE_%d" % resp.error_code.val)
  #     if resp.error_code.val == MoveItErrorCodes.SUCCESS and resp.solution.joint_state.name:
  #       joint_dict = dict(zip(resp.solution.joint_state.name, resp.solution.joint_state.position))
  #       limb_joints = dict((n, joint_dict[n]) for n in self._joint_names if n in joint_dict)
  #       if len(limb_joints) != len(self._joint_names):
  #         rospy.logwarn("MoveIt IK success but missing joints (%d/%d); skipping attempt %d",
  #                       len(limb_joints), len(self._joint_names), attempt + 1)
  #         continue

  #       rospy.loginfo("MoveIt IK SUCCESS attempt %d/%d (pos_jitter=%.3f m, rot_jitter<=%.1f deg, err=%s)" %
  #                     (attempt + 1, IK_MAX_ATTEMPTS, pos_jitter_norm, rot_jitter_deg, err_name))
  #       rospy.logdebug("IK Joint Solution: %s" % limb_joints)

  #       self._left_arm.set_joint_position_speed(mov_speed)
  #       self._left_arm.move_to_joint_positions(limb_joints,
  #                                          timeout=20.0,
  #                                          threshold=IK_MOVE_THRESHOLD)
  #       return 0

  #     rospy.logwarn("MoveIt IK attempt %d/%d failed (%s) (pos_jitter=%.3f m, rot_jitter<=%.1f deg)" %
  #                   (attempt + 1, IK_MAX_ATTEMPTS, err_name, pos_jitter_norm, rot_jitter_deg))

  #   rospy.logerr("MoveIt IK FAILED after %d attempts for waypoint: %s" %
  #                (IK_MAX_ATTEMPTS, wp.get("wp_name")))
  #   return 1



  def _wait_for_position(self, target_xyz, pos_tol=0.01, timeout=5.0):
    """Poll endpoint position until within tolerance or timeout."""
    start = rospy.Time.now()
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
      cur_pose = self._left_arm.endpoint_pose()
      cur_xyz = np.array([
        cur_pose['position'].x,
        cur_pose['position'].y,
        cur_pose['position'].z
      ], dtype=float)
      err = np.linalg.norm(target_xyz - cur_xyz)
      if err < pos_tol:
        return True
      if (rospy.Time.now() - start).to_sec() > timeout:
        rospy.logwarn("[wait_for_position] Timed out waiting for waypoint (err=%.4f m)", err)
        return False
      rate.sleep()

  def clean_shutdown(self):
    print("\nExiting example...")
    if not self._init_state:
      print("Disabling robot...")
      self._rs.disable()
    return True

# ----------------------------------------------------- test config class
class Test_Config:
  def __init__(self, session_dir, test_name):
    if not os.path.isdir(session_dir):
      sys.stderr.write("[ln:0067]>Test session directory not found: %s\n" % session_dir)
      sys.exit(1)
    self.session_dir = session_dir
    self.session_name = os.path.basename(os.path.normpath(session_dir))
    # init terminal print
    print("[ln:0072]>%sLoading test session from: %s%s%s" % (GREEN, CYAN, session_dir, RESET))
    print("[ln:0073]>%sSession name: %s%s%s" % (GREEN, CYAN, self.session_name, RESET))
    self.test_name = test_name
    self.test_dir = os.path.join(self.session_dir, self.test_name)
    if not os.path.isdir(self.test_dir):
      sys.stderr.write("[ln:0080]>Test directory not found: %s\n" % self.test_dir)
      sys.exit(1)
    print("[ln:0083]>%sLoaded test: %s%s%s" % (GREEN, CYAN, self.test_name, RESET))
    self.wps_csv_path = os.path.join(self.session_dir, "config", "waypoints_table.csv")
    self.wps_dict = self.load_wps_dict(self.wps_csv_path)
    self.test_cfg_yaml_path = os.path.join(self.test_dir, self.test_name + "_config.yaml")
    self.test_cfg = self.load_yaml_obj(self.test_cfg_yaml_path)

    # -- load defaults
    # self.traj_increment_m = 0.05 # 5 cm
    self.post_mv_stk_sleep_secs = 2.0 # seconds

    print("[ln:0090]>Loaded test config from: %s" % self.test_cfg_yaml_path)
    # pdb.set_trace()

  def load_yaml_obj(self, yaml_path):
    if not os.path.isfile(yaml_path):
      sys.stderr.write("Test config YAML not found: %s\n" % yaml_path)
      sys.exit(1)

    try:
      with open(yaml_path, 'r') as yaml_file:
        test_obj = yaml.safe_load(yaml_file) or {}
    except Exception as exc:
      sys.stderr.write("Failed to read test config %s: %s\n" % (yaml_path, exc))
      sys.exit(1)

    if not isinstance(test_obj, dict):
      sys.stderr.write("Test config %s must be a mapping of keys to values\n" % yaml_path)
      sys.exit(1)

    wp_names = test_obj.get('wp_list') or []

    if not isinstance(wp_names, (list, tuple)):
      wp_names = [wp_names]
    if len(wp_names) < 2:
      sys.stderr.write("Config %s must include at least two waypoints in wp_list\n" % yaml_path)
      sys.exit(1)

    wp_entries = []
    for name in wp_names:
      if name not in self.wps_dict:
        sys.stderr.write("Waypoint '%s' not found in table %s\n" % (name, self.wps_csv_path))
        sys.exit(1)
      wp_entries.append(self.wps_dict[name])

    self.init_pose = self.wps_dict.get('init') or self.wps_dict.get('init_pose')
    if self.init_pose is None:
      sys.stderr.write("Init waypoint 'init' not found in %s\n" % self.wps_csv_path)
      sys.exit(1)

    self.wp_list = wp_entries

    self.testrun_loop = int(test_obj.get('testrun_loop', 1))
    self.test_name = test_obj.get('test_name', self.test_name)
    self.waypoint_loop = int(test_obj.get('waypoint_loop', 1))
    self.tcp_accel = test_obj.get('tcp_accel')
    self.tcp_speed = test_obj.get('tcp_speed')
    self.test_id = test_obj.get('test_id')
    self.test_length = int(test_obj.get('test_length', len(wp_names)))

    return test_obj


  def load_wps_dict(self, csv_path):
    if not os.path.isfile(csv_path):
      sys.stderr.write("Waypoints CSV not found: %s\n" % csv_path)
      sys.exit(1)

    try:
      df = pd.read_csv(csv_path)
    except Exception as exc:
      sys.stderr.write("Failed to read waypoints CSV %s: %s\n" % (csv_path, exc))
      sys.exit(1)

    wps = {}
    for _, row in df.iterrows():
      name = row.get("wp_name")
      if not name:
        continue
      try:
        wps[name] = {
            "wp_number": int(row["wp_number"]),
            "wp_name": name,
            "tcp_xyz": [
                float(row["tcp_pose_x"]),
                float(row["tcp_pose_y"]),
                float(row["tcp_pose_z"]),
            ],
            "tcp_xyzw": [
                float(row["tcp_ort_x"]),
                float(row["tcp_ort_y"]),
                float(row["tcp_ort_z"]),
                float(row["tcp_ort_w"]),
            ],
            "joint_angles": [
                float(row["left_e0"]),
                float(row["left_e1"]),
                float(row["left_s0"]),
                float(row["left_s1"]),
                float(row["left_w0"]),
                float(row["left_w1"]),
                float(row["left_w2"]),
            ],
        }
      except Exception as exc:
        sys.stderr.write("Invalid waypoint entry for %s: %s\n" % (name, exc))
        sys.exit(1)
    return wps


  def _extract_xyz(self, wp_entry):
    """Return np.array([x,y,z]) from a waypoint dict/list/array."""
    if isinstance(wp_entry, dict):
      if 'tcp_xyz' in wp_entry:
        return np.asarray(wp_entry['tcp_xyz'], dtype=float)
      if 'xyz' in wp_entry:
        return np.asarray(wp_entry['xyz'], dtype=float)
    arr = np.asarray(wp_entry, dtype=float).ravel()
    if arr.size < 3:
      raise ValueError("Waypoint entry must contain at least 3 values for xyz: %r" % (wp_entry,))
    return arr[:3]

  def build_wp_stack_ls(self, wp_list, init_pose, waypoint_loop):
    # pdb.set_trace()
    # Stack waypoints for the given number of loops
    space = "      "
    stacked_wps = []
    wp_str = ""
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose),\n"
    for i in range(waypoint_loop):
      for wp in wp_list:
        stacked_wps.append(wp)
        wp_str += space+"(%s),\n" % wp.get("wp_name")
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose)\n"
    return stacked_wps, wp_str

  def mov_to_init_pose(self, manipulator, init_pose):
    # rospy.loginfo("[%s]:Moving to init pose: %s" % (script_name, str(init_pose)))
    print("[0497]:Moving to init pose..." )
    manipulator._left_arm.set_joint_position_speed(mov_speed)
    ja_robot = reorder_joint_angles(init_pose.get("joint_angles"),
                                    init_pose.get("jointangle_labels", jointangle_labels),
                                    manipulator._joint_names)

    manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, ja_robot)),
                                          timeout=20.0,
                                          threshold=accuracy)
    rospy.loginfo("[%s]:Reached init pose." % (script_name))
    return

  def mov_ee_stack(self, manipulator, stk_wps):
    # move end effector through stacked waypoints
    rospy.loginfo("[%s]:Moving end effector through stacked waypoints..." % (script_name))
    rospy.loginfo("[0526]:Moving end effector through stacked waypoints...")
    for wp in stk_wps:
      wp_ja = wp.get("joint_angles")
      manipulator._left_arm.set_joint_position_speed(mov_speed)
      ja_robot = reorder_joint_angles(wp_ja,
                                      wp.get("jointangle_labels", jointangle_labels),
                                      manipulator._joint_names)
      manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, ja_robot)),
                                            timeout=20.0,
                                            threshold=accuracy)
    rospy.loginfo("[%s]:Finished moving end effector through stacked waypoints." % (script_name))
    return

  def movee_stack_mspace(self, manipulator, stk_wps, dbgr):
    rospy.loginfo("[0262]: Moving through waypoint stack via mixed-space arm movement.")
    # move end effector through stacked waypoints
    print("\n\n")
    for wp in stk_wps:
      print("[1064]> %s Moving to waypoint: %s%s%s" % (GREEN, CYAN, wp.get("wp_name"), RESET))
      if wp.get("wp_name") in ("init_pose", "init"):
        wp_ja = wp.get("joint_angles")
        manipulator._left_arm.set_joint_position_speed(mov_speed)
        ja_robot = reorder_joint_angles(wp_ja,
                                        wp.get("jointangle_labels", jointangle_labels),
                                        manipulator._joint_names)
        manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, ja_robot)),
                                            timeout=20.0,
                                            threshold=accuracy)
      elif FULL_JSPACE_ENABLE:
        wp_ja = wp.get("joint_angles")
        manipulator._left_arm.set_joint_position_speed(mov_speed)
        ja_robot = reorder_joint_angles(wp_ja,
                                        wp.get("jointangle_labels", jointangle_labels),
                                        manipulator._joint_names)
        # manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, ja_robot)),
        #                                     timeout=20.0,
        #                                     threshold=accuracy)
        manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, wp_ja)),
                                            timeout=20.0,
                                            threshold=accuracy)
      else:
        # Use Jacobian-based velocity control toward the waypoint.
        # self.movee_jacobian_velocity_method(mov_speed, wp, manipulator, accuracy)
        # manipulator.mov_wp_jacobian(wp, dbgr) # deprecated: not working well
        # manipulator.mov_wp_ikservice(wp, dbgr)
        # manipulator.mov_wp_iks_segment(wp, dbgr)
        manipulator.mov_wp_jacobian(wp, dbgr)

    rospy.loginfo("[0271]:Finished moving end effector through stacked waypoints.")
    return

  def run_test(self):
    stk_wps, stk_wp_str = self.build_wp_stack_ls(self.wp_list, self.init_pose, self.waypoint_loop)
    # init arm and ros node
    rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, MOVER_NODE_NAME))
    rospy.init_node(MOVER_NODE_NAME, anonymous=True)
    # rospy.loginfo("[Parsed waypoints: \n%s" % (stk_wp_str))

    rospy.loginfo("[%s]: Node initialized successfully." % script_name)

    # move to init pose via joint angles
    manipulator = manipulation_manager()
    dbgr = debug_publisher()

    # print test info
    # rospy.loginfo("\n%stest info:%s" % (BLUE, RESET))
    print("\n%stest info:%s" % (BLUE, RESET))
    print("%s test_name: %s%s%s" % (GREEN, CYAN, self.test_name, RESET))
    print("%s test_dir: %s%s%s" % (GREEN, CYAN, self.test_dir, RESET))
    print("%s test_cfg_yaml_path: %s%s%s" % (GREEN, CYAN, self.test_cfg_yaml_path, RESET))
    print("%s testrun_loop: %s%d%s" % (GREEN, CYAN, self.testrun_loop, RESET))
    print("%s waypoint_loop: %s%d%s" % (GREEN, CYAN, self.waypoint_loop, RESET))
    print("%s wp_list: %s%s%s" % (GREEN, CYAN, [wp.get("wp_name") for wp in self.wp_list], RESET))
    print("%s stk_wp.len: %s%s%s" % (GREEN, CYAN, str(len(stk_wps)), RESET))
    print("%s   waypoints:\n%s%s%s" % (GREEN, CYAN,stk_wp_str, RESET))


    # # nbug
    # print("NBUG ======== ")
    # # print("[0963]> self.init_pose: %s" % str(self.init_pose))
    # print("[0964]> self.init_pose.get(xyz): %s" % str(self.init_pose.get("tcp_xyz")))
    # print("[0965]> self.init_pose.get(xyzw): %s" % str(self.init_pose.get("tcp_xyzw")))

    # # print("[0967]> self.wp1: %s" % str(self.wp1))
    # print("[0967]> self.wp1.get(name): %s" % str(self.wp1.get("wp_name")))
    # print("[0968]> self.wp1.get(xyz): %s" % str(self.wp1.get("tcp_xyz")))
    # print("[0969]> self.wp1.get(xyzw): %s" % str(self.wp1.get("tcp_xyzw")))

    # # print("[0971]> self.wp2: %s" % str(self.wp2))
    # print("[0968]> self.wp2.get(name): %s" % str(self.wp2.get("wp_name")))
    # print("[0968]> self.wp2.get(xyz): %s" % str(self.wp2.get("tcp_xyz")))
    # print("[0969]> self.wp2.get(xyzw): %s" % str(self.wp2.get("tcp_xyzw")))

    # print("NBUG ======== end \n")


    # prompt user to proceed with moving to init pose, press enter to continue, or ctrl-c to exit
    try:
      cli_input = input(
        GREEN +
        "[init_pose]> Press Enter to continue with moving to init pose, Ctrl+C to abort. Continue? (y/n)\n\n" +
        RESET
      )
      s = cli_input.strip().lower()
      if s == "" or s in ("y", "yes"): # Continue on empty input, y, yes
        pass  # continue with the rest of your code
      elif s in ("n", "no"): # Abort on n, no
        print("Exiting...")
        rospy.loginfo("User requested shutdown (n/no)")
        rospy.signal_shutdown("User chose not to continue")
        sys.exit(0)
      else: # Unknown input => exit
        print(RED + "[0786]> UNKNOWN INPUT. Exiting..." + RESET)
        rospy.loginfo("Unknown user input: %r" % cli_input)
        rospy.signal_shutdown("Unknown user input")
        sys.exit(0)
    except KeyboardInterrupt:
      rospy.loginfo("User requested shutdown (Ctrl+C)")
      rospy.signal_shutdown("Ctrl+C pressed by user")
      sys.exit(0)

    # str_in = input(GREEN+"[init_pose]> Press Enter to continue with moving to init pose or Ctrl+c to exit...\n\n"+RESET)
    #print(str_in)
    # mov to init pose
    self.mov_to_init_pose(manipulator, self.init_pose)
    for i in range(self.testrun_loop):
      print("%s=== Starting test run loop %s#%d/%d%s ===%s" % (
        GREEN, YELLOW, i + 1, self.testrun_loop, GREEN, RESET))

      self.run_dir = os.path.join(self.test_dir, "r%s" % str(i + 1).zfill(3))
      ensure_directory(self.run_dir)

      try:
        cli_input = input(
          GREEN +
          "[init_pose]> Press Enter to continue with moving to init pose, Ctrl+C to abort. Continue? (y/n)\n\n" +
          RESET)
        s = cli_input.strip().lower()
        if s == "" or s in ("y", "yes"): # Continue on empty input, y, yes
          pass  # continue with the rest of your code
        elif s in ("n", "no"): # Abort on n, no
          print("Exiting...")
          rospy.loginfo("User requested shutdown (n/no)")
          rospy.signal_shutdown("User chose not to continue")
          sys.exit(0)
        else: # Unknown input => exit
          print(RED + "[0786]> UNKNOWN INPUT. Exiting..." + RESET)
          rospy.loginfo("Unknown user input: %r" % cli_input)
          rospy.signal_shutdown("Unknown user input")
          sys.exit(0)
      except KeyboardInterrupt:
        rospy.loginfo("User requested shutdown (Ctrl+C)")
        rospy.signal_shutdown("Ctrl+C pressed by user")
        sys.exit(0)

      # print joint angle record command and ros bag record command with proper output path and filename

      print("ROS RQT Pose CMD: \n%s\n" %  ROS_RQT_TCP_POSE_PLOT_CMD)
      print("ROS RQT Orientation CMD: \n%s\n" %  ROS_RQT_TCP_ORIENTATION_PLOT_CMD)
      print("ROS RQT Joint Angles CMD: \n%s\n" %  ROS_RQT_JOINTANGLES_PLOT_CMD)

      traj_record_cmd = "rosrun baxter_examples joint_recorder.py -f %s" \
        % (os.path.join(self.run_dir, "jointangles_%s_r%s.csv" % (self.test_name, str(i + 1).zfill(3))))
      rosbag_record_cmd = "rosbag record -O %s %s" \
        % (os.path.join(self.run_dir, "%s_r%s.bag" % (self.test_name, str(i + 1).zfill(3))), ROSBAG_TOPICS)
      print("Joint trajectory record command:\n%s\n" % traj_record_cmd)
      print("ROS bag record command:\n%s\n" % rosbag_record_cmd)
      print("\n\n")


      try:
        cli_input = input(
          GREEN +
          "[init_pose]> Press Enter to continue with moving to init pose, Ctrl+C to abort. Continue? (y/n)\n\n" +
          RESET)
        s = cli_input.strip().lower()
        if s == "" or s in ("y", "yes"): # Continue on empty input, y, yes
          pass  # continue with the rest of your code
        elif s in ("n", "no"): # Abort on n, no
          print("Exiting...")
          rospy.loginfo("User requested shutdown (n/no)")
          rospy.signal_shutdown("User chose not to continue")
          sys.exit(0)
        else: # Unknown input => exit
          print(RED + "[0786]> UNKNOWN INPUT. Exiting..." + RESET)
          rospy.loginfo("Unknown user input: %r" % cli_input)
          rospy.signal_shutdown("Unknown user input")
          sys.exit(0)
      except KeyboardInterrupt:
        rospy.loginfo("User requested shutdown (Ctrl+C)")
        rospy.signal_shutdown("Ctrl+C pressed by user")
        sys.exit(0)

      self.movee_stack_mspace(manipulator, stk_wps, dbgr)

      print("%s=== Completed test run loop #%d/%d ===\n%s" % (
        GREEN, i + 1, self.testrun_loop, RESET))
      rospy.sleep(self.post_mv_stk_sleep_secs)
    print("=== Completed all %d test run loops ===" % self.testrun_loop)
    print("Test completed: %s" % self.test_name)
    print("Test complete. Exiting...")
    # pdb.set_trace()
    # manipulator.clean_shutdown()
    rospy.on_shutdown(manipulator.clean_shutdown)
    rospy.loginfo("End of test: %s" % self.test_name)
    rospy.loginfo("[%s]:Shutting down node." % (script_name))
    return

  def write_log(self):

    return


# helpers

def add_color_to_traj(tcp_traj):
  # Add color coding to trajectory points based on distance
  colored_traj = []
  num_points = len(tcp_traj)
  for i, point in enumerate(tcp_traj):
    # Compute color based on position in trajectory
    ratio = i / (num_points - 1) if num_points > 1 else 0
    r = int(255 * (1 - ratio))  # Red decreases
    g = int(255 * ratio)        # Green increases
    b = 0                        # Blue is constant
    colored_traj.append((point[0], point[1], point[2], r, g, b))
  return np.array(colored_traj)


def plot3d_tcp_traj(tcp_traj):

  import matplotlib.pyplot as plt
  from mpl_toolkits.mplot3d import Axes3D

  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')

  xs = [p[0] for p in tcp_traj]
  ys = [p[1] for p in tcp_traj]
  zs = [p[2] for p in tcp_traj]

  ax.plot(xs, ys, zs, marker='o')
  ax.set_xlabel('X (m)')
  ax.set_ylabel('Y (m)')
  ax.set_zlabel('Z (m)')
  ax.set_title('TCP Trajectory')

  plt.show()

  return

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
  # input:
  parser = argparse.ArgumentParser(description=DESCRIPTION)
  parser.add_argument("--testsession_dir", default=SESSION_DIR, \
    help="Test session directory (e.g., /home/smerx/bags/dataset_session_001/")
  parser.add_argument("--test_name", default=TEST_NAME, \
    help="Specific test name to run, e.g., test_001. If not provided, exit.")
  args = parser.parse_args()
  if args.testsession_dir is None:
    print("[ln:0126]> Error: --testsession_dir argument is required.\n")
    sys.exit(1)
  if args.test_name is None:
    print("[ln:0129]> Error: --test_name argument is required.\n")
    sys.exit(1)


  # init
  test_cfg = Test_Config(args.testsession_dir, args.test_name)

  # run test
  test_cfg.run_test()
  test_cfg.write_log()

  # done
  print("[ln:0130]> Ran test %s in session %s.\n" % (args.test_name, args.testsession_dir))
  # pdb.set_trace()

if __name__ == "__main__":
  main()
  print("[ln:0137]> End of main().\n")

# EOF
