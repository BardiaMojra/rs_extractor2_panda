#!/usr/bin/env python
"""
Baxter waypoint runner with DLS (MoveIt compute_ik) IK or IKBiRRT motion planning
and repeatable playback.

Usage:
  rosrun rs_extractor2 mov_ee_wps_v015_mspace.py dir test_name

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

from std_msgs.msg import (
    UInt16,
)
# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """ """

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
SESSION_DIR = "/home/smerx/bags/dataset_session_002/"
TEST_NAME = "test_001"
FULL_JSPACE_ENABLE = False


# rosbag record /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw -O bags/test_001_fc-bc_r002.bag
ROSBAG_TOPICS = " /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw "
ROSBAG_NAME = TEST_NAME + ".bag"
ROSBAG_PATH = os.path.join(SESSION_DIR, TEST_NAME, ROSBAG_NAME)
ROSBAG_CMD = "rosbag record " + ROSBAG_TOPICS + " -O " + ROSBAG_PATH




limb = "left" # right or left
mov_speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)


# TESTSET_DIR = None
# TEST_NAME = None

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

jointangle_labels = [
    'left_e0',
    'left_e1',
    'left_s0',
    'left_s1',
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

class debug_publisher(object):
  def __init__(self):
    # '/debug/x_err_mag/data/'
    # '/debug/q_err_mag/data/'
    # rqt_plot /debug/x_err_mag/data /debug/q_err_mag/data

    # Namespace is optional; use "~" (private) params if desired.
    self.pub_x_err   = rospy.Publisher('/debug/x_err_mag', Float64, queue_size=10)
    self.pub_q_err   = rospy.Publisher('/debug/q_err_mag',   Float64, queue_size=10)
    # self.pub_meas  = rospy.Publisher('/debug/meas',  Float64, queue_size=10)

    # self.pub_pos  = rospy.Publisher('/debug/pos_xyz',    Float64MultiArray, queue_size=10)
    # self.pub_quat = rospy.Publisher('/debug/quat_xyzw',  Float64MultiArray, queue_size=10)
    # self.pub_rpy  = rospy.Publisher('/debug/rpy',        Float64MultiArray, queue_size=10)

    # rqt_plot  /debug/cur_pos_xyz/data[0]/ /debug/cur_pos_xyz/data[1] /debug/cur_pos_xyz/data[2]
    #           /debug/tar_pos_xyz/data[0] /debug/tar_pos_xyz/data[1] /debug/tar_pos_xyz/data[2]
    #           /debug/xyz_err/data[0] /debug/xyz_err/data[1] /debug/xyz_err/data[2]
    # Array topic: pose = [x, y, z]
    self.pub_cur_pos_xyz  = rospy.Publisher('/debug/cur_pos_xyz', Float64MultiArray, queue_size=10)
    self.pub_tar_pos_xyz  = rospy.Publisher('/debug/tar_pos_xyz', Float64MultiArray, queue_size=10)
    self.pub_xyz_err      = rospy.Publisher('/debug/xyz_err', Float64MultiArray, queue_size=10)
    # if USE_RPY:
      # rqt_plot  /debug/cur_ori_rpy/data[0]/ /debug/cur_ori_rpy/data[1] /debug/cur_ori_rpy/data[2]
      #           /debug/tar_ori_rpy/data[0] /debug/tar_ori_rpy/data[1] /debug/tar_ori_rpy/data[2]
      #           /debug/rpy_err/data[0] /debug/rpy_err/data[1] /debug/rpy_err/data[2]
    self.pub_cur_ori_rpy  = rospy.Publisher('/debug/cur_ori_rpy', Float64MultiArray, queue_size=10)
    self.pub_tar_ori_rpy  = rospy.Publisher('/debug/tar_ori_rpy', Float64MultiArray, queue_size=10)
    self.pub_rpy_err      = rospy.Publisher('/debug/rpy_err', Float64MultiArray, queue_size=10)
    # else:
      # rqt_plot  /debug/cur_ori_xyzw/data[0]/ /debug/cur_ori_xyzw/data[1] /debug/cur_ori_xyzw/data[2]
      #           /debug/tar_ori_xyzw/data[0] /debug/tar_ori_xyzw/data[1] /debug/tar_ori_xyzw/data[2]
      #           /debug/xyzw_err/data[0] /debug/xyzw_err/data[1] /debug/xyzw_err/data[2]
    self.pub_cur_ori_xyzw = rospy.Publisher('/debug/cur_ori_xyzw', Float64MultiArray, queue_size=10)
    self.pub_tar_ori_xyzw = rospy.Publisher('/debug/tar_ori_xyzw', Float64MultiArray, queue_size=10)
    self.pub_xyzw_err     = rospy.Publisher('/debug/xyzw_err', Float64MultiArray, queue_size=10)


    self.rate_hz = rospy.get_param('~rate_hz', 50.0)
    self.rate = rospy.Rate(self.rate_hz)
    # (Optional) pre-build layout metadata once

    # Pre-build layouts once
    # self.layout_pos  = self.make_layout("xyz", 3)
    # self.layout_quat = self.make_layout("xyzw", 4)
    # self.layout_rpy  = self.make_layout("rpy", 3)

    self.layout_cur_tcp_xyz  = self.make_layout("xyz", 3)
    self.layout_tar_tcp_xyz  = self.make_layout("xyz", 3)
    self.layout_err_tcp_xyz      = self.make_layout("xyz", 3)

    # if USE_RPY:
    self.layout_cur_tcp_rpy  = self.make_layout("rpy", 3)
    self.layout_tar_tcp_rpy  = self.make_layout("rpy", 3)
    self.layout_err_tcp_rpy  = self.make_layout("rpy", 3)
    # else:
    # Use quaternions (x,y,z,w) for rotation debug topics
    self.layout_cur_tcp_xyzw = self.make_layout("quat", 4)
    self.layout_tar_tcp_xyzw = self.make_layout("quat", 4)
    self.layout_err_tcp_xyzw = self.make_layout("quat", 4)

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
    msg.data = [float(v) for v in data_list]
    pub.publish(msg)


  def publish_nbg(self, x_err_mag, q_err_mag,
                        cur_pos_xyz, tar_pos_xyz, xyz_err,
                        cur_ori_xyzw, tar_ori_xyzw, xyzw_err,
                        cur_ori_rpy, tar_ori_rpy, rpy_err):
    # publish floats
    self.pub_x_err.publish(Float64(x_err_mag))
    self.pub_q_err.publish(Float64(q_err_mag))
    self.pub_array(self.pub_cur_pos_xyz, self.layout_cur_tcp_xyz, cur_pos_xyz)
    self.pub_array(self.pub_tar_pos_xyz, self.layout_tar_tcp_xyz, tar_pos_xyz)
    self.pub_array(self.pub_xyz_err, self.layout_err_tcp_xyz, xyz_err)
    # if USE_RPY:
    self.pub_array(self.pub_cur_ori_rpy, self.layout_cur_tcp_rpy, cur_ori_rpy)
    self.pub_array(self.pub_tar_ori_rpy, self.layout_tar_tcp_rpy, tar_ori_rpy)
    self.pub_array(self.pub_rpy_err, self.layout_err_tcp_rpy, rpy_err)
    # else:
    self.pub_array(self.pub_cur_ori_xyzw, self.layout_cur_tcp_xyzw, cur_ori_xyzw)
    self.pub_array(self.pub_tar_ori_xyzw, self.layout_tar_tcp_xyzw, tar_ori_xyzw)
    self.pub_array(self.pub_xyzw_err, self.layout_err_tcp_xyzw, xyzw_err)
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
    self.wp_xyzxyzwja6d = tcp_xyz + tcp_xyzw + joint_angles

    print("Created waypoint_obj: %s" % self.wp_name)
    print("  wp.wp_xyzxyzwja6d: %s" % str(self.wp_xyzxyzwja6d))
    # pdb.set_trace()

# ----------------------------------------------------- waypoint manager class
class waypoint_manipulation_manager(object): # waypoint manager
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

    # Jacobian helper for velocity control.
    self.bax_kdl = baxter_pykdl.baxter_kinematics(self._arm)

    # -----------------------------  Create Navigator I/O
    self._navigator_io = baxter_interface.Navigator(self._arm)

    # --------------------  create IK service client node
    # rospy.init_node("rsdk_ik_service_client")
    # self.ik_nodespace = "ExternalTools/" + limb \
    #                     + "/PositionKinematicsNode/IKService"
    # self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    # self.ikreq = SolvePositionIKRequest()

    self._pub_rate = rospy.Publisher('robot/joint_state_publish_rate',
                                      UInt16, queue_size=10)
    self.control_rate = 100  # Hz
    self.KP = -.1
    self.KO = -.05
    self.dist_tol = .05 # 5 cm
    self.dist_step = 0.01 # 1 cm
    self.rot_tol = 0.10 # ~6 degrees
    self._pub_rate.publish(self.control_rate)

    # end of init()

  def mov_wp_jacobian(self, wp, dbgr):
    tar_xyzxyzw = np.hstack((np.array(wp.get("tcp_xyz")), np.array(wp.get("tcp_xyzw"))))
    # x_err_tol = 0.01
    # pdb.set_trace()
    cur_pose = self._left_arm.endpoint_pose()
    cur_xyzxyzw = np.hstack((np.array(cur_pose["position"]), np.array(cur_pose["orientation"])))
    j_angles = self._left_arm.joint_angles()
    # q = np.array(j_angles.values())
    err_mag = np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)
    while not rospy.is_shutdown() and not err_mag < self.dist_tol:
      self._pub_rate.publish(self.control_rate)
      # elapsed = rospy.Time.now() - start
      cur_pose = self._left_arm.endpoint_pose()
      cur_xyzxyzw = np.hstack((np.array(cur_pose["position"]), np.array(cur_pose["orientation"])))
      x_dot = ((tar_xyzxyzw - cur_xyzxyzw)/np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)) * self.dist_step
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
      cur_pose = self._left_arm.endpoint_pose()
      cur_xyzxyzw = np.hstack((np.array(cur_pose["position"]), np.array(cur_pose["orientation"])))
      err_mag = np.linalg.norm(tar_xyzxyzw - cur_xyzxyzw)

      print("x_err: ", err_mag)
      print("x_des: ", tar_xyzxyzw)
      print("x: ", cur_xyzxyzw)
    # pdb.set_trace()
      dbgr.publish_nbg(
                        err_mag,
                        tar_xyzxyzw,
                        cur_xyzxyzw
      )

    return

  def make_jvel_cmd(self, q_dot):
    joint_names = self._left_arm.joint_names()
    # pdb.set_trace()
    cmd = dict([(joint, q_dot[i]) for i, joint in enumerate(joint_names)])
    # pdb.set_trace()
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


  # def clean_shutdown(self):
    # print("\nExiting example...")
    # if not self._init_state:
    #   print("Disabling robot...")
    #   self._rs.disable()
    # return True

# ----------------------------------------------------- test config class
class Test_Config:
  def __init__(self, session_dir, test_name):
    if not os.path.isdir(session_dir):
      sys.stderr.write("[ln:0067]>Test session directory not found: %s\n" % session_dir)
      sys.exit(1)
    self.session_dir = session_dir
    self.session_name = os.path.basename(os.path.normpath(session_dir))
    # init terminal print
    print("[ln:0072]>Loading test session from: %s" % session_dir)
    print("[ln:0073]>Session name: %s" % self.session_name)
    self.test_name = test_name
    self.test_dir = os.path.join(self.session_dir, self.test_name)
    if not os.path.isdir(self.test_dir):
      sys.stderr.write("[ln:0080]>Test directory not found: %s\n" % self.test_dir)
      sys.exit(1)
    print("[ln:0083]>Loaded test: %s" % self.test_name)
    self.test_cfg_yaml_path = os.path.join(self.test_dir, self.test_name + "_config.yaml")
    self.test_cfg = self.load_yaml_obj(self.test_cfg_yaml_path)

    # -- load defaults
    self.traj_increment_m = 0.05 # 5 cm
    self.post_mv_stk_sleep_secs = 2.0 # seconds

    print("[ln:0090]>Loaded test config from: %s" % self.test_cfg_yaml_path)
    # pdb.set_trace()

  def load_yaml_obj(self, yaml_path):
    with open(yaml_path, 'r') as yaml_file:
      test_obj = yaml.safe_load(yaml_file)
    self.init_pose = test_obj['init_pose']
    self.testrun_loop = test_obj['testrun_loop']
    self.test_name = test_obj['test_name']
    self.wp_pair = test_obj['wp_pair']
    self.wp1 = test_obj['wp1']
    self.wp2 = test_obj['wp2']
    self.waypoint_loop = test_obj['waypoint_loop']
    return test_obj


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

  def build_wp_stack_ls(self, wp1, wp2, init_pose, waypoint_loop):

    # pdb.set_trace()
    # Stack waypoints for the given number of loops
    space = "                                              "
    stacked_wps = []
    wp_str = ""
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose),\n"
    for i in range(waypoint_loop):
      stacked_wps.append(wp1)
      wp_str += space+"(%s),\n" % wp1.get("wp_name")
      stacked_wps.append(wp2)
      wp_str += space+"(%s),\n" % wp2.get("wp_name")
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose)\n"
    return stacked_wps, wp_str

  def mov_to_init_pose(self, manipulator, init_pose):
    # rospy.loginfo("[%s]:Moving to init pose: %s" % (script_name, str(init_pose)))
    print("[0497]:Moving to init pose..." )
    manipulator._left_arm.set_joint_position_speed(mov_speed)
    manipulator._left_arm.move_to_joint_positions(dict(zip(jointangle_labels, init_pose.get("joint_angles"))), timeout=20.0,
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
      manipulator._left_arm.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
    rospy.loginfo("[%s]:Finished moving end effector through stacked waypoints." % (script_name))
    return

  def movee_stack_mspace(self, manipulator, stk_wps, dbgr):
    rospy.loginfo("[0262]: Moving through waypoint stack via mixed-space arm movement.")
    # move end effector through stacked waypoints
    for wp in stk_wps:

      if wp.get("wp_name") in ("init_pose", "init"):
        wp_ja = wp.get("joint_angles")
        manipulator._left_arm.set_joint_position_speed(mov_speed)
        manipulator._left_arm.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
      elif FULL_JSPACE_ENABLE:
        wp_ja = wp.get("joint_angles")
        manipulator._left_arm.set_joint_position_speed(mov_speed)
        manipulator._left_arm.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
      else:
        # Use Jacobian-based velocity control toward the waypoint.
        # self.movee_jacobian_velocity_method(mov_speed, wp, manipulator, accuracy)
        # manipulator.mov_jvel_gem(wp)
        manipulator.mov_wp_jacobian(wp, dbgr)


    rospy.loginfo("[0271]:Finished moving end effector through stacked waypoints.")
    return



  ## ---------

  # def movee_jacobian_velocity_method(self, mov_speed, wp, manipulator, accuracy):
  #   """Drive the end-effector to the waypoint using Jacobian-based velocity control."""
  #   def _get(entry, key, default=None):
  #     if isinstance(entry, dict):
  #       return entry.get(key, default)
  #     return getattr(entry, key, default)

  #   def _quat_inv(q):
  #     x, y, z, w = q
  #     norm = x*x + y*y + z*z + w*w
  #     if norm == 0:
  #       return [0.0, 0.0, 0.0, 1.0]
  #     return [-x / norm, -y / norm, -z / norm, w / norm]

  #   def _quat_mul(a, b):
  #     ax, ay, az, aw = a
  #     bx, by, bz, bw = b
  #     return [
  #         aw*bx + ax*bw + ay*bz - az*by,
  #         aw*by - ax*bz + ay*bw + az*bx,
  #         aw*bz + ax*by - ay*bx + az*bw,
  #         aw*bw - ax*bx - ay*by - az*bz,
  #     ]

  #   def _quat_norm(q):
  #     q = np.asarray(q, dtype=float)
  #     n = np.linalg.norm(q)
  #     if n == 0:
  #       return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
  #     return (q / n).astype(float)

  #   target_xyz = np.asarray(_get(wp, "tcp_xyz", _get(wp, "xyz", [])), dtype=float)
  #   if target_xyz.size < 3:
  #     rospy.logwarn("[jac_vel] waypoint missing tcp_xyz; skipping move.")
  #     return
  #   target_xyzw = np.asarray(_get(wp, "tcp_xyzw", [0.0, 0.0, 0.0, 0.0]), dtype=float)
  #   if target_xyzw.size < 4:
  #     target_xyzw = np.pad(target_xyzw, (0, 4 - target_xyzw.size), "constant")

  #   # Use Jacobian-based velocity control toward the waypoint (focus on XYZ).
  #   joint_names = list(getattr(manipulator.bax_kdl, "_joint_names",
  #                              wp.get("jointangle_labels")))
  #   rate = rospy.Rate(200)
  #   gain = float(mov_speed)
  #   pos_tol = max(float(accuracy), 0.005)
  #   max_secs = 8.0

  #   def _speed_scale(err_norm):
  #     return np.clip(err_norm / 0.10, 0.15, 1.0)  # 10 cm band to full speed

  #   start = rospy.Time.now()
  #   while not rospy.is_shutdown():
  #     cur_pose = manipulator._left_arm.endpoint_pose()
  #     cur_xyz = np.array([
  #         cur_pose["position"].x,
  #         cur_pose["position"].y,
  #         cur_pose["position"].z
  #     ], dtype=float)

  #     pos_err = target_xyz[:3] - cur_xyz
  #     err_norm = np.linalg.norm(pos_err)
  #     if err_norm < pos_tol:
  #       break

  #     speed_scale = _speed_scale(err_norm)
  #     k_pos = gain * speed_scale
  #     # Linear part of Jacobian only (3x7) to steer along position error.
  #     jac_full = np.asarray(
  #         manipulator.bax_kdl.jacobian(manipulator._left_arm.joint_angles()),
  #         dtype=float)
  #     j_lin = jac_full[0:3, :]
  #     j_lin_pinv = np.linalg.pinv(j_lin)
  #     v = k_pos * pos_err.reshape((3, 1))
  #     q_dot_vec = np.dot(j_lin_pinv, v)
  #     q_dot = np.asarray(q_dot_vec, dtype=float).reshape(-1)
  #     if q_dot.size < len(joint_names):
  #       rospy.logwarn("[jac_vel] q_dot size %d < joint_names %d; aborting this waypoint.",
  #                     q_dot.size, len(joint_names))
  #       break
  #     q_dot = np.clip(q_dot, -0.8, 0.8)
  #     cmd = dict((joint, q_dot[i]) for i, joint in enumerate(joint_names))
  #     manipulator._left_arm.set_joint_velocities(cmd)
  #     if (rospy.Time.now() - start).to_sec() > max_secs:
  #       rospy.logwarn("[jac_vel] Timeout while approaching waypoint (err=%.3f m)", err_norm)
  #       break
  #     rate.sleep()

  #   manipulator._left_arm.set_joint_velocities(dict((jn, 0.0) for jn in joint_names))

  #   return

  ## ---------

  def run_test(self):
    stk_wps, stk_wp_str = self.build_wp_stack_ls(self.wp1, self.wp2, self.init_pose, self.waypoint_loop)
    # init arm and ros node
    rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
    rospy.init_node(node_name, anonymous=True)
    # rospy.loginfo("[Parsed waypoints: \n%s" % (stk_wp_str))

    rospy.loginfo("[%s]: Node initialized successfully." % script_name)

    # move to init pose via joint angles
    manipulator = waypoint_manipulation_manager()
    manipulator.set_neutral()
    dbgr = debug_publisher()
    # print test info
    rospy.loginfo("test info:" )
    rospy.loginfo("  test_name: %s" % self.test_name)
    rospy.loginfo("  testrun_loop: %d" % self.testrun_loop)
    rospy.loginfo("  waypoint_loop: %d" % self.waypoint_loop)
    rospy.loginfo("  wp_pair: %s" % self.wp_pair)
    rospy.loginfo("  stk_wp.len: %s" % (str(len(stk_wps))))
    rospy.loginfo("%s    waypoints:\n%s%s%s" % (GREEN, CYAN,stk_wp_str, RESET))

    # prompt user to proceed with moving to init pose, press enter to continue, or ctrl-c to exit


    try:
      input(
          GREEN +
          "[init_pose]> Press Enter to continue with moving to init pose or Ctrl+C to exit...\n\n" +
          RESET
      )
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
      try:
        # prompt user to proceed with test run, press enter to continue, or ctrl-c to exit
        input("%s[%stest_run %2d:%2d%s]> Press Enter to continue with test run loop... \n\n%s" % (
          GREEN, YELLOW, i + 1, self.testrun_loop, GREEN, RESET))
      except KeyboardInterrupt:
        rospy.loginfo("User requested shutdown (Ctrl+C)")
        rospy.signal_shutdown("Ctrl+C pressed by user")
        sys.exit(0)

      # print joint angle record command and ros bag record command with proper output path and filename
      traj_record_cmd = "rosrun baxter_tools joint_trajectory_recorder.py --lim b %s --output %s" % (limb, os.path.join(self.test_dir, "%s_%s_traj_record.csv" % (self.test_name, limb)))
      rosbag_record_cmd = "rosbag record -O %s /robot/joint_states /robot/limb/%s/joint_command" % (os.path.join(self.test_dir, "%s_%s.bag" % (self.test_name, limb)), limb)
      print("Joint trajectory record command:\n%s\n" % traj_record_cmd)
      print("ROS bag record command:\n%s\n" % rosbag_record_cmd)
      # input(GREEN+"[0608]>Press Enter to continue with test run or press ctrl+c to exit...\n\n"+RESET)
      try:
        input(
            GREEN +
            "[0362]> Press Enter to continue with moving to init pose or Ctrl+C to exit...\n\n" +
            RESET
        )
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
    manipulator.clean_shutdown()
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
