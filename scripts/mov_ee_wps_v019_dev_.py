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
from std_msgs.msg import Float64, Float64MultiArray, MultiArrayDimension
from baxter_core_msgs.srv import (
    SolvePositionIK,
    SolvePositionIKRequest,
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

    # Array topic: pose = [x, y, z]
    self.pub_cur_pos_xyz  = rospy.Publisher('/debug/cur_pos_xyz', Float64MultiArray, queue_size=10)
    self.pub_tar_pos_xyz  = rospy.Publisher('/debug/tar_pos_xyz', Float64MultiArray, queue_size=10)
    self.pub_cur_ori_xyzw = rospy.Publisher('/debug/cur_ori_xyzw', Float64MultiArray, queue_size=10)
    self.pub_tar_ori_xyzw = rospy.Publisher('/debug/tar_ori_xyzw', Float64MultiArray, queue_size=10)
    self.pub_cur_ori_rpy  = rospy.Publisher('/debug/cur_ori_rpy', Float64MultiArray, queue_size=10)
    self.pub_tar_ori_rpy  = rospy.Publisher('/debug/tar_ori_rpy', Float64MultiArray, queue_size=10)


    self.rate_hz = rospy.get_param('~rate_hz', 50.0)
    self.rate = rospy.Rate(self.rate_hz)
    # (Optional) pre-build layout metadata once
    self.pose_layout = []
    dim = MultiArrayDimension()
    dim.label = "xyz"
    dim.size = 3
    dim.stride = 3
    self.pose_layout.append(dim)

  def build_arr_msg(self, data):
    # Publish array
    msg = Float64MultiArray()
    msg.layout.dim = self.pose_layout  # optional but nice
    msg.layout.data_offset = 0
    msg.data = [float(pose_xyz[0]), float(pose_xyz[1]), float(pose_xyz[2])]
    # self.pub_pose_xyz.publish(msg)
    return msg


  def publish_nbg(self, x_err_mag, q_err_mag,
                        cur_pos_xyz, cur_ori_xyzw,
                        # tar_pos_xyz, tar_ori_xyzw,
                        cur_ori_rpy, tar_ori_rpy):
    self.pub_x_err.publish(Float64(x_err_mag))
    self.pub_q_err.publish(Float64(q_err_mag))
    self.pub_cur_pos_xyz.publish(Float64MultiArray(data=cur_pos_xyz))
    self.pub_cur_ori_xyzw.publish(Float64MultiArray(data=cur_pos_))
    self.pub_tar_pos_xyz.publish(Float64MultiArray(data=cur_pos_))
    self.pub_tar_ori_xyzw.publish(Float64MultiArray(data=cur_pos_))
    self.pub_cur_ori_rpy.publish(Float64MultiArray(data=cur_pos_))
    self.pub_tar_ori_rpy.publish(Float64MultiArray(data=cur_pos_))

    return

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
    # print("  wp.wp_xyzxyzwja6d: %s" % str(self.wp_xyzxyzwja6d))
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
    self._limb = baxter_interface.Limb(self._arm)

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
    self.ik_nodespace = "ExternalTools/" + limb \
                        + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

    self.KP = -.1
    self.KO = -.05
    self.dist_tol = .05 # 5 cm
    self.rot_tol = 0.10 # ~6 degrees




  def mov_jvel_gem(self, wp, dbgr):

    rate = rospy.Rate(100)
    joint_names = list(getattr(self.bax_kdl, "_joint_names", self._limb.joint_names()))
    # rospy.loginfo("Starting Waypoint Mission...")
    rospy.loginfo("[mspace mover]> move to waypoint: %s" % wp.get("wp_name"))

    reached = False
    while not rospy.is_shutdown() and not reached:
      # Get command and status
      q_dot, reached = self.get_velocity_command(wp.get("tcp_xyz"), wp.get("tcp_xyzw"), dbgr)

      if reached:
        rospy.loginfo("Waypoint reached! $", wp.get("wp_name") )

        break

      print("joint names(rob): %s" % str(joint_names))
      print("joint names(wp): %s" % str(wp.get("jointangle_labels")))
      # print("q_dot: %s" % str(q_dot))
      # Flatten to a 1-D float list and publish in the robot's joint order.
      q_dot_flat = np.asarray(q_dot, dtype=float).reshape(-1)
      if q_dot_flat.size != len(joint_names):
        rospy.logwarn("q_dot size %d does not match joint_names %d; skipping velocity command",
                      q_dot_flat.size, len(joint_names))
        break
      cmd = dict(zip(joint_names, q_dot_flat))
      self._limb.set_joint_velocities(cmd)
      print("\n\n ")
      rate.sleep()

    # Stop residual motion.
    self._limb.set_joint_velocities(dict((jn, 0.0) for jn in joint_names))
    return

  def get_velocity_command(self, x_tar, q_tar, dbgr):

    """Calculates q_dot based on a specific target."""
    cur_pose = self._limb.endpoint_pose()

    # Current Position & Orientation
    x_cur = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
    q_cur = Rotation.Quaternion(cur_pose['orientation'].x,
                                cur_pose['orientation'].y,
                                cur_pose['orientation'].z,
                                cur_pose['orientation'].w)

    print("x_cur: %s" % str(x_cur))
    print("x_tar: %s" % str(x_tar))
    print("x_err: %s" % str(x_cur - x_tar))
    print("x_dis (m): %s" % str(np.linalg.norm(x_cur - x_tar)))

    print("q_cur: %s" % str(q_cur))
    print("q_tar: %s" % str(q_tar))


    # 1. Linear Error & Velocity
    pos_err = np.array(x_tar) - x_cur
    print("pos_err: %s" % str(pos_err))
    print("np.linalg.norm(pos_err): %s" % str(np.linalg.norm(pos_err)))

    dist = .1 # 10 cm
    # pos_err = pos_err / np.linalg.norm(pos_err) * dist
    # pos_dir = np.array([ 1.0, 0.0, 0.0]) # +x
    # pos_dir = np.array([-1.0, 0.0, 0.0]) # -x
    # pos_dir = np.array([ 0.0, 1.0, 0.0]) # +y
    # pos_dir = np.array([ 0.0,-1.0, 0.0]) # -y
    # pos_dir = np.array([ 0.0, 0.0, 1.0]) # +z
    # pos_dir = np.array([ 0.0, 0.0,-1.0]) # -z
    # print("pos_dir: %s" % str(pos_dir))
    # pos_err = pos_dir * dist

    print("pos_err: %s" % str(pos_err))
    v_lin = self.KP * pos_err

    # 2. Angular Error & Velocity
    q_tar_rot = Rotation.Quaternion(*q_tar)
    rpy_cur = np.array(q_cur.GetRPY())
    rpy_tar = np.array(q_tar_rot.GetRPY())
    rpy_err = rpy_tar - rpy_cur
    rpy_err = (rpy_err + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
    v_ang = self.KO * rpy_err
    rpy_err_mag = np.linalg.norm(rpy_err)
    pos_err_mag = np.linalg.norm(pos_err)

    print("rpy_cur: %s" % str(rpy_cur))
    print("rpy_tar: %s" % str(rpy_tar))
    print("rpy_err: %s" % str(rpy_err))

    # 3. Check if target is reached
    reached = np.linalg.norm(pos_err) < self.dist_tol and np.linalg.norm(rpy_err) < self.rot_tol

    # 4. Jacobian Math
    V = np.array([v_lin[0], v_lin[1], v_lin[2], v_ang[0], v_ang[1], v_ang[2]])
    J = self.bax_kdl.jacobian(self._limb.joint_angles())
    q_dot = np.dot(np.linalg.pinv(J), V)
    q_dot = np.clip(q_dot, -0.8, 0.8)
    print("q_dot: %s" % str(q_dot))
    print("reached: %s" % str(reached))


    dbgr.publish_nbg(pos_err_mag, rpy_err_mag)
    # pdb.set_trace()
    return q_dot, reached






  # def exec_wp(self, waypoint):
  #   hdr = Header(stamp=rospy.Time.now(), frame_id='base')
  #   print("[0171]> exec_wp: %s" % waypoint.get("wp_name"))
  #   xyz = waypoint.get("tcp_xyz", [0.0, 0.0, 0.0])
  #   xyzw = waypoint.get("tcp_xyzw", [0.0, 0.0, 0.0, 1.0])
  #   pose_stamped = PoseStamped(
  #       header=hdr,
  #       pose=Pose(
  #           position=Point(x=xyz[0], y=xyz[1], z=xyz[2]),
  #           orientation=Quaternion(x=xyzw[0], y=xyzw[1], z=xyzw[2], w=xyzw[3])
  #       )
  #   )
  #   self.ikreq.pose_stamp = [pose_stamped]

  #   try:
  #       rospy.wait_for_service(self.ik_nodespace, 5.0)
  #       resp = self.iksvc(self.ikreq)
  #       IK_solValid = resp.isValid
  #       if not IK_solValid:
  #           print("INVALID POSE - No valid IK solution")
  #           return False

  #       limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
  #       self._limb.set_joint_position_speed(self._speed)
  #       self._limb.move_to_joint_positions(limb_joints, timeout=20.0, threshold=self._accuracy)
  #       return True

  #   except (rospy.ServiceException, rospy.ROSException) as e:
  #       print("Service call failed: %s" % e)
  #       return False


  # def exec_wp(self, waypoint):
  #   """ Computes inverse kinematics for a given 6D pose """
  #   print("[0204]> exec_wp: %s" % waypoint.get("wp_name"))
  #   print("tcp_xyz: %s" % str(waypoint.get("tcp_xyz")))
  #   print("tcp_xyzw: %s" % str(waypoint.get("tcp_xyzw")))
  #   pdb.set_trace()

  #   # create the ROS msg
  #   hdr = Header(stamp=rospy.Time.now(), frame_id='base')
  #   poses = {
  #     'left': PoseStamped(
  #       header=hdr,
  #       pose=Pose(
  #         position=Point(
  #           x = waypoint.get("tcp_xyz")[0],
  #           y = waypoint.get("tcp_xyz")[1],
  #           z = waypoint.get("tcp_xyz")[2],
  #         ),
  #         orientation=Quaternion(
  #           x = waypoint.get("tcp_xyzw")[0],
  #           y = waypoint.get("tcp_xyzw")[1],
  #           z = waypoint.get("tcp_xyzw")[2],
  #           w = waypoint.get("tcp_xyzw")[3],
  #         ),
  #       ),
  #     ),
  #   }

  #   print("ee pose: %s" % str(poses['left'].pose.position) )

  #   # ---------------------------- move end-effector
  #   # Prepare IK request with current joint seed.
  #   self.ikreq.pose_stamp = [poses[limb]]
  #   try:
  #     cur_angles = self._limb.joint_angles()
  #     seed = JointState()
  #     seed.name = list(cur_angles.keys())
  #     seed.position = [cur_angles[n] for n in seed.name]
  #     self.ikreq.seed_mode = self.ikreq.SEED_CURRENT
  #     self.ikreq.seed_angles = [seed]
  #   except Exception as ex:
  #     rospy.logwarn("Failed to build IK seed: %s", ex)
  #   try:
  #     rospy.wait_for_service(self.ik_nodespace, 5.0)
  #     resp = self.iksvc(self.ikreq)
  #     # print("try:")
  #     # print(" IK resp: %s" % str(resp))
  #     IK_jointangles_names = resp.joints[0].name
  #     # pdb.set_trace()
  #     IK_jointangles = resp.joints[0].position
  #     IK_solValid = resp.isValid
  #     # print("IK solution: joint names: %s" % str(IK_jointangles_names))
  #     # print("IK solution: joint angles: %s" % str(IK_jointangles))
  #     # print("IK solution: valid: %s" % str(IK_solValid))
  #     # print("\n\nMove to: joint angles: %s" % str(IK_jointangles))
  #     # Set joint position speed ratio for execution
  #     self._limb.set_joint_position_speed(self._speed)
  #     limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
  #     self._limb.move_to_joint_positions(limb_joints, timeout=20.0,
  #                                           threshold=self._accuracy)
  #     print("MOVED???\n\n\n")
  #     self._wait_for_position(np.asarray(waypoint.get("tcp_xyz"), dtype=float),
  #                             pos_tol=0.01,
  #                             timeout=5.0)
  #     return True

  #   except (rospy.ServiceException, rospy.ROSException), e: # type: ignore
  #     rospy.logerr("Service call failed: %s" % (e,)) # type: ignore
  #     print("except: %s", e) # type: ignore
  #     print("except: %s", rospy.ServiceException)
  #     print("except: %s", rospy.ROSException)
  #     # fall through to joint-angle fallback below

  #   # Check if result valid, and type of seed ultimately used to get solution
  #   # convert rospy's string representation of uint8[]'s to int's
  #   resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
  #   if (resp_seeds[0] != resp.RESULT_INVALID):
  #     print("IK valid: ") # %s" % str(IK_solValid))
  #     seed_str = {
  #                 self.ikreq.SEED_USER: 'User Provided Seed',
  #                 self.ikreq.SEED_CURRENT: 'Current Joint Angles',
  #                 self.ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
  #                 }.get(resp_seeds[0], 'None')
  #     print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" %
  #           (seed_str,))
  #     limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
  #     # print("\nIK Joint Solution:\n %s", limb_joints)
  #     print("------------------")
  #     return True
  #   else:
  #     print("INVALID POSE - No Valid Joint Solution Found.")
  #     # Fall back to recorded joint angles if present.
  #     ja = waypoint.get("joint_angles")
  #     ja_labels = waypoint.get("jointangle_labels", jointangle_labels)
  #     if ja is not None:
  #       try:
  #         self._limb.set_joint_position_speed(self._speed)
  #         self._limb.move_to_joint_positions(dict(zip(ja_labels, ja)),
  #                                            timeout=20.0,
  #                                            threshold=self._accuracy)
  #         rospy.loginfo("[exec_wp] Fallback to recorded joint_angles succeeded.")
  #         self._wait_for_position(np.asarray(waypoint.get("tcp_xyz"), dtype=float),
  #                                 pos_tol=0.01,
  #                                 timeout=5.0)
  #         return True
  #       except Exception as ex:
  #         rospy.logwarn("[exec_wp] Fallback joint move failed: %s", ex)
  #   return False
  #   # end of exec_wp()

  # def mov_to_wp_jacobian(self, wp):


    # # Get command and status
    # q_dot, reached = self.get_velocity_command(wp.get("tcp_xyz"), wp.get("tcp_xyzw"))

    # if reached:
    #     rospy.loginfo("Waypoint %d Reached!", wp.get("wp_name"))
    #     self.current_wp_idx += 1
    #     if self.current_wp_idx >= len(self.waypoints):
    #         break
    #     continue

    # # Apply Command
    # joint_names = self.limb.joint_names()
    # self.limb.set_joint_velocities(dict(zip(joint_names, q_dot)))

    # rate.sleep()


  # def mov_jvel_gem(self, mov_speed, wp, accuracy):

  #   # Gains for Linear (k_p) and Angular (k_o)
  #   GAIN_Kp = 1.5
  #   GAIN_Ko = 1.0

  #   # TARGET: Position [x,y,z] and Orientation [x,y,z,w]
  #   target_pos = np.array(wp.get("tcp_xyz"))
  #   target_ori = self.bax_kdl.Rotation.Quaternion(wp.get("tcp_xyzw")[0], wp.get("tcp_xyzw")[1], wp.get("tcp_xyzw")[2], wp.get("tcp_xyzw")[3])
  #   # 1. Get current state
  #   cur_pose = self._limb.endpoint_pose()
  #   x_cur = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
  #   # Current orientation as KDL Rotation
  #   q_cur = self.bax_kdl.Rotation.Quaternion(cur_pose['orientation'].x,
  #                                     cur_pose['orientation'].y,
  #                                     cur_pose['orientation'].z,
  #                                     cur_pose['orientation'].w)

  #   # 2. Linear Velocity: v = kp * (target - current)
  #   v_lin = GAIN_Kp * (target_pos - x_cur)

  #   # 3. Angular Velocity: Use the quaternion error method
  #   # Error = Target * Inverse(Current)
  #   q_err = target_ori * q_cur.Inverse()

  #   # Extract axis-angle error (Rotation Vector)
  #   # GetRot() returns a Vector with direction=axis and norm=angle
  #   v_ang = GAIN_Ko * q_err.GetRot()

  #   # 4. Combine into 6D Task Velocity V = [v_x, v_y, v_z, w_x, w_y, w_z]
  #   V = np.array([v_lin[0], v_lin[1], v_lin[2], v_ang.x(), v_ang.y(), v_ang.z()])

  #   # 5. Full Jacobian (6x7)
  #   J = self.bax_kdl.jacobian()

  #   # 6. Solve: q' = J_inv * V
  #   J_inv = np.linalg.pinv(J)
  #   q_dot = np.dot(J_inv, V)

  #   # 7. Command Joints
  #   joint_names = self._limb.joint_names()
  #   cmd = dict(zip(joint_names, q_dot))
  #   self._limb.set_joint_velocities(cmd)

  #   return














  def _wait_for_position(self, target_xyz, pos_tol=0.01, timeout=5.0):
    """Poll endpoint position until within tolerance or timeout."""
    start = rospy.Time.now()
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
      cur_pose = self._limb.endpoint_pose()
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
    space = "      "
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
    manipulator._limb.set_joint_position_speed(mov_speed)
    manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, init_pose.get("joint_angles"))), timeout=20.0,
                                          threshold=accuracy)
    rospy.loginfo("[%s]:Reached init pose." % (script_name))
    return

  def mov_ee_stack(self, manipulator, stk_wps):
    # move end effector through stacked waypoints
    rospy.loginfo("[%s]:Moving end effector through stacked waypoints..." % (script_name))
    rospy.loginfo("[0526]:Moving end effector through stacked waypoints...")
    for wp in stk_wps:
      wp_ja = wp.get("joint_angles")
      manipulator._limb.set_joint_position_speed(mov_speed)
      manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
    rospy.loginfo("[%s]:Finished moving end effector through stacked waypoints." % (script_name))
    return

  def movee_stack_mspace(self, manipulator, stk_wps, dbgr):
    rospy.loginfo("[0262]: Moving through waypoint stack via mixed-space arm movement.")
    # move end effector through stacked waypoints
    for wp in stk_wps:

      if wp.get("wp_name") in ("init_pose", "init"):
        wp_ja = wp.get("joint_angles")
        manipulator._limb.set_joint_position_speed(mov_speed)
        manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
      elif FULL_JSPACE_ENABLE:
        wp_ja = wp.get("joint_angles")
        manipulator._limb.set_joint_position_speed(mov_speed)
        manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, wp_ja)), timeout=20.0,
                                            threshold=accuracy)
      else:
        # Use Jacobian-based velocity control toward the waypoint.
        # self.movee_jacobian_velocity_method(mov_speed, wp, manipulator, accuracy)
        manipulator.mov_jvel_gem(wp, dbgr)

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
  #     cur_pose = manipulator._limb.endpoint_pose()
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
  #         manipulator.bax_kdl.jacobian(manipulator._limb.joint_angles()),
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
  #     manipulator._limb.set_joint_velocities(cmd)
  #     if (rospy.Time.now() - start).to_sec() > max_secs:
  #       rospy.logwarn("[jac_vel] Timeout while approaching waypoint (err=%.3f m)", err_norm)
  #       break
  #     rate.sleep()

  #   manipulator._limb.set_joint_velocities(dict((jn, 0.0) for jn in joint_names))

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
    dbgr = debug_publisher()

    # print test info
    # rospy.loginfo("\n%stest info:%s" % (BLUE, RESET))
    print("\n%stest info:%s" % (BLUE, RESET))
    print("%s test_name: %s%s%s" % (GREEN, CYAN, self.test_name, RESET))
    print("%s test_dir: %s%s%s" % (GREEN, CYAN, self.test_dir, RESET))
    print("%s test_cfg_yaml_path: %s%s%s" % (GREEN, CYAN, self.test_cfg_yaml_path, RESET))
    print("%s testrun_loop: %s%d%s" % (GREEN, CYAN, self.testrun_loop, RESET))
    print("%s waypoint_loop: %s%d%s" % (GREEN, CYAN, self.waypoint_loop, RESET))
    print("%s wp_pair: %s%s%s" % (GREEN, CYAN, self.wp_pair, RESET))
    print("%s stk_wp.len: %s%s%s" % (GREEN, CYAN, str(len(stk_wps)), RESET))
    print("%s   waypoints:\n%s%s%s" % (GREEN, CYAN,stk_wp_str, RESET))

    # prompt user to proceed with moving to init pose, press enter to continue, or ctrl-c to exit


    try:
      cli_input = input(
        GREEN +
        "[init_pose]> Press Enter to continue with moving to init pose, Ctrl+C to abort. Continue? (y/n)\n\n" +
        RESET
      )

      s = cli_input.strip().lower()

      # Continue on empty input, y, yes
      if s == "" or s in ("y", "yes"):
        pass  # continue with the rest of your code

      # Abort on n, no
      elif s in ("n", "no"):
        print("Exiting...")
        rospy.loginfo("User requested shutdown (n/no)")
        rospy.signal_shutdown("User chose not to continue")
        sys.exit(0)

      # Unknown input => exit
      else:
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
      traj_record_cmd = "rosrun baxter_tools joint_trajectory_recorder.py --lim b %s --output %s" % (limb, os.path.join(self.test_dir, "%s_%s_traj_record.csv" % (self.test_name, limb)))
      rosbag_record_cmd = "rosbag record -O %s /robot/joint_states /robot/limb/%s/joint_command" % (os.path.join(self.test_dir, "%s_%s.bag" % (self.test_name, limb)), limb)
      print("Joint trajectory record command:\n%s\n" % traj_record_cmd)
      print("ROS bag record command:\n%s\n" % rosbag_record_cmd)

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
