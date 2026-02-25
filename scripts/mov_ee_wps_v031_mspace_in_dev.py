#!/usr/bin/env python
from __future__ import print_function
# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """

"""


import os
import sys
from pkg_resources import ensure_directory
import yaml
import datetime
import argparse



from pyexpat.errors import XML_ERROR_INCOMPLETE_PE
import sys
import pandas as pd
import rospy
import os
import baxter_interface
# import baxter_pykdl
# try:
#   # Prefer PyKDL for rotations; fall back to baxter_pykdl's wrapper if needed.
#   from PyKDL import Rotation
# except ImportError:
#   Rotation = baxter_pykdl.Rotation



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
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest, GetStateValidity, GetStateValidityRequest
from moveit_msgs.msg import MoveItErrorCodes, RobotState, Constraints


from std_msgs.msg import (
    UInt16,
)

np.set_printoptions(formatter={'float': '{:.2g}'.format})


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
# SESSION_NAME = "dataset_session_004_newformat"
SESSION_NAME = "dataset_session_000_qual"
TEST_NAME = "test_001"

SESSION_DIR = "/home/smerx/bags/" + SESSION_NAME + "/"
script_name = os.path.basename(__file__)
LIMB = "left" # right or left
MOVER_NODE_NAME = "baxter_manipulator_%s" % LIMB
# rosbag record /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw -O bags/test_001_fc-bc_r002.bag
ROSBAG_TOPICS = " /robot/joint_states /camera/color/camera_info /camera/depth/color/points /robot/limb/left/endpoint_state /tf /camera/color/image_raw "
# ROSBAG_NAME = TEST_NAME + ".bag"
# ROSBAG_PATH = os.path.join(SESSION_DIR, TEST_NAME, ROSBAG_NAME)
# ROSBAG_CMD = "rosbag record " + ROSBAG_TOPICS + " -O " + ROSBAG_PATH

ROS_RQT_TCP_POSE_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/limb/left/endpoint_state/pose/position"
ROS_RQT_TCP_ORIENTATION_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/limb/left/endpoint_state/pose/orientation"
ROS_RQT_JOINTANGLES_PLOT_CMD = "rosrun rqt_plot rqt_plot /robot/joint_states/position"

# accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
USE_MOVEGROUP_JOINTANGLE_TARGET_ENABLE = False
FULL_JSPACE_ENABLE = False
USE_JA_SCRIPT_FALLBACK_ON_PLAN_FAIL = False

DBGR_PUBLISH_RATE_HZ = 50  # Hz

GET_CURRENT_JOINTANGLES_ATTEMPT_MAX = 5
CHECK_ROB_STATUS_ATTEMPT_MAX = 5
CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS = 0.5


# ---- local test_config / enable to overwrite
USE_LOCAL_CONFIG_SELECT = True
QUAL_TEST_EN = False
TEST_LEN = 3
WAYPOINT_LOOP = 2
TESTRUN_LOOP = 3
WP_JOINT_VEL = .3 # rad/s
WP_TCP_VEL = 1.0 # m/s
WP_TCP_ACCEL = 0.10 # m/s^2
WP_POSE_TOL = 0.03 # m
WP_QUAT_TOL = 0.01 # q
# USE_TEST_CONFIG_WP_SETTINGS_ENABLED = True
TESTRUN_SLEEP_SECS = 1.0 # seconds
WP_SLEEP_SECS  = 0.5 # seconds   self.waypoint_sleep_secs


## --- enable local overwrites
# USE_LOCAL_WPS_LIST = False
USE_LOCAL_WPS_LIST = True
WPS_LIST_LOCAL = [ \
"l2",
"l3",
"l5",
"l6",
"l8",
"l9"]



##################################################################
# moveit manipulation planner config
##################################################################
TCP_STEP_RESOLUTION = .01 # m - eef_step (resolution in meters)
JUMP_THRESHOLD = 0.0 # jump_threshold
CARTESIAN_FRACTION_REQUIRED = 0.999
#####
MANIPULATOR_NODE_NAME = 'baxter_manipulator_left'
MOVE_GROUP_NAME = 'left_arm'
TRAJ_POINT_EFFORT = None # default 2.0
TRAJ_POINT_EFFORT = 2.0 # default 2.0
# [e0, e1, e2, e3, e4, e5, e6] # default 2.0
# left_s0, left_s1, left_e0, left_e1: max magnitude 50.0 Nm
# left_w0, left_w1, left_w2: max magnitude 15.0 Nm
TRAJ_POINT_EFFORT = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0] # default 2.0
# TRAJ_POINT_EFFORT = [50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0] # default 2.0 - max
WP_MOV_JOINTANGLE_TIMEOUT = 20.0 # sec
AVOID_COLLISIONS = False
STATE_WAIT_TIMEOUT = 8.0  # seconds (wall time)
STATE_MAX_AGE = 1.0       # seconds (ROS time)
STATE_MAX_FUTURE_SKEW = 0.25  # seconds
MOVE_GROUP_PLANNING_TIME = 10.0 # secs
MOVE_GROUP_PLANNING_ATTEMPTS = 5
JOINT_STATES_TOPIC = '/robot/joint_states'
LEFT_FJT_ACTION_NS = '/robot/limb/left/follow_joint_trajectory'
FJT_SERVER_WAIT_TIMEOUT = 5.0
FJT_EXEC_WAIT_TIMEOUT = 60.0
MOVE_GROUP_WAIT_FOR_SERVERS = 60.0
WP_GOAL_REACH_TIME_TOL = int(2.0) # secs

WP_MOVEIT_ATTEMPT_MAX = 3
WP_MOVEIT_JOINTANGLE_TOL = .01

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

# Baxter left arm joint limits (rad)
JOINT_LIMITS = {
    'left_s0': (-1.701, 1.701),
    'left_s1': (-2.147, 1.047),
    'left_e0': (-3.054, 3.054),
    'left_e1': (-0.050, 2.618),
    'left_w0': (-3.059, 3.059),
    'left_w1': (-1.570, 2.094),
    'left_w2': (-3.059, 3.059),
}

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
ORANGE  = "\033[38;5;208m"
PURPLE  = "\033[38;5;99m"
JADE    = "\033[38;5;46m"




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
    self.pub_x_err   = rospy.Publisher('/debug/err_mag', Float64, queue_size=10)
    self.pub_cur_xyzxyzw  = rospy.Publisher('/debug/cur_xyzxyzw', Float64MultiArray, queue_size=10)
    self.pub_tar_xyzxyzw  = rospy.Publisher('/debug/tar_xyzxyzw', Float64MultiArray, queue_size=10)
    self.pub_arm_jpsj_mat = rospy.Publisher('/debug/arm_jpsj_mat', Float64MultiArray, queue_size=10)
    self.pub_xyz_err      = rospy.Publisher('/debug/xyz_err', Float64MultiArray, queue_size=10)
    self.pub_q_dot        = rospy.Publisher('/debug/q_dot', Float64MultiArray, queue_size=10)

    self.rate_hz = rospy.get_param('~rate_hz', DBGR_PUBLISH_RATE_HZ)
    self.rate = rospy.Rate(self.rate_hz)

    self.layout_cur_tcp_xyzxyzw  = self.make_layout("xyzxyzw", 7)
    self.layout_tar_tcp_xyzxyzw  = self.make_layout("xyzxyzw", 7)
    self.layout_arm_jpsj_mat  = self.make_layout("mat", 36)

    self.layout_err_tcp_xyz      = self.make_layout("xyz", 3)
    self.layout_q_dot      = self.make_layout("xyz", 7)

    return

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
    return

# ----------------------------------------------------- end of ros debugger class

# class waypoint_obj:
#   def __init__(self, wp_number, wp_name, tcp_xyz, tcp_xyzw, joint_angles):
#     self.wp_number = int(wp_number)
#     self.wp_name = wp_name
#     self.tcp_xyz = tcp_xyz
#     self.tcp_xyzw = tcp_xyzw
#     self.joint_angles = joint_angles
#     self.jointangle_labels = jointangle_labels

#     print("Created waypoint_obj: %s" % self.wp_name)
#     # print("  wp.wp_xyzxyzwja6d: %s" % str(self.wp_xyzxyzwja6d))
#     # pdb.set_trace()

class waypoint_obj:
  def __init__(self, wp_df):
    self.wp_number = wp_df["wp_number"]
    self.wp_name = wp_df["wp_name"]
    self.tcp_xyz = wp_df[["tcp_pose_x", "tcp_pose_y", "tcp_pose_z"]].tolist()
    self.tcp_xyzw = wp_df[["tcp_ort_x", "tcp_ort_y", "tcp_ort_z", "tcp_ort_w"]].tolist()
    self.ja_esw02 = wp_df[["left_e0", "left_e1", "left_s0", "left_s1", "left_w0", "left_w1", "left_w2"]].tolist()
    self.ja_labels = ["left_e0", "left_e1", "left_s0", "left_s1", "left_w0", "left_w1", "left_w2"]
    self.pose = self.load_pose(self.tcp_xyz, self.tcp_xyzw)
    self.jointangles = self.load_jointangles(self.ja_esw02, self.ja_labels)

  def load_pose(self, tcp_xyz, tcp_xyzw):
    pose = Pose()
    pose.position.x = tcp_xyz[0]
    pose.position.y = tcp_xyz[1]
    pose.position.z = tcp_xyz[2]
    pose.orientation.x = tcp_xyzw[0]
    pose.orientation.y = tcp_xyzw[1]
    pose.orientation.z = tcp_xyzw[2]
    pose.orientation.w = tcp_xyzw[3]
    return pose

  def load_jointangles(self, ja_esw02, ja_labels):
    return reorder_joint_angles(ja_esw02, ja_labels, jointangle_labels)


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



def execute_with_follow_joint_trajectory(client, plan):
  points = len(plan.joint_trajectory.points)
  if points == 0:
    rospy.logerr("Trajectory has zero points; skipping execution.")
    return False

  goal = FollowJointTrajectoryGoal()
  goal.trajectory = plan.joint_trajectory
  goal.goal_time_tolerance = rospy.Duration(WP_GOAL_REACH_TIME_TOL)

  client.send_goal(goal)
  finished = client.wait_for_result(rospy.Duration(FJT_EXEC_WAIT_TIMEOUT)) # type: ignore
  if not finished:
    client.cancel_goal()
    rospy.logerr("Trajectory action timeout after %.1fs.", FJT_EXEC_WAIT_TIMEOUT)
    return False

  state = client.get_state()
  result = client.get_result()
  if state != GoalStatus.SUCCEEDED:
    code = getattr(result, 'error_code', None)
    text = getattr(result, 'error_string', '')
    rospy.logerr(
        "Trajectory action failed (state=%s error_code=%s error_string='%s').",
        state, code, text
    )
    return False

  return True


def apply_effort_override(plan, effort_setting):
  if effort_setting is None:
    return plan

  joint_names = plan.joint_trajectory.joint_names
  joint_count = len(joint_names)
  if joint_count == 0:
    rospy.logwarn("Cannot apply effort override: trajectory has no joint names.")
    return plan

  if isinstance(effort_setting, numbers.Number):
    effort_vector = [float(effort_setting)] * joint_count
  elif isinstance(effort_setting, (list, tuple)):
    if len(effort_setting) != joint_count:
      rospy.logwarn(
          "Ignoring effort override: got %d values but trajectory has %d joints.",
          len(effort_setting), joint_count
      )
      return plan
    effort_vector = [float(v) for v in effort_setting]
  else:
    rospy.logwarn("Ignoring effort override: unsupported type %s.", type(effort_setting))
    return plan

  for pt in plan.joint_trajectory.points:
    pt.effort = list(effort_vector)
  return plan


def execute_with_move_group(group, plan):
  points = len(plan.joint_trajectory.points)
  if points == 0:
    rospy.logerr("Trajectory has zero points; skipping execution.")
    return False

  try:
    success = group.execute(plan, wait=True)
  except TypeError:
    # Backward compatibility with older MoveIt Python API signatures.
    success = group.execute(plan)
  except Exception as exc:
    rospy.logerr("MoveIt execute() failed: %s", exc)
    return False

  if not success:
    rospy.logerr("MoveIt execute() returned failure.")
    return False

  return True




# ----------------------------------------------------- waypoint manipulation class
class manipulation_manager(object): # manipulation manager
  def __init__(self):
    # ------------------------------------------- General
    self._joint_vel = WP_JOINT_VEL
    self._joint_accuracy = WP_MOVEIT_JOINTANGLE_TOL
    self._joint_names = jointangle_labels
    self._arm = LIMB
    self._init_state = False # Placeholder, original functionality removed
    self._shutdown_done = False




    # ----------------------------------- Create baxter_interface limb instance
    # self._arm = LIMB
    # for i in range(GET_CURRENT_JOINTANGLES_ATTEMPT_MAX):
    #   try:
    #     self._left_arm = baxter_interface.limb.Limb(self._arm)
    #     break
    #   except OSError as e:
    #     rospy.logwarn("Limb init failed. Retrying... (%d/%d)", i + 1, GET_CURRENT_JOINTANGLES_ATTEMPT_MAX)
    #     if i == GET_CURRENT_JOINTANGLES_ATTEMPT_MAX - 1:
    #       rospy.logerr("Limb init failed after %d attempts. Exiting.", GET_CURRENT_JOINTANGLES_ATTEMPT_MAX)
    #       raise e
    #     rospy.sleep(1.0)
    # self._left_joint_names = self._left_arm.joint_names()
    # # --------------------------  Verify robot is enabled
    # print("Getting robot state... ")
    # self._rs = baxter_interface.RobotEnable()
    # self._init_state = self._rs.state().enabled
    # print("Enabling robot... ")
    # self._rs.enable()



    # ------------------------------------------------- moveit config and init
    roscpp_argv = build_roscpp_argv(sys.argv)
    print("[0321]> roscpp_argv: %s" % str(roscpp_argv))
    # pdb.set_trace()

    moveit_commander.roscpp_initialize(roscpp_argv)
    rospy.init_node(MANIPULATOR_NODE_NAME, anonymous=True)
    rospy.loginfo("[%s]: Node initialized successfully." % script_name)

    self.group = moveit_commander.MoveGroupCommander(MOVE_GROUP_NAME, wait_for_servers=MOVE_GROUP_WAIT_FOR_SERVERS)
    self.traj_client = actionlib.SimpleActionClient(LEFT_FJT_ACTION_NS, FollowJointTrajectoryAction)
    self.use_fjt = self.traj_client.wait_for_server(rospy.Duration(FJT_SERVER_WAIT_TIMEOUT)) # type: ignore

    if self.use_fjt:
      rospy.loginfo("Using FollowJointTrajectory execution via %s.", LEFT_FJT_ACTION_NS)
    else:
      rospy.logwarn(
          "No FollowJointTrajectory server at %s (waited %.1fs). "
          "Falling back to MoveIt execute() via /execute_trajectory.",
          LEFT_FJT_ACTION_NS, FJT_SERVER_WAIT_TIMEOUT)
      rospy.logwarn(
          "Start Baxter JT action server if you need direct execution on %s.",
          LEFT_FJT_ACTION_NS)
    self.group.allow_replanning(True)
    self.group.set_planning_time(MOVE_GROUP_PLANNING_TIME)
    self.group.set_num_planning_attempts(MOVE_GROUP_PLANNING_ATTEMPTS)
    try:
      self.group.set_planner_id("RRTConnectkConfigDefault")
      rospy.loginfo("MoveGroup planner_id set to RRTConnectkConfigDefault")
    except Exception as exc:
      rospy.logwarn("Unable to set planner_id to RRTConnectkConfigDefault: %s", exc)
    self.group.set_goal_joint_tolerance(WP_MOVEIT_JOINTANGLE_TOL)
    self.group.set_goal_position_tolerance(WP_POSE_TOL)
    self.group.set_goal_orientation_tolerance(WP_QUAT_TOL)
    self.group.set_max_velocity_scaling_factor(WP_TCP_VEL)
    self.group.set_max_acceleration_scaling_factor(WP_TCP_ACCEL)
    self.active_joints = list(self.group.get_active_joints())
    rospy.loginfo("MoveGroup active joints (%d): %s", len(self.active_joints), self.active_joints)
    self._state_validity_srv = None
    self._state_validity_srv_name = '/check_state_validity'
    try:
      rospy.wait_for_service(self._state_validity_srv_name, timeout=2.0)
      self._state_validity_srv = rospy.ServiceProxy(self._state_validity_srv_name, GetStateValidity)
      rospy.loginfo("Connected to MoveIt state validity service: %s", self._state_validity_srv_name)
    except Exception as exc:
      rospy.logwarn("State validity service %s not available: %s", self._state_validity_srv_name, exc)
    if TRAJ_POINT_EFFORT is None:
      rospy.loginfo("Trajectory effort override: disabled (planner/controller default).")
    else:
      rospy.loginfo("Trajectory effort override: %s", str(TRAJ_POINT_EFFORT))
    if not AVOID_COLLISIONS:
      rospy.logwarn("Cartesian planning is running with collision checks disabled.")

    # end of init

  def clean_shutdown(self):
    if self._shutdown_done:
      return True
    self._shutdown_done = True

    print("\nCleaning up.")
    # Best-effort teardown to avoid actionlib/rospy thread races during process exit.
    try:
      if getattr(self, 'traj_client', None) is not None:
        try:
          self.traj_client.cancel_all_goals()
        except Exception as exc:
          rospy.logdebug("cancel_all_goals failed during cleanup: %s", exc)

        action_client = getattr(self.traj_client, 'action_client', None)
        if action_client is not None:
          for attr_name in (
              'sub_status', 'sub_result', 'sub_feedback',
              'status_sub', 'result_sub', 'feedback_sub',
              'pub_goal', 'pub_cancel', 'goal_pub', 'cancel_pub',
          ):
            handle = getattr(action_client, attr_name, None)
            if handle is not None and hasattr(handle, 'unregister'):
              try:
                handle.unregister()
              except Exception as exc:
                rospy.logdebug("Failed to unregister %s: %s", attr_name, exc)
    except Exception as exc:
      rospy.logdebug("Action client cleanup failed: %s", exc)

    try:
      if getattr(self, 'group', None) is not None:
        try:
          self.group.stop()
        except Exception:
          pass
        try:
          self.group.clear_pose_targets()
        except Exception:
          pass
    except Exception as exc:
      rospy.logdebug("MoveGroup cleanup failed: %s", exc)

    try:
      moveit_commander.roscpp_shutdown()
    except Exception as exc:
      rospy.logdebug("moveit_commander.roscpp_shutdown() failed: %s", exc)

    try:
      rospy.sleep(0.1)
    except Exception:
      pass
    return True

  def check_rob_status(self):
    state_ok, state_age, state_joint_count, state_reason = wait_for_fresh_robot_state(
        self.group, timeout_sec=STATE_WAIT_TIMEOUT, max_age_sec=STATE_MAX_AGE
    )
    if not state_ok:
      rospy.logerr("No fresh robot state available: %s", state_reason)
      rospy.logerr("use_sim_time=%s ros_time=%.3f", rospy.get_param('/use_sim_time', False), rospy.Time.now().to_sec())
      rospy.logerr("Published JointState topics: %s", get_joint_state_topics())
      moveit_commander.roscpp_shutdown()
      return 5
    rospy.loginfo("Current robot state is fresh (joints=%d, age=%.3fs).", state_joint_count, state_age)
    return

  def _build_robot_state_from_joint_map(self, joint_map):
    state = RobotState()
    state.joint_state.header = Header(stamp=rospy.Time.now())
    state.joint_state.name = list(joint_map.keys())
    state.joint_state.position = [float(joint_map[name]) for name in state.joint_state.name]
    state.joint_state.velocity = []
    state.joint_state.effort = []
    state.is_diff = False
    return state

  def _log_state_validity(self, label, joint_map):
    if self._state_validity_srv is None:
      return None

    req = GetStateValidityRequest()
    req.group_name = MOVE_GROUP_NAME
    req.robot_state = self._build_robot_state_from_joint_map(joint_map)
    req.constraints = Constraints()

    try:
      resp = self._state_validity_srv(req)
    except Exception as exc:
      rospy.logwarn("State validity service call failed for %s: %s", label, exc)
      return None

    if resp.valid:
      rospy.loginfo("[state-validity:%s] valid", label)
      return True

    collision_pairs = []
    for c in list(resp.contacts)[:8]:
      pair = "%s<->%s" % (c.contact_body_1, c.contact_body_2)
      if pair not in collision_pairs:
        collision_pairs.append(pair)

    failed_constraints = [r.constraint_name for r in resp.constraint_result if not r.result]
    rospy.logwarn(
        "[state-validity:%s] INVALID collisions=%s failed_constraints=%s",
        label,
        collision_pairs if collision_pairs else "none reported",
        failed_constraints if failed_constraints else "none reported"
    )
    return False

  def mov_wp_jointangles(self, wp, wps_len, idx, dbgr):
    rospy.loginfo("Moving to jointspace goal: %s" % wp.wp_name)

    # if USE_MOVEGROUP_JOINTANGLE_TARGET_ENABLE:
    #   self.group.set_joint_value_target(wp.jointangles)
    #   self.group.go(wait=True)
    #   self.group.stop()
    #   # It is always good to clear your targets after planning with poses.
    #   # Note: there is no equivalent function for joint space goals
    #   self.group.clear_pose_targets()
    # # elif FULL_JSPACE_ENABLE:
    #   self._left_arm.set_joint_position_speed(self._joint_vel)
    #   self._left_arm.move_to_joint_positions(dict(zip(self._joint_names, wp.jointangles)),
    #                                         timeout=WP_MOV_JOINTANGLE_TIMEOUT,
    #                                         threshold=self._joint_accuracy)


    # moveit
    # self.mov_wp_moveit(wp, 0, 0, None)

    # script call

    # self.mov_wp_jointangles_moveit(wp, wps_len, idx, dbgr)
    self.mov_wp_moveit(wp, wps_len, idx, dbgr)


    return #


  def mov_wp_jointangles_moveit(self, wp, wps_len, idx, dbgr):
    for i in range(CHECK_ROB_STATUS_ATTEMPT_MAX):
      if self.check_rob_status() is None:
        break
      rospy.logwarn("check_rob_status failed before joint move. Retrying... (%d/%d)", i + 1, CHECK_ROB_STATUS_ATTEMPT_MAX)
      if i == CHECK_ROB_STATUS_ATTEMPT_MAX - 1:
        rospy.logerr("Aborting mov_wp_jointangles_moveit due to bad robot state after %d attempts.", CHECK_ROB_STATUS_ATTEMPT_MAX)
        return
      rospy.sleep(CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS)

    # Build a named joint target. This avoids accidental order mismatch with MoveIt active joints.
    target_by_name = {}
    if hasattr(wp, 'ja_labels') and hasattr(wp, 'ja_esw02'):
      try:
        target_by_name = dict((str(name), float(val)) for name, val in zip(wp.ja_labels, wp.ja_esw02))
      except Exception:
        target_by_name = {}
    if not target_by_name:
      target_by_name = dict((name, float(val)) for name, val in zip(jointangle_labels, wp.jointangles))

    active_joints = list(getattr(self, 'active_joints', []))
    if not active_joints:
      active_joints = list(self.group.get_active_joints())
      self.active_joints = list(active_joints)

    missing = [name for name in active_joints if name not in target_by_name]
    if missing:
      rospy.logerr("Waypoint '%s' is missing target values for joints: %s", wp.wp_name, missing)
      return

    joint_goal = dict((name, target_by_name[name]) for name in active_joints)

    for name, goal in joint_goal.items():
      limits = JOINT_LIMITS.get(name)
      if limits is None:
        continue
      if goal < limits[0] or goal > limits[1]:
        rospy.logerr(
            "Waypoint '%s' has out-of-bounds target %s=%.4f (limits [%.4f, %.4f]).",
            wp.wp_name, name, goal, limits[0], limits[1]
        )
        return

    ordered_goal = [joint_goal[name] for name in active_joints]
    rospy.loginfo("Joint goal '%s' active_joints=%s", wp.wp_name, active_joints)
    rospy.loginfo("Joint goal '%s' target=%s", wp.wp_name, np.round(ordered_goal, 4).tolist())
    self._log_state_validity("%s:goal" % wp.wp_name, joint_goal)

    MOV_WP_JA_ATTEMPT_MAX = 3
    for i in range(MOV_WP_JA_ATTEMPT_MAX):
      cur_names = list(self.group.get_active_joints())
      cur_vals = self.group.get_current_joint_values()
      cur_by_name = dict(zip(cur_names, cur_vals))
      cur_joint_map = dict((name, cur_by_name[name]) for name in active_joints if name in cur_by_name)
      self._log_state_validity("%s:start_attempt_%d" % (wp.wp_name, i + 1), cur_joint_map)

      err = []
      for name in active_joints:
        if name in cur_by_name:
          err.append(abs(cur_by_name[name] - joint_goal[name]))
        else:
          err.append(float('inf'))
      max_err = max(err) if err else float("inf")

      if max_err <= self._joint_accuracy:
        print("[ja]>%s[wp=%s]>%s[reached err=%s max=%.4f tol=%.4f]%s" % (
            GREEN, wp.wp_name, YELLOW, str(np.round(err, 4).tolist()), max_err, self._joint_accuracy, RESET))
        return

      print("[ja]>%s[wp=%s attempt=%d/%d]>%s[err=%s max=%.4f tol=%.4f]%s" % (
          GREEN, wp.wp_name, i + 1, MOV_WP_JA_ATTEMPT_MAX, RED, str(np.round(err, 4).tolist()), max_err, self._joint_accuracy, RESET))

      try:
        self.group.clear_pose_targets()
        self.group.clear_path_constraints()
      except Exception as exc:
        rospy.logwarn("Failed to clear previous constraints/targets for '%s': %s", wp.wp_name, exc)

      try:
        self.group.set_start_state_to_current_state()
      except Exception as exc:
        rospy.logwarn("set_start_state_to_current_state failed for '%s': %s", wp.wp_name, exc)

      points = 0
      success = False
      try:
        self.group.set_joint_value_target(joint_goal)
        plan = self.group.plan()
        points = len(plan.joint_trajectory.points)
        rospy.loginfo("Joint plan '%s' attempt %d/%d: points=%d", wp.wp_name, i + 1, MOV_WP_JA_ATTEMPT_MAX, points)

        if points > 0:
          plan = apply_effort_override(plan, TRAJ_POINT_EFFORT)
          if self.use_fjt:
            success = execute_with_follow_joint_trajectory(self.traj_client, plan)
          else:
            success = execute_with_move_group(self.group, plan)
        else:
          success = False
      except Exception as exc:
        rospy.logwarn("Joint planning/execution raised for '%s' attempt %d/%d: %s", wp.wp_name, i + 1, MOV_WP_JA_ATTEMPT_MAX, exc)
      finally:
        self.group.stop()
        self.group.clear_pose_targets()
        try:
          self.group.clear_path_constraints()
        except Exception:
          pass

      if success:
        rospy.sleep(WP_SLEEP_SECS)
        continue

      rospy.logwarn(
          "Joint MoveIt failed for waypoint '%s' attempt %d/%d (plan points=%d).",
          wp.wp_name, i + 1, MOV_WP_JA_ATTEMPT_MAX, points
      )

    cur_names = list(self.group.get_active_joints())
    cur_vals = self.group.get_current_joint_values()
    cur_by_name = dict(zip(cur_names, cur_vals))
    final_err = [abs(cur_by_name.get(name, 0.0) - joint_goal[name]) if name in cur_by_name else float('inf')
                 for name in active_joints]
    rospy.logerr(
        "Failed to reach joint goal '%s' after %d attempts. final_err=%s target=%s active_joints=%s",
        wp.wp_name, MOV_WP_JA_ATTEMPT_MAX, np.round(final_err, 4).tolist(), np.round(ordered_goal, 4).tolist(), active_joints
    )
    if USE_JA_SCRIPT_FALLBACK_ON_PLAN_FAIL:
      rospy.logwarn("Fallback enabled: trying direct Baxter joint command for '%s'.", wp.wp_name)
      self.mov_wp_jointangles_script_call(wp, wps_len, idx, dbgr)
    rospy.sleep(WP_SLEEP_SECS)
    return

  def mov_wp_jointangles_script_call(self, wp, wps_len, idx, dbgr):

    MOV_WP_JA_SCRIPT = "mov_wp_jointangles.py"
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MOV_WP_JA_SCRIPT)
    cmd = "python " + script_path + \
          ' --s0 ' +str(wp.jointangles[0]) + \
          ' --s1 ' +str(wp.jointangles[1]) + \
          ' --e0 ' +str(wp.jointangles[2]) + \
          ' --e1 ' +str(wp.jointangles[3]) + \
          ' --w0 ' +str(wp.jointangles[4]) + \
          ' --w1 ' +str(wp.jointangles[5]) + \
          ' --w2 ' +str(wp.jointangles[6])

    MOV_WP_JA_ATTEMPT_MAX = 3
    for i in range(MOV_WP_JA_ATTEMPT_MAX):
      cur_ja = self.group.get_current_joint_values()
      err = [abs(cur - tar) for cur, tar in zip(cur_ja, wp.jointangles)]
      max_err = max(err) if err else float("inf")

      if max_err <= self._joint_accuracy:
        print("[ja]>%s[wp=%s]>%s[reached err=%s max=%.4f tol=%.4f]%s" % (
            GREEN, wp.wp_name, YELLOW, str(np.round(err, 4).tolist()), max_err, self._joint_accuracy, RESET))
        return

      print("[ja]>%s[wp=%s attempt=%d/%d]>%s[err=%s max=%.4f tol=%.4f]%s" % (
          GREEN, wp.wp_name, i + 1, MOV_WP_JA_ATTEMPT_MAX, RED, str(np.round(err, 4).tolist()), max_err, self._joint_accuracy, RESET))
      os.system(cmd)

    rospy.sleep(WP_SLEEP_SECS)
    return


  def mov_wp_moveit(self, wp, stk_len, wp_idx, dbgr):

    for i in range(CHECK_ROB_STATUS_ATTEMPT_MAX):
        if self.check_rob_status() is None:
            break
        rospy.logwarn("check_rob_status failed. Retrying... (%d/%d)", i + 1, CHECK_ROB_STATUS_ATTEMPT_MAX)
        if i == CHECK_ROB_STATUS_ATTEMPT_MAX - 1:
            rospy.logerr("Aborting mov_wp_moveit due to bad robot state after %d attempts.", CHECK_ROB_STATUS_ATTEMPT_MAX)
            return
        rospy.sleep(CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS)

    # pdb.set_trace()
    wp_name = wp.wp_name
    tar_pose = wp.pose

    for at in range(WP_MOVEIT_ATTEMPT_MAX):
      cur_pose = self.group.get_current_pose().pose
      pos_err = pose_position_error(cur_pose, tar_pose)
      quat_err = pose_orientation_error_rad(cur_pose, tar_pose)
      if pos_err < WP_POSE_TOL and quat_err < WP_QUAT_TOL:
        print("[0618]>%s[wp/stk:%s/%s]>%s[%s:%s/%s]>%s[already reached (pos_err=%.4fm quat_err=%.4frad)]%s" % (
          GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, str(at+1), str(WP_MOVEIT_ATTEMPT_MAX), YELLOW, pos_err, quat_err, RESET))
        break

      self.group.set_start_state_to_current_state()
      plan, fraction = self.group.compute_cartesian_path(
          [tar_pose],
          TCP_STEP_RESOLUTION,
          JUMP_THRESHOLD,
          AVOID_COLLISIONS
      )

      points = len(plan.joint_trajectory.points)

      print("[0618]>%s[wp/stk:%s/%s]>%s[%s:%s/%s]>%s[frac=%.3f pts=%d pos_err=%.4fm quat_err=%.4frad]%s" % (
          GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, str(at+1), str(WP_MOVEIT_ATTEMPT_MAX), YELLOW, fraction, points, pos_err, quat_err, RESET))

      if fraction < CARTESIAN_FRACTION_REQUIRED:
        rospy.logerr(
            RED+"Skipping execution for '%s': incomplete Cartesian plan (fraction=%.3f)."+RESET,
            wp_name, fraction
        )
        moveit_commander.roscpp_shutdown() #type:ignore
        return 2

      if points == 0:
        print(RED+"[0651]>Skipping execution for '%s': no trajectory points."+RESET, wp_name)
        rospy.logerr("Skipping execution for '%s': no trajectory points.", wp_name)
        moveit_commander.roscpp_shutdown() #type:ignore
        return 3

      # Retime to keep Baxter's joint trajectory controller happier.
      try:
        plan = self.group.retime_trajectory(self.group.get_current_state(), plan, WP_TCP_VEL, WP_TCP_ACCEL)
      except TypeError:
        plan = self.group.retime_trajectory(self.group.get_current_state(), plan, WP_TCP_VEL)
      except Exception as exc:
        rospy.logwarn("Retime failed for '%s': %s. Executing unretimed plan.", wp_name, exc)
        print(RED+"[0651]>Retime failed for '%s': %s. Executing unretimed plan."+RESET, wp_name, exc)

      plan = apply_effort_override(plan, TRAJ_POINT_EFFORT)

      if self.use_fjt:
        ok = execute_with_follow_joint_trajectory(self.traj_client, plan)
      else:
        ok = execute_with_move_group(self.group, plan)
      self.group.stop()
      if not ok:
        rospy.logerr("Controller execution failed at waypoint '%s'.", wp_name)
        moveit_commander.roscpp_shutdown() #type:ignore
        return 4
      self.group.clear_pose_targets()
      self.group.stop()
      rospy.sleep(WP_SLEEP_SECS)

    return # end of mov_wp_moveit()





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


    self.wp_joint_vel = WP_JOINT_VEL
    self.wp_tcp_vel = WP_TCP_VEL
    self.wp_tcp_accel = WP_TCP_ACCEL
    self.wp_pose_tol = WP_POSE_TOL
    self.wp_quat_tol = WP_QUAT_TOL

    self.testrun_sleep_secs = TESTRUN_SLEEP_SECS
    self.wp_sleep_secs = WP_SLEEP_SECS # seconds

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


    if USE_LOCAL_WPS_LIST:
      wp_names = WPS_LIST_LOCAL
    else:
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

    self.qual_test_en = test_obj.get('qual_test_en', QUAL_TEST_EN)
    self.num_tests = int(test_obj.get('num_tests'))
    self.random_seed = int(test_obj.get('random_seed'))
    self.session_name = test_obj.get('session_name')
    self.test_id = int(test_obj.get('test_id'))
    self.test_len = int(test_obj.get('test_len', TEST_LEN))
    self.test_name = test_obj.get('test_name', )
    self.testrun_loop = int(test_obj.get('testrun_loop', TESTRUN_LOOP))
    self.waypoint_loop = int(test_obj.get('waypoint_loop', WAYPOINT_LOOP))
    self.testrun_sleep_secs = float(test_obj.get('testrun_sleep_secs', TESTRUN_SLEEP_SECS))
    self.wp_sleep_secs = float(test_obj.get('wp_sleep_secs', WP_SLEEP_SECS))
    self.wp_joint_vel = float(test_obj.get('wp_joint_vel', WP_JOINT_VEL))
    self.wp_pose_tol = float(test_obj.get('wp_pose_tol', WP_POSE_TOL))
    self.wp_quat_tol = float(test_obj.get('wp_quat_tol', WP_QUAT_TOL))
    self.wp_tcp_accel = float(test_obj.get('wp_tcp_accel', WP_TCP_ACCEL))
    self.wp_tcp_vel = float(test_obj.get('wp_tcp_vel', WP_TCP_VEL))

    if USE_LOCAL_CONFIG_SELECT:
      self.qual_test_en =  QUAL_TEST_EN
      self.test_len = TEST_LEN
      self.testrun_loop = TESTRUN_LOOP
      self.waypoint_loop = WAYPOINT_LOOP
      self.testrun_sleep_secs = TESTRUN_SLEEP_SECS
      self.wp_sleep_secs = WP_SLEEP_SECS
      self.wp_joint_vel = WP_JOINT_VEL
      self.wp_pose_tol = WP_POSE_TOL
      self.wp_quat_tol = WP_QUAT_TOL
      self.wp_tcp_accel = WP_TCP_ACCEL
      self.wp_tcp_vel = WP_TCP_VEL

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
        wps[name] = waypoint_obj(row)
      except Exception as exc:
        sys.stderr.write("Invalid waypoint entry for %s: %s\n" % (name, exc))
        sys.exit(1)
    return wps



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
        wp_str += space+"(%s),\n" % wp.wp_name
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose)\n"
    return stacked_wps, wp_str

  def mov_to_init_pose(self, manipulator, init_pose):
    # rospy.loginfo("[%s]:Moving to init pose: %s" % (script_name, str(init_pose)))
    print("[0497]:Moving to init pose..." )

    manipulator.mov_wp_jointangles(init_pose, 0, 0, None)
    rospy.loginfo("[%s]:Reached init pose." % (script_name))
    return

  def mov_wps_stack(self, manipulator, stk_wps, dbgr):
    rospy.loginfo("[0262]: Moving through waypoint stack via mixed-space arm movement.")
    # move end effector through stacked waypoints
    print("\n\n")
    wps_len = len(stk_wps)
    for idx, wp in enumerate(stk_wps):
      print("[1064]> %sMoving to waypoint: %s%s%s" % (GREEN, CYAN, wp.wp_name, RESET))
      if wp.wp_name in ("init_pose", "init"):
        manipulator.mov_wp_jointangles(wp, wps_len, idx, dbgr)
      elif FULL_JSPACE_ENABLE:
        manipulator.mov_wp_jointangles(wp, wps_len, idx, dbgr)
      else:
        manipulator.mov_wp_moveit(wp, wps_len, idx, dbgr)
    rospy.loginfo("[0271]:Finished moving end effector through stacked waypoints.")
    return

  def print_test_info(self, stk_wps, stk_wp_str):
    print("\n%s%stest info:%s" % (BOLD, YELLOW, RESET))
    print("%s test_name: %s%s%s" % (GREEN, CYAN, self.test_name, RESET))
    print("%s test_dir: %s%s%s" % (GREEN, CYAN, self.test_dir, RESET))
    print("%s test_cfg_yaml_path: %s%s%s" % (GREEN, CYAN, self.test_cfg_yaml_path, RESET))
    print("%s testrun_loop: %s%d%s" % (GREEN, CYAN, self.testrun_loop, RESET))
    print("%s waypoint_loop: %s%d%s" % (GREEN, CYAN, self.waypoint_loop, RESET))
    print("%s wp_list: %s%s%s" % (GREEN, CYAN, [wp.wp_name for wp in self.wp_list], RESET))
    print("%s wp_list.len: %s%s%s" % (GREEN, CYAN, str(len(stk_wps)), RESET))
    print("%s   waypoints:\n%s%s%s" % (GREEN, CYAN, stk_wp_str, RESET))
    return

  def prompt_ready_enter_to_continue(self, msg=None):
    if msg is None:
      print("[0855]> prompt msg none. exit()")
      exit()
    # prompt user to proceed with moving to init pose, press enter to continue, or ctrl-c to exit
    try:
      cli_input = input(
        GREEN +
        "["+BOLD+YELLOW+msg+RESET+GREEN+"]> Press Enter to continue, Ctrl+C to abort. Continue? (y/n)\n\n" +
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
    return

  def print_ros_rqt_cmds(self):
    # print joint angle record command and ros bag record command with proper output path and filename
    print("%sROS RQT Pose CMD: %s \n%s\n" %  (YELLOW, RESET, ROS_RQT_TCP_POSE_PLOT_CMD))
    print("%sROS RQT Orientation CMD:%s \n%s\n" %  (YELLOW, RESET, ROS_RQT_TCP_ORIENTATION_PLOT_CMD))
    print("%sROS RQT Joint Angles CMD:%s \n%s\n" %  (YELLOW, RESET, ROS_RQT_JOINTANGLES_PLOT_CMD))
    return

  def print_testrun_ros_cmds(self, idx):
    traj_record_cmd = "rosrun baxter_examples joint_recorder.py -f %s" \
      % (os.path.join(self.run_dir, "jointangles_%s_r%s.csv" % (self.test_name, str(idx + 1).zfill(3))))
    rosbag_record_cmd = "rosbag record -O %s %s" \
      % (os.path.join(self.run_dir, "%s_r%s.bag" % (self.test_name, str(idx + 1).zfill(3))), ROSBAG_TOPICS)
    print("%sJoint trajectory record command:%s\n%s\n" % (YELLOW, RESET, traj_record_cmd))
    print("%sROS bag record command:%s\n%s\n" % (YELLOW, RESET, rosbag_record_cmd))
    print("\n\n")
    return

  def run_test(self):

    # if not USE_MOVEGROUP_JOINTANGLE_TARGET_ENABLE:
    #   rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, MOVER_NODE_NAME))
    #   rospy.init_node(MOVER_NODE_NAME, anonymous=True)
    #   rospy.loginfo("[%s]: Node initialized successfully." % script_name)

    # load test wps stack
    stk_wps, stk_wp_str = self.build_wp_stack_ls(self.wp_list, self.init_pose, self.waypoint_loop)
    self.print_test_info(stk_wps, stk_wp_str)

    manipulator = manipulation_manager()
    rospy.on_shutdown(manipulator.clean_shutdown)
    dbgr = debug_publisher()
    try:
      self.prompt_ready_enter_to_continue("init_pose")
      self.mov_to_init_pose(manipulator, self.init_pose)
      print("[nbug:1065]> self.testrun_loop: %s" % self.testrun_loop)
      for run_idx in range(self.testrun_loop): # -------------- run test run loop

        print("%s=== Starting test run loop %s#%d/%d%s ===%s" % (
                          GREEN, YELLOW, run_idx + 1, self.testrun_loop, GREEN, RESET))
        self.run_dir = os.path.join(self.test_dir, "r%s" % str(run_idx + 1).zfill(3))
        ensure_directory(self.run_dir)

        testrun_tag = "%s_r%s" % (self.test_name, str(run_idx + 1).zfill(3))
        self.prompt_ready_enter_to_continue(testrun_tag)
        self.print_ros_rqt_cmds()
        self.print_testrun_ros_cmds(run_idx)
        self.prompt_ready_enter_to_continue("start test run")
        self.mov_wps_stack(manipulator, stk_wps, dbgr) # ----------- mov wps stck

        print("%s=== Completed test run loop #%d/%d ===\n%s" % (
                                    GREEN, run_idx + 1, self.testrun_loop, RESET))
        rospy.sleep(self.testrun_sleep_secs)

      print("=== Completed all %d test run loops ===" % self.testrun_loop)
      print("Test completed: %s" % self.test_name)
      print("Test complete. Exiting...")
      rospy.loginfo("End of test: %s" % self.test_name)
      rospy.loginfo("[%s]:Shutting down node." % (script_name))
    finally:
      manipulator.clean_shutdown()

    if not rospy.is_shutdown():
      rospy.signal_shutdown("End of test: %s" % self.test_name)
      try:
        rospy.sleep(0.2)
      except Exception:
        pass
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
