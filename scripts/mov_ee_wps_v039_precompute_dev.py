#!/usr/bin/env python
# -*- coding: utf-8 -*-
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
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest
from moveit_msgs.msg import MoveItErrorCodes, RobotState


from std_msgs.msg import (
    UInt16,
)

np.set_printoptions(formatter={'float': '{:.2g}'.format})


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
# EXECUTE_CMD_ENABLED = False # Set to True to actually execute commands, False to skip execution (for testing)
# SESSION_NAME = "dataset_session_004_newformat"
# SESSION_NAME = "dataset_session_000_qual"
SESSION_NAME = "dataset_session_001"
TEST_NAME = "test_001"

SESSION_DIR = "/home/smerx/bags/" + SESSION_NAME + "/"
script_name = os.path.basename(__file__)
import re as _re
_ver_match = _re.search(r'(v\d+)', script_name)
SCRIPT_VERSION = _ver_match.group(1) if _ver_match else "vXXX"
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
FULL_JSPACE_ENABLE = True

# ---------------------------------------------------------------------------
# PROMPT BYPASS
# ---------------------------------------------------------------------------
# When BYPASS_PROMPT_ENABLED = True all interactive prompts are automatically
# confirmed (equivalent to pressing Enter / typing "y"). The script waits
# BYPASS_PROMPT_WAIT_TIME seconds before continuing so there is still a window
# to Ctrl+C if needed.
BYPASS_PROMPT_ENABLED   = True
BYPASS_PROMPT_WAIT_TIME = 3.0  # seconds to wait before auto-confirming

DBGR_PUBLISH_RATE_HZ = 50  # Hz

GET_CURRENT_JOINTANGLES_ATTEMPT_MAX = 5
CHECK_ROB_STATUS_ATTEMPT_MAX = 5
CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS = 0.5


# ---- local test_config / enable to overwrite
USE_LOCAL_CONFIG_SELECT = False
USE_LOCAL_TESTRUN_LOOP = True   # when True, ignores YAML testrun_loop and uses TESTRUN_LOOP below
QUAL_TEST_EN = False
TEST_LEN = 1
WAYPOINT_LOOP = 2
TESTRUN_LOOP = 1
WP_JOINT_VEL = .3 # rad/s
WP_TCP_VEL = 0.3  # MoveIt scaling factor [0,1]  # reduced from 0.40 - was causing controller GOAL_TOLERANCE_VIOLATED aborts
WP_TCP_ACCEL = 0.1  # MoveIt scaling factor [0,1]  # reduced from 0.10 - paired with lower velocity
WP_POSE_TOL = 0.03 # m
WP_QUAT_TOL = 0.05 # q  # relaxed from 0.01 (~0.57 deg) to 0.05 (~3 deg) to prevent wrist oscillation on retries
# Wider TCP pose tolerance used for the pre-check tier in both mov_wp_moveit
# and mov_wp_jointangles.  If the TCP is within this window the waypoint is
# declared reached without invoking the planner -- avoids degenerate near-zero
# trajectories that can cause oscillation or planner rejection (start ~= goal).
WP_POSE_PRECHECK_TOL = 0.05  # m  (~2x strict)
WP_QUAT_PRECHECK_TOL = 0.10  # q  (~2x strict)
USE_LOCAL_CONFIG_SELECT = False
# USE_TEST_CONFIG_WP_SETTINGS_ENABLED = True
TESTRUN_SLEEP_SECS = 2.0 # seconds
WP_SLEEP_SECS = 0.5 # seconds   self.waypoint_sleep_secs


## --- enable local overwrites
USE_LOCAL_WPS_LIST = False
# USE_LOCAL_WPS_LIST = True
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
JUMP_THRESHOLD = 5.0           # rejects IK solutions with >5 rad joint jump; prevents elbow/wrist flips during waypoint following
JUMP_THRESHOLD_INIT_FALLBACK = 0.0  # used only when falling back from joint-space to Cartesian for init; 0.0 needed to plan across large distances
CARTESIAN_FRACTION_REQUIRED = 0.999
#####
MANIPULATOR_NODE_NAME = 'baxter_manipulator_left'
MOVE_GROUP_NAME = 'left_arm'
TRAJ_POINT_EFFORT = None # default 2.0
# TRAJ_POINT_EFFORT = 2.0 # default 2.0
# [e0, e1, e2, e3, e4, e5, e6] # default 2.0
# left_s0, left_s1, left_e0, left_e1: max magnitude 50.0 Nm
# left_w0, left_w1, left_w2: max magnitude 15.0 Nm
# TRAJ_POINT_EFFORT = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0] # default 2.0
# TRAJ_POINT_EFFORT = [50.0, 50.0, 50.0, 50.0, 15.0, 15.0, 15.0] # default 2.0 - max
WP_MOV_JOINTANGLE_TIMEOUT = 20.0 # sec
AVOID_COLLISIONS = False
STATE_WAIT_TIMEOUT = 8.0  # seconds (wall time)
STATE_MAX_AGE = 1.0       # seconds (ROS time)
STATE_MAX_FUTURE_SKEW = 0.25  # seconds
MOVE_GROUP_PLANNING_TIME = 10.0 # secs
MOVE_GROUP_PLANNING_ATTEMPTS = 5
# Precomputation uses longer planning time / more attempts for smoother trajectories;
# these override the online defaults only inside precompute_wp_trajectories().
PRECOMPUTE_PLANNING_TIME_SECS = 30.0
PRECOMPUTE_PLANNING_ATTEMPTS  = 15
JOINT_STATES_TOPIC = '/robot/joint_states'
LEFT_FJT_ACTION_NS = '/robot/limb/left/follow_joint_trajectory'
FJT_SERVER_WAIT_TIMEOUT = 5.0
FJT_EXEC_WAIT_TIMEOUT = 60.0
MOVE_GROUP_WAIT_FOR_SERVERS = 60.0
WP_GOAL_REACH_TIME_TOL = int(2.0) # secs

WP_MOVEIT_ATTEMPT_MAX = 3
WP_MOVEIT_JOINTANGLE_TOL = .01
WP_TRAJECTORY_TIME_STRETCH = 4.0   # increased from 2.5 - more time slack prevents controller GOAL_TOLERANCE_VIOLATED
WP_SETTLE_TIMEOUT = 8.0        # increased from 3.0 to give arm more time to damp oscillations
WP_SETTLE_POLL_SECS = 0.05
WP_SETTLE_STABLE_SAMPLES = 20  # increased from 10 to require ~1s of consecutive in-tolerance readings before declaring success

# Approach deceleration: slow the arm over the final portion of each Cartesian
# trajectory so it arrives at the waypoint with low velocity and does not overshoot.
# v035 fix: raised VEL_SCALE from 0.10 -> 0.25.
# CSV analysis of v034 runs showed that decelerating to 10% final velocity caused the
# wrist PID controllers (w0, w1, w2) to accumulate large integral error during the ramp.
# When the trajectory ended, that stored error released as 15.5 Hz ringing in the wrist
# joints, which mapped directly into quaternion spikes in the TCP pose.  A softer 25%
# final velocity reduces integral windup enough for attempt-1 to settle within
# WP_SETTLE_TIMEOUT, eliminating the retry that was injecting the worst spikes.
WP_APPROACH_DECEL_FRACTION = 0.50   # fraction of trajectory points to decelerate over (last 50%)
WP_APPROACH_DECEL_VEL_SCALE = 0.25  # target velocity at final point (25% of retimed speed; raised from 10%)

# Physical settling after controller abort: wait for joint velocities to fall below
# threshold before replanning, so new trajectories are not sent into a still-moving arm.
# v035 fix: tightened VEL_THRESHOLD from 0.02 -> 0.01 rad/s and doubled STABLE_SAMPLES
# from 5 -> 10.
# When attempt-1 does fail and a retry is needed, the root cause of the subsequent spike
# cluster was that the arm's wrist joints were still oscillating (~0.2 deg error) when
# attempt-2's trajectory was computed.  That small position mismatch at t=0 of the new
# trajectory triggered a sharp corrective torque and renewed 15.5 Hz ringing.  Requiring
# a tighter velocity threshold and more consecutive stable readings ensures the wrist is
# genuinely stopped before the new IK seed and plan are computed, so the retry trajectory
# starts from a position that matches the actual arm state.
WP_RETRY_SETTLE_TIMEOUT = 8.0         # s - raised from 5.0 to accommodate stricter threshold
WP_RETRY_SETTLE_VEL_THRESHOLD = 0.01  # rad/s - tightened from 0.02; wrist must be more still
WP_RETRY_SETTLE_STABLE_SAMPLES = 10   # consecutive readings below threshold (doubled from 5)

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

import threading
import matplotlib
matplotlib.use('Agg')  # non-interactive backend, safe for headless/ROS nodes
import matplotlib.pyplot as plt




class JointAngleRecorder(object):
  """
  Records left-arm joint angles (/robot/joint_states) and TCP Cartesian pose
  (/robot/limb/left/endpoint_state) with timestamps.
  Call mark_waypoint(name, target_pose) at each waypoint transition.
  Call plot_and_save(base_path) to write two PNGs:
    <base_path>              -- 7-panel joint angle plot
    <base_path>_tcp_pose.png -- 7-panel TCP pose plot (x,y,z,qx,qy,qz,qw) with target lines
  Orientation is stored and plotted as quaternion (qx, qy, qz, qw) throughout.
  """
  LEFT_JOINTS = ['left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2']
  TCP_TOPIC   = '/robot/limb/left/endpoint_state'

  def __init__(self, joint_topic=JOINT_STATES_TOPIC):
    self._lock      = threading.Lock()
    self._t0        = None
    self._recording = False

    # joint angle buffers
    self._ja_times  = []   # list of float (seconds relative to t0)
    self._ja_angles = []   # list of 7-element lists (radians)

    # commanded trajectory buffers (MoveIt plan points before execution)
    self._cmd_times  = []  # list of float (seconds relative to t0)
    self._cmd_angles = []  # list of 7-element lists (radians, NaN where joint not in plan)

    # TCP pose buffers
    self._tcp_times   = []  # list of float
    self._tcp_xyzxyzw = []  # list of [x, y, z, qx, qy, qz, qw]

    # event markers: list of (t_rel, wp_name, target_xyzxyzw_or_None)
    self._markers = []

    self._ja_sub = rospy.Subscriber(joint_topic, JointState, self._ja_cb, queue_size=200)

    self._tcp_available = False
    try:
      from baxter_core_msgs.msg import EndpointState as _ES
      self._tcp_sub = rospy.Subscriber(self.TCP_TOPIC, _ES, self._tcp_cb, queue_size=200)
      self._tcp_available = True
    except Exception as exc:
      rospy.logwarn("JointAngleRecorder: TCP pose unavailable (%s). Joint plot only.", exc)

  # --- helpers ---

  def _t_rel(self, t):
    """Return time relative to t0, setting t0 on first call. Must be called under lock."""
    if self._t0 is None:
      self._t0 = t
    return t - self._t0

  # --- subscribers ---

  def _ja_cb(self, msg):
    if not self._recording:
      return
    name_idx = {n: i for i, n in enumerate(msg.name)}
    if any(j not in name_idx for j in self.LEFT_JOINTS):
      return
    angles = [msg.position[name_idx[j]] for j in self.LEFT_JOINTS]
    t = msg.header.stamp.to_sec()
    with self._lock:
      self._ja_times.append(self._t_rel(t))
      self._ja_angles.append(angles)

  def _tcp_cb(self, msg):
    if not self._recording:
      return
    p = msg.pose.position
    o = msg.pose.orientation
    t = msg.header.stamp.to_sec()
    with self._lock:
      self._tcp_times.append(self._t_rel(t))
      self._tcp_xyzxyzw.append([p.x, p.y, p.z, o.x, o.y, o.z, o.w])

  # --- control ---

  def start(self):
    with self._lock:
      self._ja_times  = []
      self._ja_angles = []
      self._cmd_times  = []
      self._cmd_angles = []
      self._tcp_times   = []
      self._tcp_xyzxyzw = []
      self._markers   = []
      self._t0        = None
      self._recording = True

  def stop(self):
    with self._lock:
      self._recording = False

  def mark_waypoint(self, wp_name, target_pose=None):
    """Insert a named event marker. target_pose is a geometry_msgs/Pose or None."""
    t = rospy.Time.now().to_sec()
    target_xyzxyzw = None
    if target_pose is not None:
      p = target_pose.position
      o = target_pose.orientation
      target_xyzxyzw = [p.x, p.y, p.z, o.x, o.y, o.z, o.w]
    with self._lock:
      self._markers.append((self._t_rel(t), wp_name, target_xyzxyzw))

  def record_commanded_trajectory(self, plan):
    """
    Capture the joint positions from a MoveIt RobotTrajectory plan just before
    execution.  Each trajectory point's time_from_start is offset from
    rospy.Time.now() so commanded and actual angles share the same time axis.
    Call this immediately before execute_with_follow_joint_trajectory /
    execute_with_move_group so the wall-clock offset is accurate.
    """
    if not self._recording:
      return
    traj = plan.joint_trajectory
    if not traj.points:
      return

    traj_names = list(traj.joint_names)
    # Build index map: for each LEFT_JOINTS entry, find its column in the plan.
    idx_map = [traj_names.index(j) if j in traj_names else None
               for j in self.LEFT_JOINTS]

    exec_t = rospy.Time.now().to_sec()   # t=0 of this trajectory on the wall clock

    with self._lock:
      t0_rel = self._t_rel(exec_t)       # offset of exec start relative to recording start
      for pt in traj.points:
        t_rel = t0_rel + pt.time_from_start.to_sec()
        angles = [
          (pt.positions[ji] if (ji is not None and ji < len(pt.positions))
           else float('nan'))
          for ji in idx_map
        ]
        self._cmd_times.append(t_rel)
        self._cmd_angles.append(angles)

  # --- plotting ---

  def plot_and_save(self, save_path):
    with self._lock:
      ja_times  = list(self._ja_times)
      ja_angles = [list(a) for a in self._ja_angles]
      cmd_times   = list(self._cmd_times)
      cmd_angles  = [list(a) for a in self._cmd_angles]
      tcp_times   = list(self._tcp_times)
      tcp_xyzxyzw = [list(v) for v in self._tcp_xyzxyzw]
      markers     = list(self._markers)

    self._plot_joint_angles(ja_times, ja_angles, cmd_times, cmd_angles, markers, save_path)
    self._save_ja_csv(ja_times, ja_angles, cmd_times, cmd_angles, markers,
                      save_path.replace('.png', '.csv'))

    if self._tcp_available and len(tcp_times) >= 2:
      tcp_path = save_path.replace('.png', '_tcp_pose.png')
      self._plot_tcp_pose(tcp_times, tcp_xyzxyzw, markers, tcp_path)
      self._save_tcp_csv(tcp_times, tcp_xyzxyzw, markers,
                         save_path.replace('.png', '_tcp_pose.csv'))

  def _draw_waypoint_markers(self, axes, markers, t_data_end):
    """Vertical dashed lines + waypoint name labels on every axis."""
    for m_idx, (t_m, wp_name, _) in enumerate(markers):
      for ax_idx, ax in enumerate(axes):
        ymin, ymax = ax.get_ylim()
        ax.axvline(x=t_m, color='black', linewidth=0.8, linestyle='--', alpha=0.55)
        if ax_idx == 0:
          ax.text(t_m + max(t_data_end * 0.002, 0.05), ymax,
                  wp_name, rotation=90, fontsize=6,
                  va='top', ha='left', color='black', alpha=0.75)

  def _plot_joint_angles(self, times, angles, cmd_times, cmd_angles, markers, save_path):
    if len(times) < 2:
      rospy.logwarn("JointAngleRecorder: not enough joint data (%d samples).", len(times))
      return

    times_arr  = np.array(times)
    angles_arr = np.array(angles)   # (N, 7)

    has_cmd = len(cmd_times) >= 2
    if has_cmd:
      cmd_times_arr  = np.array(cmd_times)
      cmd_angles_arr = np.array(cmd_angles)  # (M, 7)

    fig, axes = plt.subplots(7, 1, figsize=(14, 16), sharex=True)
    has_cmd_label = ' | commanded = dashed black' if has_cmd else ''
    fig.suptitle('Left Arm Joint Angles vs Time\n'
                 'actual = solid%s' % has_cmd_label, fontsize=9)

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red',
              'tab:purple', 'tab:brown', 'tab:pink']

    for j, (ax, name, color) in enumerate(zip(axes, self.LEFT_JOINTS, colors)):
      ax.plot(times_arr, np.degrees(angles_arr[:, j]),
              color=color, linewidth=0.8, label='actual')
      if has_cmd:
        cmd_col = cmd_angles_arr[:, j]
        valid = ~np.isnan(cmd_col)
        if valid.any():
          ax.plot(cmd_times_arr[valid], np.degrees(cmd_col[valid]),
                  color='black', linewidth=1.0, linestyle='--', alpha=0.7,
                  label='commanded')
      ax.set_ylabel('%s\n(deg)' % name, fontsize=7)
      ax.grid(True, linewidth=0.4)

    # Legend on first axis only
    if has_cmd:
      legend_handles = [
        plt.Line2D([0], [0], color=colors[0], linewidth=0.8, label='actual'),
        plt.Line2D([0], [0], color='black', linewidth=1.0, linestyle='--', label='commanded'),
      ]
      axes[0].legend(handles=legend_handles, fontsize=7, loc='upper right')

    axes[-1].set_xlabel('Time (s)')
    for ax in axes:
      ax.autoscale(axis='x', tight=True)
    fig.canvas.draw()   # lock in ylims before drawing markers

    self._draw_waypoint_markers(list(axes), markers, times_arr[-1])

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    self._save_fig(fig, save_path, "joint angle")

  def _plot_tcp_pose(self, times, xyzxyzw, markers, save_path):
    """Plot TCP position (x,y,z) and orientation as quaternion (qx,qy,qz,qw)."""
    if len(times) < 2:
      rospy.logwarn("JointAngleRecorder: not enough TCP data (%d samples).", len(times))
      return

    times_arr   = np.array(times)
    xyzxyzw_arr = np.array(xyzxyzw)   # (N, 7): columns x,y,z,qx,qy,qz,qw

    row_labels = ['X (m)', 'Y (m)', 'Z (m)', 'Qx', 'Qy', 'Qz', 'Qw']
    row_colors = ['tab:blue', 'tab:orange', 'tab:green',
                  'tab:red',  'tab:purple', 'tab:brown', 'tab:pink']

    fig, axes = plt.subplots(7, 1, figsize=(14, 16), sharex=True)
    fig.suptitle('Left Arm TCP Cartesian Pose vs Time\n'
                 'actual = solid  |  target = dotted red  |  waypoint = dashed black\n'
                 'orientation as quaternion (qx, qy, qz, qw)',
                 fontsize=9)

    for i, (ax, label, color) in enumerate(zip(axes, row_labels, row_colors)):
      ax.plot(times_arr, xyzxyzw_arr[:, i], color=color, linewidth=0.8, label='actual')
      ax.set_ylabel(label, fontsize=7)
      ax.grid(True, linewidth=0.4)

    axes[-1].set_xlabel('Time (s)')
    for ax in axes:
      ax.autoscale(axis='x', tight=True)
    fig.canvas.draw()   # lock in ylims

    # Draw waypoint markers and target pose step lines
    t_end = times_arr[-1]
    for m_idx, (t_m, wp_name, target_xyzxyzw) in enumerate(markers):
      t_next = markers[m_idx + 1][0] if m_idx + 1 < len(markers) else t_end

      for ax_idx, ax in enumerate(axes):
        ymin, ymax = ax.get_ylim()
        ax.axvline(x=t_m, color='black', linewidth=0.8, linestyle='--', alpha=0.55)
        if ax_idx == 0:
          ax.text(t_m + max(t_end * 0.002, 0.05), ymax,
                  wp_name, rotation=90, fontsize=6,
                  va='top', ha='left', color='black', alpha=0.75)

        if target_xyzxyzw is not None:
          # target_xyzxyzw is [x, y, z, qx, qy, qz, qw] - no unit conversion needed
          ax.hlines(y=target_xyzxyzw[ax_idx], xmin=t_m, xmax=t_next,
                    colors='red', linewidths=1.4, linestyles='dotted', alpha=0.9)

    # Legend on the first axis only
    handles = [
      plt.Line2D([0], [0], color='tab:blue', linewidth=0.8, label='actual'),
      plt.Line2D([0], [0], color='red',      linewidth=1.4, linestyle='dotted', label='target'),
      plt.Line2D([0], [0], color='black',    linewidth=0.8, linestyle='--',     label='waypoint'),
    ]
    axes[0].legend(handles=handles, fontsize=7, loc='upper right')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    self._save_fig(fig, save_path, "TCP pose")

  def _waypoint_column(self, times, markers):
    """Return a list of waypoint name strings aligned to a time series."""
    labels = [''] * len(times)
    for m_idx, (t_m, wp_name, _) in enumerate(markers):
      t_next = markers[m_idx + 1][0] if m_idx + 1 < len(markers) else float('inf')
      for i, t in enumerate(times):
        if t_m <= t < t_next:
          labels[i] = wp_name
    return labels

  def _save_ja_csv(self, times, angles, cmd_times, cmd_angles, markers, save_path):
    if len(times) < 2:
      return
    try:
      data = {'time_s': times}
      angles_arr = np.array(angles)
      for j, name in enumerate(self.LEFT_JOINTS):
        data[name + '_deg'] = np.degrees(angles_arr[:, j]).tolist()
      data['waypoint'] = self._waypoint_column(times, markers)
      df = pd.DataFrame(data)
      df.to_csv(save_path, index=False)
      print("%sjoint angles CSV saved: \n%s%s%s \n" % (GREEN, RESET, save_path, RESET))
    except Exception as exc:
      rospy.logwarn("%sfailed to save joint angles CSV: \n%s%s%s \n" % (RED, RESET, exc, RESET))

    # Save commanded trajectory as a separate CSV for easy comparison
    if len(cmd_times) < 2:
      return
    try:
      cmd_path = save_path.replace('.csv', '_commanded.csv')
      cmd_data = {'time_s': cmd_times}
      cmd_arr = np.array(cmd_angles)
      for j, name in enumerate(self.LEFT_JOINTS):
        cmd_data[name + '_cmd_deg'] = np.degrees(cmd_arr[:, j]).tolist()
      cmd_data['waypoint'] = self._waypoint_column(cmd_times, markers)
      pd.DataFrame(cmd_data).to_csv(cmd_path, index=False)
      print("%scommanded angles CSV saved: \n%s%s%s\n" % (GREEN, RESET, cmd_path, RESET))
    except Exception as exc:
      rospy.logwarn("%sfailed to save commanded angles CSV: \n%s%s%s\n" % (RED, RESET, exc, RESET))

  def _save_tcp_csv(self, times, xyzxyzw, markers, save_path):
    if len(times) < 2:
      return
    try:
      arr = np.array(xyzxyzw)   # (N, 7): x, y, z, qx, qy, qz, qw
      data = {
        'time_s':   times,
        'x_m':      arr[:, 0].tolist(),
        'y_m':      arr[:, 1].tolist(),
        'z_m':      arr[:, 2].tolist(),
        'qx':       arr[:, 3].tolist(),
        'qy':       arr[:, 4].tolist(),
        'qz':       arr[:, 5].tolist(),
        'qw':       arr[:, 6].tolist(),
        'waypoint': self._waypoint_column(times, markers),
      }
      df = pd.DataFrame(data)
      df.to_csv(save_path, index=False)
      print("%sTCP pose CSV saved: \n%s%s%s\n" % (GREEN, RESET, save_path, RESET))
    except Exception as exc:
      rospy.logwarn("%sfailed to save TCP pose CSV: \n%s%s%s\n" % (RED, RESET, exc, RESET))

  def _save_fig(self, fig, path, label):
    try:
      fig.savefig(path, dpi=120)
      print("%s%s plot saved:\n%s%s%s\n" % (GREEN, label, RESET, path, RESET))
    except Exception as exc:
      rospy.logwarn("%sfailed to save %s plot: \n%s%s%s\n" % (RED, label, RESET, exc, RESET))
    finally:
      plt.close(fig)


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


def format_error_text(message):
  if message is None:
    return "unknown error"
  text = str(message).strip()
  return text if text else "unknown error"


def _fmt(v):
  """Format a float to 2 significant figures, or 'NA' if None / NaN."""
  try:
    if v is None:
      return 'NA'
    f = float(v)
    if math.isnan(f) or math.isinf(f):
      return 'NA'
    return '%.2g' % f
  except Exception:
    return 'NA'


def build_motion_result(wp_name, method, status, error=None):
  return {
      "wp_name": wp_name,
      "method": method,
      "status": status,
      "error": format_error_text(error) if error is not None else None,
  }


def extract_plan_trajectory(plan_result):
  if hasattr(plan_result, "joint_trajectory"):
    return plan_result

  if isinstance(plan_result, tuple):
    for item in plan_result:
      if hasattr(item, "joint_trajectory"):
        return item

  return None


def stretch_trajectory_timing(plan, time_scale):
  if time_scale is None or time_scale <= 1.0:
    return plan

  for pt in plan.joint_trajectory.points:
    pt.time_from_start = rospy.Duration.from_sec(pt.time_from_start.to_sec() * time_scale)
    if pt.velocities:
      pt.velocities = [v / time_scale for v in pt.velocities]
    if pt.accelerations:
      accel_scale = time_scale * time_scale
      pt.accelerations = [a / accel_scale for a in pt.accelerations]

  return plan


def enforce_joint_monotonicity(plan):
  """
  Post-process a Cartesian trajectory to remove IK-induced joint reversals.

  compute_cartesian_path solves IK independently at each TCP step, producing
  joint-space paths that can reverse direction (Type-A: wrong-direction start;
  Type-B: overshoot past the target then return).  Both appear as spurious
  oscillations in the recorded joint-angle plots.

  This function clips every intermediate trajectory point so each joint stays
  within [min(start_pos, end_pos), max(start_pos, end_pos)].  The first and
  last points are left unchanged so the arm still starts and ends at the
  correct positions.  Call this BEFORE retime_trajectory_for_execution so
  the velocity parameterizer sees the corrected positions.
  """
  traj = plan.joint_trajectory
  n_pts = len(traj.points)
  if n_pts < 3:
    return plan

  positions = [list(pt.positions) for pt in traj.points]
  n_joints = len(traj.joint_names)

  for j in range(n_joints):
    start_pos = positions[0][j]
    end_pos   = positions[-1][j]
    lo = min(start_pos, end_pos)
    hi = max(start_pos, end_pos)
    if hi - lo < 1e-4:   # joint is effectively stationary -- skip
      continue
    for i in range(1, n_pts - 1):
      if positions[i][j] < lo:
        positions[i][j] = lo
      elif positions[i][j] > hi:
        positions[i][j] = hi

  for i, pt in enumerate(traj.points):
    pt.positions = tuple(positions[i])

  return plan


def apply_approach_deceleration(plan,
                                decel_fraction=WP_APPROACH_DECEL_FRACTION,
                                final_vel_scale=WP_APPROACH_DECEL_VEL_SCALE):
  """
  Scales down velocity over the last decel_fraction of the trajectory so the
  arm approaches the waypoint at final_vel_scale of its peak speed.
  Time intervals are stretched proportionally to keep position/velocity consistent.
  This prevents controller overshoot and the oscillation it causes.
  """
  points = plan.joint_trajectory.points
  n = len(points)
  if n < 4:
    return plan

  decel_start = int(n * (1.0 - decel_fraction))
  if decel_start >= n - 1:
    decel_start = n - 2

  for i in range(decel_start + 1, n):
    progress = float(i - decel_start) / float(n - 1 - decel_start)  # 0.0 at decel_start+1 -> 1.0 at end
    vel_scale = 1.0 - progress * (1.0 - final_vel_scale)             # 1.0 -> final_vel_scale

    pt = points[i]
    prev_pt = points[i - 1]

    # Stretch the time interval by 1/vel_scale (slower speed = more time for same distance)
    orig_dt = pt.time_from_start.to_sec() - prev_pt.time_from_start.to_sec()
    if orig_dt > 0.0 and vel_scale > 1e-3:
      new_dt = orig_dt / vel_scale
      pt.time_from_start = rospy.Duration.from_sec(prev_pt.time_from_start.to_sec() + new_dt)

    if pt.velocities:
      pt.velocities = [v * vel_scale for v in pt.velocities]
    if pt.accelerations:
      pt.accelerations = [a * vel_scale for a in pt.accelerations]

  # Force the final point to zero velocity/acceleration so the arm arrives fully
  # stopped rather than coasting in at final_vel_scale speed.  This is the primary
  # fix for wrist overshoot: a non-zero terminal velocity causes the PID to
  # overshoot the orientation target and ring down.
  last_pt = points[-1]
  if last_pt.velocities:
    last_pt.velocities = [0.0] * len(last_pt.velocities)
  if last_pt.accelerations:
    last_pt.accelerations = [0.0] * len(last_pt.accelerations)

  return plan


def retime_trajectory_for_execution(group, plan,
                                    velocity_scale=WP_TCP_VEL,
                                    acceleration_scale=WP_TCP_ACCEL,
                                    time_stretch=WP_TRAJECTORY_TIME_STRETCH):
  try:
    plan = group.retime_trajectory(
        group.get_current_state(),
        plan,
        velocity_scale,
        acceleration_scale
    )
  except TypeError:
    plan = group.retime_trajectory(group.get_current_state(), plan, velocity_scale)
  except Exception as exc:
    rospy.logwarn("Retime failed: %s. Executing with original timing.", exc)
  return stretch_trajectory_timing(plan, time_stretch)


def get_current_joint_goal_max_error(group, joint_goal, joint_names):
  cur_names = list(group.get_active_joints())
  cur_vals = group.get_current_joint_values()
  cur_by_name = dict(zip(cur_names, cur_vals))
  missing = [name for name in joint_names if name not in cur_by_name]
  if missing:
    raise ValueError("current joint state missing joints: %s" % missing)
  err = [abs(cur_by_name[name] - joint_goal[name]) for name in joint_names]
  return max(err) if err else 0.0


def wait_for_joint_goal(group, joint_goal, joint_names,
                        tolerance, timeout_sec=WP_SETTLE_TIMEOUT,
                        poll_sec=WP_SETTLE_POLL_SECS,
                        stable_samples=WP_SETTLE_STABLE_SAMPLES):
  start_wall = time.time()
  stable_hits = 0
  last_max_err = None

  while not rospy.is_shutdown() and (time.time() - start_wall) < timeout_sec:
    try:
      last_max_err = get_current_joint_goal_max_error(group, joint_goal, joint_names)
    except Exception as exc:
      return False, None, "failed to read joint goal error: %s" % exc

    if last_max_err <= tolerance:
      stable_hits += 1
      if stable_hits >= stable_samples:
        return True, last_max_err, None
    else:
      stable_hits = 0

    rospy.sleep(poll_sec)

  if last_max_err is None:
    return False, None, "joint goal wait timed out without samples"

  return (
      False,
      last_max_err,
      "joint goal did not settle (max_joint_err=%.4frad after %.1fs)" % (
          last_max_err, timeout_sec
      )
  )


def get_current_pose_errors(group, target_pose):
  cur_pose = group.get_current_pose().pose
  pos_err = pose_position_error(cur_pose, target_pose)
  quat_err = pose_orientation_error_rad(cur_pose, target_pose)
  return cur_pose, pos_err, quat_err


def wait_for_pose_goal(group, target_pose,
                       pos_tol, quat_tol,
                       timeout_sec=WP_SETTLE_TIMEOUT,
                       poll_sec=WP_SETTLE_POLL_SECS,
                       stable_samples=WP_SETTLE_STABLE_SAMPLES):
  start_wall = time.time()
  stable_hits = 0
  last_pos_err = None
  last_quat_err = None

  while not rospy.is_shutdown() and (time.time() - start_wall) < timeout_sec:
    try:
      _, last_pos_err, last_quat_err = get_current_pose_errors(group, target_pose)
    except Exception as exc:
      return False, None, None, "failed to read current pose: %s" % exc

    if last_pos_err <= pos_tol and last_quat_err <= quat_tol:
      stable_hits += 1
      if stable_hits >= stable_samples:
        return True, last_pos_err, last_quat_err, None
    else:
      stable_hits = 0

    rospy.sleep(poll_sec)

  if last_pos_err is None or last_quat_err is None:
    return False, None, None, "pose goal wait timed out without samples"

  return (
      False,
      last_pos_err,
      last_quat_err,
      "pose goal did not settle (pos_err=%.4fm quat_err=%.4f after %.1fs)" % (
          last_pos_err, last_quat_err, timeout_sec
      )
  )


def wait_for_arm_to_stop(timeout_sec=WP_RETRY_SETTLE_TIMEOUT,
                         vel_threshold=WP_RETRY_SETTLE_VEL_THRESHOLD,
                         stable_samples=WP_RETRY_SETTLE_STABLE_SAMPLES,
                         poll_sec=0.1):
  """Block until all joint velocities have been below vel_threshold for stable_samples
  consecutive readings, or until timeout_sec elapses.  Call this after group.stop() so
  that new trajectories are never sent into a physically-moving arm.
  Returns True if the arm stopped in time, False on timeout."""
  start = time.time()
  stable_hits = 0
  msg_holder = [None]

  def _cb(msg):
    msg_holder[0] = msg

  sub = rospy.Subscriber(JOINT_STATES_TOPIC, JointState, _cb, queue_size=1)
  try:
    while not rospy.is_shutdown() and (time.time() - start) < timeout_sec:
      msg = msg_holder[0]
      if msg is not None and len(msg.velocity) > 0:
        max_vel = max(abs(v) for v in msg.velocity)
        if max_vel < vel_threshold:
          stable_hits += 1
          if stable_hits >= stable_samples:
            return True
        else:
          stable_hits = 0
      rospy.sleep(poll_sec)
  finally:
    try:
      sub.unregister()
    except Exception:
      pass
  return False




def execute_with_follow_joint_trajectory(client, plan):
  points = len(plan.joint_trajectory.points)
  if points == 0:
    rospy.logerr("Trajectory has zero points; skipping execution.")
    return False, "trajectory has zero points"

  goal = FollowJointTrajectoryGoal()
  goal.trajectory = plan.joint_trajectory
  goal.goal_time_tolerance = rospy.Duration(WP_GOAL_REACH_TIME_TOL)

  client.send_goal(goal)
  finished = client.wait_for_result(rospy.Duration(FJT_EXEC_WAIT_TIMEOUT)) # type: ignore
  if not finished:
    client.cancel_goal()
    rospy.logerr("Trajectory action timeout after %.1fs.", FJT_EXEC_WAIT_TIMEOUT)
    return False, "trajectory action timeout after %.1fs" % FJT_EXEC_WAIT_TIMEOUT

  state = client.get_state()
  result = client.get_result()
  if state != GoalStatus.SUCCEEDED:
    code = getattr(result, 'error_code', None)
    text = getattr(result, 'error_string', '')
    error_msg = "trajectory action failed (state=%s error_code=%s error_string='%s')" % (
        state, code, text
    )
    rospy.logerr(
        "Trajectory action failed (state=%s error_code=%s error_string='%s').",
        state, code, text
    )
    return False, error_msg

  return True, None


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
    return False, "trajectory has zero points"

  try:
    success = group.execute(plan, wait=True)
  except TypeError:
    # Backward compatibility with older MoveIt Python API signatures.
    success = group.execute(plan)
  except Exception as exc:
    rospy.logerr("MoveIt execute() failed: %s", exc)
    return False, "MoveIt execute() failed: %s" % exc

  if success is False:
    rospy.logerr("MoveIt execute() returned failure.")
    return False, "MoveIt execute() returned failure"

  return True, None


def _robot_state_from_traj_end(plan):
  """Build a MoveIt RobotState seeded from the last point of a trajectory.
  Used to chain precomputed plans without touching the noisy physical state."""
  from moveit_msgs.msg import RobotState as _RS
  traj = plan.joint_trajectory
  last_pt = traj.points[-1]
  rs = _RS()
  rs.joint_state.name     = list(traj.joint_names)
  rs.joint_state.position = list(last_pt.positions)
  rs.joint_state.velocity = [0.0] * len(last_pt.positions)
  return rs




# ----------------------------------------------------- waypoint manipulation class
class manipulation_manager(object): # manipulation manager
  def __init__(self):
    # ------------------------------------------- General
    self._joint_vel = WP_JOINT_VEL
    self._joint_accuracy = WP_MOVEIT_JOINTANGLE_TOL
    self._joint_names = jointangle_labels
    self._arm = LIMB
    self._init_state = False # Placeholder, original functionality removed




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
    except Exception as exc:
      rospy.logwarn("Unable to set planner_id to RRTConnectkConfigDefault: %s", exc)
    self.group.set_goal_joint_tolerance(WP_MOVEIT_JOINTANGLE_TOL)
    self.group.set_goal_position_tolerance(WP_POSE_TOL)
    self.group.set_goal_orientation_tolerance(WP_QUAT_TOL)
    self.group.set_max_velocity_scaling_factor(WP_TCP_VEL)
    self.group.set_max_acceleration_scaling_factor(WP_TCP_ACCEL)
    self.active_joints = list(self.group.get_active_joints())

    if TRAJ_POINT_EFFORT is None:
      rospy.loginfo("Trajectory effort override: disabled (planner/controller default).")
    else:
      rospy.loginfo("Trajectory effort override: %s", str(TRAJ_POINT_EFFORT))
    if not AVOID_COLLISIONS:
      rospy.logwarn("Cartesian planning is running with collision checks disabled.")

    # end of init

  def clean_shutdown(self):
    print("\nCleaning up.")
    # Stop the MoveGroup commander first so the arm is not mid-trajectory.
    try:
      self.group.stop()
    except Exception:
      pass
    # Cancel any outstanding FollowJointTrajectory goals and then sleep briefly.
    # Without this, the action client's feedback subscriber thread calls socket.close()
    # after ROS has already set socket=None, producing an AttributeError traceback
    # (Python 2.7 / ROS Melodic race condition in tcpros_base.py).
    # Sleeping 0.5s gives the feedback thread time to finish its current receive cycle
    # before rospy tears down the connection.
    try:
      self.traj_client.cancel_all_goals()
      rospy.sleep(0.5)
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
      return 5
    return

  def mov_wp_jointangles(self, wp, stk_len=1, wp_idx=0, recorder=None):
    method = "joint angle"
    fallback_allowed = True

    for i in range(CHECK_ROB_STATUS_ATTEMPT_MAX):
      if self.check_rob_status() is None:
        break
      rospy.logwarn("check_rob_status failed. Retrying... (%d/%d)", i + 1, CHECK_ROB_STATUS_ATTEMPT_MAX)
      if i == CHECK_ROB_STATUS_ATTEMPT_MAX - 1:
        error_msg = "bad robot state after %d attempts" % CHECK_ROB_STATUS_ATTEMPT_MAX
        rospy.logerr("Aborting joint-angle move due to %s.", error_msg)
        return build_motion_result(wp.wp_name, method, "failed", error_msg)
      rospy.sleep(CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS)

    try:
      target_by_name = dict((str(name), float(val)) for name, val in zip(wp.ja_labels, wp.ja_esw02))
    except Exception as exc:
      rospy.logwarn("Could not build named joint target from waypoint '%s': %s", wp.wp_name, exc)
      target_by_name = dict((name, float(val)) for name, val in zip(jointangle_labels, wp.jointangles))

    try:
      active_joints = list(getattr(self, "active_joints", []))
      if not active_joints:
        active_joints = list(self.group.get_active_joints())
        self.active_joints = list(active_joints)
    except Exception as exc:
      rospy.logerr("Could not query active joints for '%s': %s", wp.wp_name, exc)
      return build_motion_result(wp.wp_name, method, "failed", exc)

    missing = [name for name in active_joints if name not in target_by_name]
    if missing:
      error_msg = "joint target missing active joints: %s" % missing
      rospy.logerr("Waypoint '%s' %s", wp.wp_name, error_msg)
      return build_motion_result(wp.wp_name, method, "failed", error_msg)

    joint_goal = dict((name, target_by_name[name]) for name in active_joints)
    ordered_goal = [joint_goal[name] for name in active_joints]

    # --- TCP pose pre-check (three tiers, consistent with mov_wp_moveit) ------
    try:
      _, pos_err, quat_err = get_current_pose_errors(self.group, wp.pose)
      if pos_err < WP_POSE_TOL and quat_err < WP_QUAT_TOL:
        print("[1386]>%s[wp/stk:%s/%s]>%s[%s:reached via %s]>%s[pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx + 1).zfill(2), str(stk_len).zfill(2), CYAN, wp.wp_name, method, YELLOW, _fmt(pos_err), _fmt(quat_err), RESET))
        return build_motion_result(wp.wp_name, method, "reached")
      if pos_err < WP_POSE_PRECHECK_TOL and quat_err < WP_QUAT_PRECHECK_TOL:
        # TCP is close but outside the strict window.  OMPL would produce a
        # near-zero trajectory that it may immediately reject (start ~= goal).
        # Go straight to the Cartesian fallback which handles this correctly.
        print("[1393]>%s[wp/stk:%s/%s]>%s[%s:pre-check -- skipping OMPL]>%s[pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx + 1).zfill(2), str(stk_len).zfill(2), CYAN, wp.wp_name, YELLOW, _fmt(pos_err), _fmt(quat_err), RESET))
        if fallback_allowed:
          return self.mov_wp_moveit(wp, stk_len, wp_idx, None, jump_threshold=JUMP_THRESHOLD_INIT_FALLBACK, recorder=recorder)
        return build_motion_result(wp.wp_name, method, "failed", "within pre-check tolerance but no fallback")
    except Exception as exc:
      rospy.logwarn("Could not read TCP pose for pre-check of '%s': %s", wp.wp_name, exc)
    # --- joint-space already-reached fallback (if pose read failed) -----------
    try:
      max_joint_err = get_current_joint_goal_max_error(self.group, joint_goal, active_joints)
      if max_joint_err <= self._joint_accuracy:
        print("[1404]>%s[wp/stk:%s/%s]>%s[%s:reached via %s]>%s[max_joint_err=%s rad]%s" % (
            GREEN, str(wp_idx + 1).zfill(2), str(stk_len).zfill(2), CYAN, wp.wp_name, method, YELLOW, _fmt(max_joint_err), RESET))
        return build_motion_result(wp.wp_name, method, "reached")
    except Exception as exc:
      rospy.logwarn("Could not evaluate current joint error for '%s': %s", wp.wp_name, exc)

    move_wp_ja_attempt_max = 3
    last_error = None
    for attempt_idx in range(move_wp_ja_attempt_max):
      points = 0
      exec_error = None
      try:
        self.group.stop()
        self.group.clear_pose_targets()
        try:
          self.group.clear_path_constraints()
        except Exception:
          pass

        if attempt_idx > 0:
          rospy.sleep(0.5)

        self.group.set_start_state_to_current_state()
        self.group.set_joint_value_target(joint_goal)
        t_plan_start = time.time()
        plan_result = self.group.plan()
        t_plan_dur = time.time() - t_plan_start
        plan = extract_plan_trajectory(plan_result)
        if plan is None:
          last_error = "joint planner did not return a RobotTrajectory"
          rospy.logwarn("Joint plan '%s' attempt %d/%d: %s", wp.wp_name, attempt_idx + 1, move_wp_ja_attempt_max, last_error)
          continue

        points = len(plan.joint_trajectory.points)
        if points == 0:
          # Instant failure (<0.5s) means OMPL rejected the start/goal state immediately
          # (typically self-collision in MoveIt's mesh geometry vs Gazebo's physical
          # state).  Retrying is pointless -- break and fall back to Cartesian.
          if t_plan_dur < 0.5:
            last_error = "no motion plan found (instant rejection in %.2fs -- likely start-state self-collision)" % t_plan_dur
            rospy.logwarn(
                "Joint plan '%s' attempt %d/%d: instant rejection in %.2fs. "
                "MoveIt collision checker may see self-collision at current joint state "
                "(Gazebo physics noise vs mesh geometry). Skipping retries.",
                wp.wp_name, attempt_idx + 1, move_wp_ja_attempt_max, t_plan_dur)
            break
          last_error = "no motion plan found"
          continue

        plan = retime_trajectory_for_execution(self.group, plan)
        plan = apply_effort_override(plan, TRAJ_POINT_EFFORT)

        # Line 1: planning result, printed before execution.
        try:
          _, pre_pos_err, pre_quat_err = get_current_pose_errors(self.group, wp.pose)
        except Exception:
          pre_pos_err, pre_quat_err = float('nan'), float('nan')
        print("[1461]>%s[wp/stk:%s/%s]>%s[%s:%s/%s]>%s[frac=NA pts=%d pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx + 1).zfill(2), str(stk_len).zfill(2), CYAN, wp.wp_name, str(attempt_idx + 1), str(move_wp_ja_attempt_max),
            YELLOW, points, _fmt(pre_pos_err), _fmt(pre_quat_err), RESET))

        if recorder is not None:
          recorder.record_commanded_trajectory(plan)
        if self.use_fjt:
          ok, exec_error = execute_with_follow_joint_trajectory(self.traj_client, plan)
        else:
          ok, exec_error = execute_with_move_group(self.group, plan)
        if ok is False:
          last_error = exec_error or "joint-target execution returned failure"
          continue

        settled, max_joint_err, wait_error = wait_for_joint_goal(
            self.group,
            joint_goal,
            active_joints,
            self._joint_accuracy
        )
        if settled:
          rospy.sleep(WP_SLEEP_SECS)
          # Line 2: post-settle result.
          try:
            _, post_pos_err, post_quat_err = get_current_pose_errors(self.group, wp.pose)
          except Exception:
            post_pos_err, post_quat_err = float('nan'), float('nan')
          print("[1488]>%s[wp/stk:%s/%s]>%s[%s:reached via %s]>%s[frac=NA pts=%d pos_err=%sm quat_err=%s]%s" % (
              GREEN, str(wp_idx + 1).zfill(2), str(stk_len).zfill(2), CYAN, wp.wp_name, method,
              YELLOW, points, _fmt(post_pos_err), _fmt(post_quat_err), RESET))
          return build_motion_result(wp.wp_name, method, "reached")

        last_error = wait_error or (
            "joint goal did not settle (max_joint_err=%s)" % format_error_text(max_joint_err)
        )
        rospy.logwarn(
            "Joint goal '%s' did not settle on attempt %d/%d: %s",
            wp.wp_name, attempt_idx + 1, move_wp_ja_attempt_max, last_error
        )
      except Exception as exc:
        last_error = "joint planning/execution raised: %s" % exc
        rospy.logwarn("Joint planning/execution raised for '%s' attempt %d/%d: %s", wp.wp_name, attempt_idx + 1, move_wp_ja_attempt_max, exc)
      finally:
        try:
          self.group.stop()
        except Exception:
          pass
        try:
          self.group.clear_pose_targets()
        except Exception:
          pass
        try:
          self.group.clear_path_constraints()
        except Exception:
          pass

      rospy.logwarn(
          "Joint MoveIt failed for waypoint '%s' attempt %d/%d (plan points=%d error=%s).",
          wp.wp_name, attempt_idx + 1, move_wp_ja_attempt_max, points, format_error_text(last_error)
      )

    if fallback_allowed:
      rospy.logwarn(
          "Joint-target MoveIt failed for waypoint '%s' (last_error=%s). "
          "Falling back to Cartesian (compute_cartesian_path) which bypasses "
          "OMPL start-state collision validation.",
          wp.wp_name, format_error_text(last_error)
      )
      return self.mov_wp_moveit(wp, stk_len, wp_idx, None, jump_threshold=JUMP_THRESHOLD_INIT_FALLBACK, recorder=recorder)

    return build_motion_result(wp.wp_name, method, "failed", last_error or "joint-target MoveIt failed")

  def mov_wp_moveit(self, wp, stk_len, wp_idx, dbgr, jump_threshold=JUMP_THRESHOLD, recorder=None):
    method = "moveit"

    for i in range(CHECK_ROB_STATUS_ATTEMPT_MAX):
        if self.check_rob_status() is None:
            break
        rospy.logwarn("check_rob_status failed. Retrying... (%d/%d)", i + 1, CHECK_ROB_STATUS_ATTEMPT_MAX)
        if i == CHECK_ROB_STATUS_ATTEMPT_MAX - 1:
            error_msg = "bad robot state after %d attempts" % CHECK_ROB_STATUS_ATTEMPT_MAX
            rospy.logerr("Aborting mov_wp_moveit due to %s.", error_msg)
            return build_motion_result(wp.wp_name, method, "failed", error_msg)
        rospy.sleep(CHECK_ROB_STATUS_ATTEMPT_SLEEP_SECS)

    wp_name = wp.wp_name
    tar_pose = wp.pose
    last_error = None

    # Ensure the arm is stopped before we begin planning. If a previous trajectory
    # left the arm coasting, this prevents it from drifting while we compute a plan.
    try:
      self.group.stop()
      self.group.clear_pose_targets()
      self.group.clear_path_constraints()
    except Exception:
      pass

    for at in range(WP_MOVEIT_ATTEMPT_MAX):
      # On retries: stop the arm and wait for joint velocities to reach near-zero before
      # replanning.  Sending a new trajectory into a physically-moving arm injects energy
      # each iteration and is the primary driver of oscillation buildup.
      if at > 0:
        try:
          self.group.stop()
          self.group.clear_pose_targets()
          self.group.clear_path_constraints()
        except Exception:
          pass
        arm_stopped = wait_for_arm_to_stop()
        rospy.logwarn(
            "Waypoint '%s' retry %d/%d: %s before replanning.",
            wp_name, at + 1, WP_MOVEIT_ATTEMPT_MAX,
            "arm physically stopped" if arm_stopped
            else "arm did not stop within %.1fs - replanning anyway" % WP_RETRY_SETTLE_TIMEOUT
        )

      try:
        try:
          _, pos_err, quat_err = get_current_pose_errors(self.group, tar_pose)
        except Exception as exc:
          last_error = "failed to read current pose: %s" % exc
          rospy.logerr("Failed to read current pose for '%s': %s", wp_name, exc)
          continue

        if pos_err < WP_POSE_TOL and quat_err < WP_QUAT_TOL:
          print("[1587]>%s[wp/stk:%s/%s]>%s[%s:reached via %s]>%s[pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, method, YELLOW, _fmt(pos_err), _fmt(quat_err), RESET))
          return build_motion_result(wp_name, method, "reached")

        if pos_err < WP_POSE_PRECHECK_TOL and quat_err < WP_QUAT_PRECHECK_TOL:
          # TCP is close but outside the strict window.  A near-zero Cartesian
          # trajectory can cause controller oscillation or instant rejection
          # (start ~= goal).  Declare reached and skip planning.
          print("[1595]>%s[wp/stk:%s/%s]>%s[%s:pre-check -- reached via %s]>%s[pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, method, YELLOW, _fmt(pos_err), _fmt(quat_err), RESET))
          return build_motion_result(wp_name, method, "reached")

        try:
          self.group.set_start_state_to_current_state()
          t_cart_start = time.time()
          plan, fraction = self.group.compute_cartesian_path(
              [tar_pose],
              TCP_STEP_RESOLUTION,
              jump_threshold,
              AVOID_COLLISIONS
          )
          t_cart_dur = time.time() - t_cart_start
        except Exception as exc:
          last_error = "Cartesian planning raised: %s" % exc
          rospy.logerr("Cartesian planning failed for '%s': %s", wp_name, exc)
          continue

        points = len(plan.joint_trajectory.points)

        print("[1616]>%s[wp/stk:%s/%s]>%s[%s:%s/%s]>%s[frac=%s pts=%d pos_err=%sm quat_err=%s]%s" % (
            GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, str(at+1), str(WP_MOVEIT_ATTEMPT_MAX), YELLOW, _fmt(fraction), points, _fmt(pos_err), _fmt(quat_err), RESET))

        if fraction < CARTESIAN_FRACTION_REQUIRED:
          last_error = "incomplete Cartesian plan (fraction=%.3f)" % fraction
          # Instant failure (<0.5s with zero fraction) indicates IK couldn't solve a
          # single step -- typically the start state is in self-collision in MoveIt's
          # mesh geometry (Gazebo physics noise vs URDF collision bodies).  The SRDF
          # self-collision matrix may be missing the offending link pair at this
          # waypoint configuration.  Retrying is pointless in this case.
          if t_cart_dur < 0.5 and fraction == 0.0:
            rospy.logerr(
                RED + "Cartesian plan for '%s' instant rejection in %.2fs "
                "(fraction=0.0, pts=%d). Likely start-state self-collision -- "
                "check/regenerate SRDF collision matrix. Skipping retries." + RESET,
                wp_name, t_cart_dur, points)
            last_error = "instant Cartesian rejection in %.2fs (fraction=0.0) -- likely start-state self-collision" % t_cart_dur
            break
          rospy.logerr(RED + "Cartesian plan for '%s' incomplete (fraction=%.3f, %.2fs). Arm held still." + RESET,
                       wp_name, fraction, t_cart_dur)
          continue

        if points == 0:
          last_error = "no trajectory points"
          rospy.logerr("No trajectory points for '%s'. Arm held still.", wp_name)
          continue

        # Clip IK-induced reversals, then retime, decelerate, effort override.
        plan = enforce_joint_monotonicity(plan)
        plan = retime_trajectory_for_execution(self.group, plan)
        plan = apply_approach_deceleration(plan)
        plan = apply_effort_override(plan, TRAJ_POINT_EFFORT)

        if recorder is not None:
          recorder.record_commanded_trajectory(plan)

        if self.use_fjt:
          ok, exec_error = execute_with_follow_joint_trajectory(self.traj_client, plan)
        else:
          ok, exec_error = execute_with_move_group(self.group, plan)

        if ok is False:
          last_error = exec_error or "controller execution failed"
          rospy.logerr("Controller execution failed at waypoint '%s': %s", wp_name, last_error)
          continue

        settled, pos_err, quat_err, wait_error = wait_for_pose_goal(
            self.group,
            tar_pose,
            WP_POSE_TOL,
            WP_QUAT_TOL
        )
        if settled:
          rospy.sleep(WP_SLEEP_SECS)
          # Line 2: post-settle result with same frac/pts as Line 1.
          print("[1671]>%s[wp/stk:%s/%s]>%s[%s:reached via %s]>%s[frac=%s pts=%d pos_err=%sm quat_err=%s]%s" % (
              GREEN, str(wp_idx+1).zfill(2), str(stk_len).zfill(2), CYAN, wp_name, method,
              YELLOW, _fmt(fraction), points, _fmt(pos_err), _fmt(quat_err), RESET))
          return build_motion_result(wp_name, method, "reached")

        last_error = wait_error or (
            "pose goal did not settle (pos_err=%s quat_err=%s)" % (
                format_error_text(pos_err),
                format_error_text(quat_err)
            )
        )
        rospy.logwarn(
            "Waypoint '%s' did not settle on attempt %d/%d: %s",
            wp_name, at + 1, WP_MOVEIT_ATTEMPT_MAX, last_error
        )

      except Exception as exc:
        last_error = "planning/execution raised: %s" % exc
        rospy.logwarn("Unexpected exception for waypoint '%s' attempt %d/%d: %s",
                      wp_name, at + 1, WP_MOVEIT_ATTEMPT_MAX, exc)
      finally:
        # Always stop the arm at the end of each attempt, whether the attempt
        # succeeded, failed, or raised an exception.
        try:
          self.group.stop()
        except Exception:
          pass
        try:
          self.group.clear_pose_targets()
        except Exception:
          pass
        try:
          self.group.clear_path_constraints()
        except Exception:
          pass

      rospy.logwarn("Waypoint '%s' attempt %d/%d failed: %s",
                    wp_name, at + 1, WP_MOVEIT_ATTEMPT_MAX, format_error_text(last_error))

    return build_motion_result(wp_name, method, "failed", last_error or "MoveIt did not reach waypoint")
    # end of mov_wp_moveit()

  def precompute_wp_trajectories(self, wp_stack):
    """
    Plan every waypoint transition upfront using joint-space OMPL with extended
    planning time and collision avoidance for smooth, safe trajectories.

    Seed strategy:
      - wp_stack[1] (first waypoint after init): start state = current physical
        arm state (arm is at init_pose), goal = sim joint angles from CSV.
      - wp_stack[i] i>1: start state = kinematic end of the previous plan so
        OMPL chains transitions without touching the noisy physical state.

    Returns (plans, error_msg).
      plans     -- list of (wp_name, retimed_plan) aligned with wp_stack[1:],
                   or None on failure.
      error_msg -- None on success, string on failure.
    """
    plans = []
    n = len(wp_stack)
    rospy.loginfo(
        "Precomputing %d joint-space trajectories "
        "(planning_time=%.1fs, attempts=%d, avoid_collisions=%s)...",
        n - 1, PRECOMPUTE_PLANNING_TIME_SECS, PRECOMPUTE_PLANNING_ATTEMPTS, True)

    # Snapshot the full robot joint state once so every start state we build
    # covers ALL joints (right arm, torso, head, etc.).  A partial RobotState
    # with only the 7 left-arm joints causes MoveIt to zero the unspecified
    # joints, placing the right arm in collision and triggering instant rejection.
    from moveit_msgs.msg import RobotState as _RS
    _full_js_name = None
    _full_js_pos  = None
    try:
      _fjs = rospy.wait_for_message(JOINT_STATES_TOPIC, JointState, timeout=3.0)
      _full_js_name = list(_fjs.name)
      _full_js_pos  = list(_fjs.position)
      rospy.loginfo("Precompute: full joint-state snapshot (%d joints).", len(_full_js_name))
    except Exception as _e_js:
      rospy.logwarn(
          "Precompute: could not read full joint state (%s). "
          "Start states will be partial -- instant collision rejection may occur.", _e_js)

    def _make_full_rs(joint_overrides):
      """Full RobotState: snapshot joints patched with the supplied overrides."""
      rs = _RS()
      if _full_js_name is not None:
        name_list = list(_full_js_name)
        pos_list  = list(_full_js_pos)
        vel_list  = [0.0] * len(pos_list)
        for jname, jval in joint_overrides.items():
          if jname in name_list:
            idx = name_list.index(jname)
            pos_list[idx] = float(jval)
            vel_list[idx] = 0.0
          else:
            name_list.append(jname)
            pos_list.append(float(jval))
            vel_list.append(0.0)
        rs.joint_state.name     = name_list
        rs.joint_state.position = pos_list
        rs.joint_state.velocity = vel_list
      else:
        rs.joint_state.name     = list(joint_overrides.keys())
        rs.joint_state.position = [float(v) for v in joint_overrides.values()]
        rs.joint_state.velocity = [0.0] * len(joint_overrides)
      return rs

    # Temporarily raise planning resources for better solution quality.
    orig_planning_time = self.group.get_planning_time()
    self.group.set_planning_time(PRECOMPUTE_PLANNING_TIME_SECS)
    self.group.set_num_planning_attempts(PRECOMPUTE_PLANNING_ATTEMPTS)

    try:
      for i in range(1, n):
        wp = wp_stack[i]
        wp_name = getattr(wp, 'wp_name', str(wp))

        # Seed: first waypoint starts from init_pose sim joint config;
        # subsequent waypoints chain from the kinematic end of the previous plan.
        # Both cases use the full robot state (all joints) so MoveIt's collision
        # checker has a complete picture and does not zero unspecified joints.
        if i == 1:
          init_wp = wp_stack[0]
          try:
            init_by_name = dict(zip(init_wp.ja_labels, init_wp.ja_esw02))
          except Exception:
            init_by_name = dict(zip(jointangle_labels, init_wp.jointangles))
          self.group.set_start_state(_make_full_rs(init_by_name))
          rospy.loginfo("Precompute seed [%d/%d] '%s': init_pose sim joint config (full state).",
                        i, n - 1, wp_name)
        else:
          prev_traj = plans[-1][1].joint_trajectory
          prev_end  = dict(zip(prev_traj.joint_names,
                               prev_traj.points[-1].positions))
          self.group.set_start_state(_make_full_rs(prev_end))
          rospy.loginfo("Precompute seed [%d/%d] '%s': end of previous plan ('%s') (full state).",
                        i, n - 1, wp_name, plans[-1][0])

        # Goal: sim joint angles from the waypoint CSV (ja_labels order).
        try:
          target_by_name = dict(zip(wp.ja_labels, wp.ja_esw02))
        except Exception:
          target_by_name = dict(zip(jointangle_labels, wp.jointangles))

        active_joints = list(self.active_joints)
        missing = [j for j in active_joints if j not in target_by_name]
        if missing:
          return None, "Waypoint '%s' missing joints: %s" % (wp_name, missing)
        joint_goal = {j: target_by_name[j] for j in active_joints}

        plan = None
        last_error = None
        for attempt in range(PRECOMPUTE_PLANNING_ATTEMPTS):
          try:
            self.group.clear_pose_targets()
            try:
              self.group.clear_path_constraints()
            except Exception:
              pass
            self.group.set_joint_value_target(joint_goal)
            plan_result = self.group.plan()
            plan = extract_plan_trajectory(plan_result)
          except Exception as exc:
            last_error = str(exc)
            plan = None
          if plan is not None and len(plan.joint_trajectory.points) > 0:
            break
          last_error = last_error or (
              "no plan found (attempt %d/%d)" % (attempt + 1, PRECOMPUTE_PLANNING_ATTEMPTS))
          rospy.logwarn("Precompute '%s' attempt %d/%d: %s",
                        wp_name, attempt + 1, PRECOMPUTE_PLANNING_ATTEMPTS, last_error)

        if plan is None or len(plan.joint_trajectory.points) == 0:
          return None, "Failed to precompute '%s': %s" % (wp_name, last_error)

        # Post-process: remove IK reversals, retime, decelerate approach, effort.
        plan = enforce_joint_monotonicity(plan)
        plan = retime_trajectory_for_execution(self.group, plan)
        plan = apply_approach_deceleration(plan)
        plan = apply_effort_override(plan, TRAJ_POINT_EFFORT)

        # Force zero velocity/acceleration at the final point for clean stops.
        last_pt = plan.joint_trajectory.points[-1]
        if last_pt.velocities:
          last_pt.velocities = [0.0] * len(last_pt.velocities)
        if last_pt.accelerations:
          last_pt.accelerations = [0.0] * len(last_pt.accelerations)

        plans.append((wp_name, plan))
        rospy.loginfo("Precomputed '%s': %d pts, duration=%.2fs",
                      wp_name, len(plan.joint_trajectory.points),
                      plan.joint_trajectory.points[-1].time_from_start.to_sec())

    finally:
      # Always restore original planning settings.
      self.group.set_planning_time(orig_planning_time)
      self.group.set_num_planning_attempts(MOVE_GROUP_PLANNING_ATTEMPTS)

    return plans, None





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
    self.test_log_path = os.path.join(self.test_dir, self.test_name + "_log.txt")
    self.test_cfg = self.load_yaml_obj(self.test_cfg_yaml_path)
    self.stk_wps = []
    self.stk_wp_str = ""
    self.testrun_logs = []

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
    self.session_name = test_obj.get('session_name', self.session_name)
    self.test_id = int(test_obj.get('test_id'))
    self.test_len = int(test_obj.get('test_len', TEST_LEN))
    self.test_name = test_obj.get('test_name', self.test_name)
    self.testrun_loop = int(test_obj.get('testrun_loop', TESTRUN_LOOP))
    self.waypoint_loop = int(test_obj.get('waypoint_loop', WAYPOINT_LOOP))
    self.testrun_sleep_secs = float(test_obj.get('testrun_sleep_secs', TESTRUN_SLEEP_SECS))
    self.wp_sleep_secs = float(test_obj.get('wp_sleep_secs', WP_SLEEP_SECS))
    self.wp_joint_vel = float(test_obj.get('wp_joint_vel', WP_JOINT_VEL))
    self.wp_pose_tol = float(test_obj.get('wp_pose_tol', WP_POSE_TOL))
    self.wp_quat_tol = float(test_obj.get('wp_quat_tol', WP_QUAT_TOL))
    self.wp_tcp_accel = float(test_obj.get('wp_tcp_accel', WP_TCP_ACCEL))
    self.wp_tcp_vel = float(test_obj.get('wp_tcp_vel', WP_TCP_VEL))

    # Snapshot YAML-loaded values before local overrides so we can report diffs.
    _snap = {
      'testrun_loop':       self.testrun_loop,
      'waypoint_loop':      self.waypoint_loop,
      'testrun_sleep_secs': self.testrun_sleep_secs,
      'wp_sleep_secs':      self.wp_sleep_secs,
      'wp_joint_vel':       self.wp_joint_vel,
      'wp_pose_tol':        self.wp_pose_tol,
      'wp_quat_tol':        self.wp_quat_tol,
      'wp_tcp_accel':       self.wp_tcp_accel,
      'wp_tcp_vel':         self.wp_tcp_vel,
      'qual_test_en':       self.qual_test_en,
      'test_len':           self.test_len,
    }

    # Each entry: (config_name, yaml_value, local_value, flag_name).
    # _mark() updates in-place so the last flag applied wins for any name.
    self.overwritten_configs = []

    def _mark(name, local_val, flag):
      for i, e in enumerate(self.overwritten_configs):
        if e[0] == name:
          self.overwritten_configs[i] = (name, _snap[name], local_val, flag)
          return
      self.overwritten_configs.append((name, _snap[name], local_val, flag))

    if USE_LOCAL_TESTRUN_LOOP:
      _mark('testrun_loop', TESTRUN_LOOP, 'USE_LOCAL_TESTRUN_LOOP')
      self.testrun_loop = TESTRUN_LOOP

    if USE_LOCAL_CONFIG_SELECT:
      _mark('qual_test_en',       QUAL_TEST_EN,       'USE_LOCAL_CONFIG_SELECT')
      _mark('test_len',           TEST_LEN,           'USE_LOCAL_CONFIG_SELECT')
      _mark('testrun_loop',       TESTRUN_LOOP,       'USE_LOCAL_CONFIG_SELECT')
      _mark('waypoint_loop',      WAYPOINT_LOOP,      'USE_LOCAL_CONFIG_SELECT')
      _mark('testrun_sleep_secs', TESTRUN_SLEEP_SECS, 'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_sleep_secs',      WP_SLEEP_SECS,      'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_joint_vel',       WP_JOINT_VEL,       'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_pose_tol',        WP_POSE_TOL,        'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_quat_tol',        WP_QUAT_TOL,        'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_tcp_accel',       WP_TCP_ACCEL,       'USE_LOCAL_CONFIG_SELECT')
      _mark('wp_tcp_vel',         WP_TCP_VEL,         'USE_LOCAL_CONFIG_SELECT')
      self.qual_test_en       = QUAL_TEST_EN
      self.test_len           = TEST_LEN
      self.testrun_loop       = TESTRUN_LOOP
      self.waypoint_loop      = WAYPOINT_LOOP
      self.testrun_sleep_secs = TESTRUN_SLEEP_SECS
      self.wp_sleep_secs      = WP_SLEEP_SECS
      self.wp_joint_vel       = WP_JOINT_VEL
      self.wp_pose_tol        = WP_POSE_TOL
      self.wp_quat_tol        = WP_QUAT_TOL
      self.wp_tcp_accel       = WP_TCP_ACCEL
      self.wp_tcp_vel         = WP_TCP_VEL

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
        # wps[name] = {
        #     "wp_number": int(row["wp_number"]),
        #     "wp_name": name,
        #     "tcp_xyz": [
        #         float(row["tcp_pose_x"]),
        #         float(row["tcp_pose_y"]),
        #         float(row["tcp_pose_z"]),
        #     ],
        #     "tcp_xyzw": [
        #         float(row["tcp_ort_x"]),
        #         float(row["tcp_ort_y"]),
        #         float(row["tcp_ort_z"]),
        #         float(row["tcp_ort_w"]),
        #     ],
        #     # "joint_angles": [
        #     #     float(row["left_e0"]),
        #     #     float(row["left_e1"]),
        #     #     float(row["left_s0"]),
        #     #     float(row["left_s1"]),
        #     #     float(row["left_w0"]),
        #     #     float(row["left_w1"]),
        #     #     float(row["left_w2"]),
        #     # ],
        #     "joint_angles": [
        #         float(row["left_s0"]),
        #         float(row["left_s1"]),
        #         float(row["left_e0"]),
        #         float(row["left_e1"]),
        #         float(row["left_w0"]),
        #         float(row["left_w1"]),
        #         float(row["left_w2"]),
        #     ],
        # }
      except Exception as exc:
        sys.stderr.write("Invalid waypoint entry for %s: %s\n" % (name, exc))
        sys.exit(1)
    return wps


  # def _extract_xyz(self, wp_entry):
  #   """Return np.array([x,y,z]) from a waypoint dict/list/array."""
  #   if isinstance(wp_entry, dict):
  #     if 'tcp_xyz' in wp_entry:
  #       return np.asarray(wp_entry['tcp_xyz'], dtype=float)
  #     if 'xyz' in wp_entry:
  #       return np.asarray(wp_entry['xyz'], dtype=float)
  #   arr = np.asarray(wp_entry, dtype=float).ravel()
  #   if arr.size < 3:
  #     raise ValueError("Waypoint entry must contain at least 3 values for xyz: %r" % (wp_entry,))
  #   return arr[:3]

  def get_wp_display_name(self, wp):
    wp_name = getattr(wp, "wp_name", str(wp))
    if wp_name in ("init", "init_pose"):
      return "init_pose"
    return wp_name

  def get_motion_method_for_wp(self, wp):
    if self.get_wp_display_name(wp) == "init_pose" or FULL_JSPACE_ENABLE:
      return "joint angle"
    return "moveit"

  def build_skipped_motion_result(self, wp):
    return build_motion_result(self.get_wp_display_name(wp), self.get_motion_method_for_wp(wp), "skipped")

  def format_motion_result(self, motion_result):
    status = motion_result.get("status")
    method = motion_result.get("method") or "unknown"
    if status == "reached":
      return "reached via %s" % method
    if status == "failed":
      return "failed: %s error: %s" % (method, format_error_text(motion_result.get("error")))
    if status == "skipped":
      return "skipped"
    return status or "unknown"

  def _format_wp_status_for_log(self, motion_result):
    """Format a single waypoint result for the test_runs_status log block."""
    status = motion_result.get("status")
    if status == "reached":
      return "reached"
    if status == "failed":
      err = format_error_text(motion_result.get("error"))
      return "failed: %s" % err
    if status == "skipped":
      return "skipped"
    return status or "unknown"

  @staticmethod
  def _run_is_successful(run_log):
    """A run is successful only when every waypoint result is 'reached'."""
    return bool(run_log) and all(r.get("status") == "reached" for r in run_log)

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
        wp_str += space+"(%s),\n" % self.get_wp_display_name(wp)
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += space+"(init_pose)\n"
    return stacked_wps, wp_str

  def mov_to_init_pose(self, manipulator, init_pose, recorder=None):
    # rospy.loginfo("[%s]:Moving to init pose: %s" % (script_name, str(init_pose)))
    print("[0497]:Moving to init pose..." )
    result = manipulator.mov_wp_jointangles(init_pose, recorder=recorder)
    if result.get("status") == "reached":
      rospy.loginfo("[%s]:Reached init pose." % (script_name))
    else:
      rospy.logerr("[%s]:Failed to reach init pose: %s", script_name, self.format_motion_result(result))
    return result

  # def mov_ee_stack(self, manipulator, stk_wps):
  #   # move end effector through stacked waypoints
  #   rospy.loginfo("[%s]:Moving end effector through stacked waypoints..." % (script_name))
  #   rospy.loginfo("[0526]:Moving end effector through stacked waypoints...")
  #   for wp in stk_wps:
  #     wp_ja = wp.get("joint_angles")
  #     manipulator._left_arm.set_joint_position_speed(mov_speed)
  #     ja_robot = reorder_joint_angles(wp_ja,
  #                                     wp.get("jointangle_labels", jointangle_labels),
  #                                     manipulator._joint_names)
  #     manipulator._left_arm.move_to_joint_positions(dict(zip(manipulator._joint_names, ja_robot)),
  #                                           timeout=20.0,
  #                                           threshold=accuracy)
  #   rospy.loginfo("[%s]:Finished moving end effector through stacked waypoints." % (script_name))
  #   return

  def mov_wps_stack(self, manipulator, stk_wps, dbgr, recorder=None):
    print("[0262]>Moving through waypoint stack via mixed-space arm movement.")
    # move end effector through stacked waypoints
    print("\n\n")
    wps_len = len(stk_wps)
    run_log = []

    for idx, wp in enumerate(stk_wps):
      wp_name = self.get_wp_display_name(wp)
      print("[1064]> %sMoving to waypoint: %s%s%s" % (GREEN, CYAN, wp_name, RESET))

      if recorder is not None:
        # Pass the TCP target pose for all waypoints except init_pose (which is joint-space only)
        target_pose = getattr(wp, 'pose', None) if wp_name != "init_pose" else None
        recorder.mark_waypoint(wp_name, target_pose=target_pose)

      if wp_name == "init_pose":
        result = manipulator.mov_wp_jointangles(wp, wps_len, idx, recorder=recorder)
      elif FULL_JSPACE_ENABLE:
        result = manipulator.mov_wp_jointangles(wp, wps_len, idx, recorder=recorder)
      else:
        result = manipulator.mov_wp_moveit(wp, wps_len, idx, dbgr, recorder=recorder)

      if result is None:
        result = build_motion_result(wp_name, self.get_motion_method_for_wp(wp), "failed", "motion method returned no result")
      else:
        result["wp_name"] = wp_name
      run_log.append(result)

      if result.get("status") == "failed":
        rospy.logerr("Aborting waypoint stack due to failure at waypoint '%s'.", wp_name)
        for skipped_wp in stk_wps[idx + 1:]:
          run_log.append(self.build_skipped_motion_result(skipped_wp))
        break # Exit the loop on failure

    print("[0271]>%sFinished moving end effector through stacked waypoints.%s" % (GREEN, RESET))
    return run_log

  def execute_precomputed_stack(self, manipulator, wp_stack, plans, recorder=None):
    """
    Execute a list of precomputed trajectories in sequence.
    plans is [(wp_name, plan), ...] aligned with wp_stack[1:].
    Records commanded trajectories and waypoint markers into recorder.
    Aborts and marks remaining waypoints as skipped on first execution failure.
    """
    print("[precomp]> %sExecuting %d precomputed trajectories.%s" % (GREEN, len(plans), RESET))
    run_log = []

    for i, (wp_name, plan) in enumerate(plans):
      wp = wp_stack[i + 1]
      print("[precomp]> %s[%d/%d] executing: %s%s%s" % (
          GREEN, i + 1, len(plans), CYAN, wp_name, RESET))

      if recorder is not None:
        target_pose = getattr(wp, 'pose', None) if wp_name != "init_pose" else None
        recorder.mark_waypoint(wp_name, target_pose=target_pose)
        recorder.record_commanded_trajectory(plan)

      if manipulator.use_fjt:
        ok, exec_error = execute_with_follow_joint_trajectory(manipulator.traj_client, plan)
      else:
        ok, exec_error = execute_with_move_group(manipulator.group, plan)

      if not ok:
        rospy.logerr("Precomputed execution failed for '%s': %s", wp_name, exec_error)
        result = build_motion_result(wp_name, "precomputed_jspace", "failed", exec_error)
        result["wp_name"] = wp_name
        run_log.append(result)
        for skipped_name, _ in plans[i + 1:]:
          skipped = build_motion_result(skipped_name, "precomputed_jspace", "skipped")
          skipped["wp_name"] = skipped_name
          run_log.append(skipped)
        break

      joint_names = list(plan.joint_trajectory.joint_names)
      joint_goal  = dict(zip(joint_names, plan.joint_trajectory.points[-1].positions))
      settled, max_err, wait_error = wait_for_joint_goal(
          manipulator.group, joint_goal, joint_names, WP_MOVEIT_JOINTANGLE_TOL)
      rospy.sleep(WP_SLEEP_SECS)

      status = "reached"
      result = build_motion_result(wp_name, "precomputed_jspace", status,
                                   wait_error if not settled else None)
      result["wp_name"] = wp_name
      run_log.append(result)
      print("[precomp]> %s%s: %s (max_joint_err=%.4frad)%s" % (
          GREEN if settled else YELLOW, wp_name, status, max_err or 0.0, RESET))

    print("[precomp]> %sDone.%s" % (GREEN, RESET))
    return run_log

  def print_test_info(self, stk_wps, stk_wp_str):
    print("\n%s%stest config loaded:%s" % (BOLD, YELLOW, RESET))
    print("%s test_name: %s%s%s" % (GREEN, CYAN, self.test_name, RESET))
    print("%s test_dir: %s%s%s" % (GREEN, CYAN, self.test_dir, RESET))
    print("%s test_cfg_yaml_path: %s%s%s" % (GREEN, CYAN, self.test_cfg_yaml_path, RESET))
    print("%s test_log_path: %s%s%s" % (GREEN, CYAN, self.test_log_path, RESET))
    print("%s testrun_loop: %s%d%s" % (GREEN, CYAN, self.testrun_loop, RESET))
    print("%s waypoint_loop: %s%d%s" % (GREEN, CYAN, self.waypoint_loop, RESET))
    print("%s wp_list: %s%s%s" % (GREEN, CYAN, [wp.wp_name for wp in self.wp_list], RESET))
    print("%s wp_list.len: %s%s%s" % (GREEN, CYAN, str(len(stk_wps)), RESET))
    print("%s   waypoints:\n%s%s%s" % (GREEN, CYAN, stk_wp_str, RESET))
    print("%s%stest configs overwritten:%s" % (BOLD, YELLOW, RESET))
    if USE_LOCAL_CONFIG_SELECT:
      print("%s  USE_LOCAL_CONFIG_SELECT: %s%s%s" % (GREEN, CYAN, USE_LOCAL_CONFIG_SELECT, RESET))
    if USE_LOCAL_TESTRUN_LOOP:
      print("%s  USE_LOCAL_TESTRUN_LOOP:  %s%s%s" % (GREEN, CYAN, USE_LOCAL_TESTRUN_LOOP,  RESET))
    if USE_LOCAL_CONFIG_SELECT:
      print("%s  QUAL_TEST_EN:  %s%s%s" % (GREEN, CYAN, QUAL_TEST_EN,  RESET))
      print("%s  TEST_LEN:      %s%s%s" % (GREEN, CYAN, TEST_LEN,      RESET))
      print("%s  WAYPOINT_LOOP: %s%s%s" % (GREEN, CYAN, WAYPOINT_LOOP, RESET))
    if USE_LOCAL_TESTRUN_LOOP or USE_LOCAL_CONFIG_SELECT:
      print("%s  TESTRUN_LOOP:  %s%s%s" % (GREEN, CYAN, TESTRUN_LOOP,  RESET))
    if self.overwritten_configs:
      for name, yaml_val, local_val, flag in self.overwritten_configs:
        print("%s  %s: %s%s%s -> %s%s%s %s(%s)%s" % (
            GREEN, name,
            CYAN, yaml_val, GREEN,
            CYAN, local_val, GREEN,
            YELLOW, flag, RESET))
    else:
      print("%s  overwritten: none%s" % (CYAN, RESET))

    print("\n\n")
    return

  def prompt_ready_enter_to_continue(self, msg=None):
    if msg is None:
      print("[2215]> prompt msg none. exit()")
      exit()

    if BYPASS_PROMPT_ENABLED:
      print(
        YELLOW + "[BYPASS]> " + BOLD + msg + RESET +
        YELLOW + " -- auto-confirming in %.1fs (Ctrl+C to abort)" % BYPASS_PROMPT_WAIT_TIME + RESET
      )
      try:
        rospy.sleep(BYPASS_PROMPT_WAIT_TIME)
      except KeyboardInterrupt:
        rospy.loginfo("User requested shutdown (Ctrl+C during bypass wait)")
        rospy.signal_shutdown("Ctrl+C pressed by user")
        sys.exit(0)
      return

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
        print(RED + "[2247]> UNKNOWN INPUT. Exiting..." + RESET)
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

  # def print_ros_traj_cmd(self, idx):
  #   ros_traj_cmd = "rosrun baxter_examples joint_recorder.py -f %s" \
  #     % (os.path.join(self.run_dir, "jointangles_%s_r%s.csv" % (self.test_name, str(idx + 1).zfill(3))))
  #   print("%sROS trajectory record command:%s\n%s\n" % (YELLOW, RESET, ros_traj_cmd))
  #   return

  def print_testrun_ros_cmds(self, idx):
    traj_record_cmd = "rosrun baxter_examples joint_recorder.py -f %s" \
      % (os.path.join(self.run_dir, "joint_traj_%s_r%s.csv" % (self.test_name, str(idx + 1).zfill(3))))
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
    self.stk_wps, self.stk_wp_str = self.build_wp_stack_ls(self.wp_list, self.init_pose, self.waypoint_loop)
    self.testrun_logs = []
    self.testrun_statuses = []   # "successful" or "failed" per run, parallel to testrun_logs
    self.print_test_info(self.stk_wps, self.stk_wp_str)
    self.write_log()

    manipulator = manipulation_manager()
    dbgr = debug_publisher()
    recorder = JointAngleRecorder()
    self.prompt_ready_enter_to_continue("init_pose")
    init_result = self.mov_to_init_pose(manipulator, self.init_pose, recorder=recorder)
    if init_result.get("status") != "reached":
      self.write_log()
      return

    for run_idx in range(self.testrun_loop): # -------------- run test run loop

      print("%s=== Starting test run loop %s#%d/%d%s ===%s" % (
                        GREEN, YELLOW, run_idx + 1, self.testrun_loop, GREEN, RESET))
      self.run_dir = os.path.join(self.test_dir, "r%s" % str(run_idx + 1).zfill(3))

      if not os.path.isdir(self.run_dir):
        os.makedirs(self.run_dir)
        print("%sCreated run directory: %s%s %s" % (GREEN, CYAN, self.run_dir, RESET))

      testrun_tag = "%s_r%s" % (self.test_name, str(run_idx + 1).zfill(3))
      self.prompt_ready_enter_to_continue(testrun_tag)
      self.print_ros_rqt_cmds()
      self.print_testrun_ros_cmds(run_idx)

      if FULL_JSPACE_ENABLE:
        # Precompute all trajectories from the current (init) state.  Each plan's
        # start state is the kinematic end of the previous plan so OMPL never
        # sees the noisy physical arm state that triggers instant self-collision
        # rejections at runtime.
        self.prompt_ready_enter_to_continue("precompute joint trajectories")
        plans, precompute_error = manipulator.precompute_wp_trajectories(self.stk_wps)
        if plans is None:
          rospy.logerr("Precomputation failed: %s  -- falling back to online planning.", precompute_error)
          self.prompt_ready_enter_to_continue("start test run")
          recorder.start()
          run_log = self.mov_wps_stack(manipulator, self.stk_wps, dbgr, recorder=recorder)
          recorder.stop()
        else:
          rospy.loginfo("Precomputed %d trajectories. Saving to CSV...", len(plans))

          # Save merged trajectory to CSV (compatible with joint_trajectory_file_playback.py).
          csv_path = save_joint_traj_csv(
              plans,
              self.run_dir,
              self.test_name,
              "r%s" % str(run_idx + 1).zfill(3),
              SCRIPT_VERSION,
              self.wp_sleep_secs,
          )

          # Execute the saved CSV via joint_trajectory_file_playback.py subprocess.
          # The JointAngleRecorder captures joint states from the ROS topic while
          # the subprocess drives the hardware.
          self.prompt_ready_enter_to_continue("execute precomputed joint trajectories")
          recorder.start()
          exec_ok = execute_joint_traj_csv(csv_path)
          recorder.stop()

          if exec_ok:
            run_log = [
                build_motion_result(wp_name, "precomputed_csv", "reached")
                for wp_name, _ in plans
            ]
          else:
            run_log = [
                build_motion_result(plans[0][0], "precomputed_csv", "failed",
                                    "CSV playback subprocess failed")
            ]
            for wp_name, _ in plans[1:]:
              skipped = build_motion_result(wp_name, "precomputed_csv", "skipped")
              run_log.append(skipped)
          for entry in run_log:
            entry["wp_name"] = entry.get("wp_name") or "unknown"
      else:
        self.prompt_ready_enter_to_continue("start test run")
        recorder.start()  # begin recording before first motion; captures arm at rest + full run
        run_log = self.mov_wps_stack(manipulator, self.stk_wps, dbgr, recorder=recorder)
        recorder.stop()   # stop after last motion completes, including final settle

      run_status = "successful" if self._run_is_successful(run_log) else "failed"
      self.testrun_logs.append(run_log)
      self.testrun_statuses.append(run_status)
      self.write_log()

      plot_path = os.path.join(
          self.run_dir, "%s_joint_angles_%s_%s.png" % (testrun_tag, run_status, SCRIPT_VERSION))
      recorder.plot_and_save(plot_path)

      print("%s=== Completed test run loop #%d/%d (%s) ===\n%s" % (
                                  GREEN, run_idx + 1, self.testrun_loop, run_status, RESET))
      rospy.sleep(self.testrun_sleep_secs)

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
    lines = [
        "test_name: %s" % self.test_name,
        "test_dir: %s" % self.test_dir,
        "test_cfg_yaml_path: %s" % self.test_cfg_yaml_path,
        "test_log_path: %s" % self.test_log_path,
        "testrun_loop: %d" % self.testrun_loop,
        "waypoint_loop: %d" % self.waypoint_loop,
        "wp_list: %s" % str([wp.wp_name for wp in self.wp_list]),
        "wp_list.len: %d" % len(self.stk_wps),
        "  waypoints:",
    ]

    for idx, wp in enumerate(self.stk_wps):
      suffix = "," if idx < len(self.stk_wps) - 1 else ""
      lines.append("    (%s)%s" % (self.get_wp_display_name(wp), suffix))

    # test_runs_status block
    statuses = getattr(self, "testrun_statuses", [])
    if self.testrun_logs:
      lines.append("test_runs_status:")
      for run_idx, run_log in enumerate(self.testrun_logs):
        run_status = statuses[run_idx] if run_idx < len(statuses) else "unknown"
        run_tag = "r%s" % str(run_idx + 1).zfill(3)
        lines.append("  %s: %s" % (run_tag, run_status))
        for motion_result in run_log:
          wp_name = motion_result.get("wp_name", "unknown")
          wp_status = self._format_wp_status_for_log(motion_result)
          lines.append("    (%s): %s" % (wp_name, wp_status))

    with open(self.test_log_path, 'w') as log_file:
      log_file.write("\n".join(lines) + "\n")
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
# JOINT TRAJECTORY CSV SAVE / EXECUTE
# ---------------------------------------------------------------------------

def save_joint_traj_csv(plans, run_dir, test_name, run_tag, version, wp_sleep_secs):
  """
  Merge all precomputed joint-space plans into a single CSV file that is
  directly compatible with joint_trajectory_file_playback.py.

  CSV column layout:
    time, left_s0, left_s1, left_e0, left_e1, left_w0, left_w1, left_w2,
    right_s0, right_s1, right_e0, right_e1, right_w0, right_w1, right_w2,
    left_gripper, right_gripper

  Time stamps are cumulative across all waypoint plans.  A gap of wp_sleep_secs
  is inserted between consecutive plans (the arm holds position during the gap).

  Returns the absolute path to the saved CSV file.
  """
  left_joints  = ['left_s0',  'left_s1',  'left_e0',  'left_e1',
                  'left_w0',  'left_w1',  'left_w2']
  right_joints = ['right_s0', 'right_s1', 'right_e0', 'right_e1',
                  'right_w0', 'right_w1', 'right_w2']

  # Snapshot right arm so it holds position during left-arm playback.
  right_vals = [0.0] * 7
  try:
    r_arm = baxter_interface.Limb('right')
    right_vals = [r_arm.joint_angle(j) for j in right_joints]
  except Exception as exc:
    rospy.logwarn("save_joint_traj_csv: could not read right arm angles (%s); using zeros.", exc)

  header = ['time'] + left_joints + right_joints + ['left_gripper', 'right_gripper']
  rows   = []
  t_offset = 0.0

  for plan_idx, (wp_name, plan) in enumerate(plans):
    traj       = plan.joint_trajectory
    traj_names = list(traj.joint_names)
    name_to_col = {n: i for i, n in enumerate(traj_names)}

    for pt in traj.points:
      t = t_offset + pt.time_from_start.to_sec()
      left_vals = []
      for jname in left_joints:
        col = name_to_col.get(jname)
        if col is not None and col < len(pt.positions):
          left_vals.append(pt.positions[col])
        else:
          # Fall back to the previous row's value (joint not in this plan).
          left_vals.append(rows[-1][left_joints.index(jname) + 1] if rows else 0.0)
      rows.append([t] + left_vals + right_vals + [100.0, 100.0])

    # Advance cumulative time by this plan's duration plus the inter-waypoint hold.
    plan_duration = traj.points[-1].time_from_start.to_sec()
    t_offset += plan_duration + wp_sleep_secs

    rospy.loginfo("save_joint_traj_csv: '%s' appended (%d pts, %.2fs); next offset=%.2fs",
                  wp_name, len(traj.points), plan_duration, t_offset)

  filename = "%s_%s_joint_traj_%s.csv" % (test_name, run_tag, version)
  filepath = os.path.join(run_dir, filename)

  with open(filepath, 'w') as f:
    f.write(','.join(header) + '\n')
    for row in rows:
      f.write(','.join('%.6f' % v for v in row) + '\n')

  print("%sJoint trajectory CSV saved:\n%s%s%s\n" % (GREEN, CYAN, filepath, RESET))
  return filepath


def execute_joint_traj_csv(csv_path):
  """
  Execute a joint trajectory CSV via joint_trajectory_file_playback.py launched
  as a subprocess.  Blocks until playback completes.

  Returns True on success (exit code 0), False otherwise.
  """
  import subprocess
  cmd = ['rosrun', 'baxter_examples', 'joint_trajectory_file_playback.py', '-f', csv_path]
  print("%sLaunching joint trajectory playback:\n%s  %s%s\n" % (
      GREEN, CYAN, ' '.join(cmd), RESET))
  try:
    ret = subprocess.call(cmd)
    ok = (ret == 0)
    if ok:
      print("%sPlayback completed successfully.%s\n" % (GREEN, RESET))
    else:
      print("%sPlayback exited with code %d.%s\n" % (RED, ret, RESET))
    return ok
  except Exception as exc:
    rospy.logerr("execute_joint_traj_csv raised: %s", exc)
    return False


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
  global BYPASS_PROMPT_ENABLED, BYPASS_PROMPT_WAIT_TIME

  parser = argparse.ArgumentParser(description=DESCRIPTION)

  # --- required / session args (also used by batch_run_tests_v001.py) ---
  parser.add_argument("--testsession_dir", default=SESSION_DIR,
    help="Test session directory. Default: %s" % SESSION_DIR)
  parser.add_argument("--test_name", default=TEST_NAME,
    help="Test folder name to run, e.g. test_001. Default: %s" % TEST_NAME)

  # --- prompt bypass (critical for unattended batch runs) ---
  parser.add_argument("--bypass_prompt", dest="bypass_prompt",
    action="store_true", default=BYPASS_PROMPT_ENABLED,
    help="Auto-confirm all interactive prompts (default: %s)." % BYPASS_PROMPT_ENABLED)
  parser.add_argument("--no_bypass_prompt", dest="bypass_prompt",
    action="store_false",
    help="Require manual confirmation at each prompt (overrides --bypass_prompt).")
  parser.add_argument("--bypass_prompt_wait_time", type=float, default=None,
    help="Seconds to wait before auto-confirming a prompt. "
         "Default: %.1f" % BYPASS_PROMPT_WAIT_TIME)

  # --- per-test motion / timing overrides (all optional; YAML config takes
  #     precedence over hardcoded defaults but these args take final precedence) ---
  parser.add_argument("--testrun_loop", type=int, default=None,
    help="Number of test run repetitions. Overrides YAML/config default (%d)." % TESTRUN_LOOP)
  parser.add_argument("--waypoint_loop", type=int, default=None,
    help="Number of times to loop through the waypoint list. "
         "Overrides YAML/config default (%d)." % WAYPOINT_LOOP)
  parser.add_argument("--wp_joint_vel", type=float, default=None,
    help="Joint velocity limit (rad/s). Overrides YAML/config default (%.2f)." % WP_JOINT_VEL)
  parser.add_argument("--wp_tcp_vel", type=float, default=None,
    help="MoveIt TCP velocity scaling [0,1]. "
         "Overrides YAML/config default (%.2f)." % WP_TCP_VEL)
  parser.add_argument("--wp_tcp_accel", type=float, default=None,
    help="MoveIt TCP acceleration scaling [0,1]. "
         "Overrides YAML/config default (%.2f)." % WP_TCP_ACCEL)
  parser.add_argument("--wp_pose_tol", type=float, default=None,
    help="Position tolerance (m). Overrides YAML/config default (%.3f)." % WP_POSE_TOL)
  parser.add_argument("--wp_quat_tol", type=float, default=None,
    help="Orientation tolerance (quaternion units). "
         "Overrides YAML/config default (%.3f)." % WP_QUAT_TOL)

  args = parser.parse_args()

  if args.testsession_dir is None:
    print("[ln:0126]> Error: --testsession_dir argument is required.\n")
    sys.exit(1)
  if args.test_name is None:
    print("[ln:0129]> Error: --test_name argument is required.\n")
    sys.exit(1)

  # Apply prompt-bypass overrides to globals so prompt_ready_enter_to_continue picks them up.
  BYPASS_PROMPT_ENABLED = args.bypass_prompt
  if args.bypass_prompt_wait_time is not None:
    BYPASS_PROMPT_WAIT_TIME = args.bypass_prompt_wait_time

  # init
  test_cfg = Test_Config(args.testsession_dir, args.test_name)

  # Apply any CLI overrides that were explicitly provided (override YAML values).
  if args.testrun_loop is not None:
    test_cfg.testrun_loop = args.testrun_loop
  if args.waypoint_loop is not None:
    test_cfg.waypoint_loop = args.waypoint_loop
  if args.wp_joint_vel is not None:
    test_cfg.wp_joint_vel = args.wp_joint_vel
  if args.wp_tcp_vel is not None:
    test_cfg.wp_tcp_vel = args.wp_tcp_vel
  if args.wp_tcp_accel is not None:
    test_cfg.wp_tcp_accel = args.wp_tcp_accel
  if args.wp_pose_tol is not None:
    test_cfg.wp_pose_tol = args.wp_pose_tol
  if args.wp_quat_tol is not None:
    test_cfg.wp_quat_tol = args.wp_quat_tol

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
