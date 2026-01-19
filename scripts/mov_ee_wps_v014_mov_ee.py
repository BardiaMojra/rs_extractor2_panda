#!/usr/bin/env python
"""
Baxter waypoint runner with DLS (MoveIt compute_ik) IK or IKBiRRT motion planning
and repeatable playback.

Usage:
  rosrun rs_extractor2 mov_ee_wps_v012.py test_001 [--planner {dls,ikbirrt}]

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
TESTSET_DIR = "/home/smerx/bags/dataset_session_001/"
TEST_NAME = "test_001"

limb = "left" # right or left
mov_speed = 0.3 # 0.0 to 1.0
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)


# wpoint_labels = ["wp_number", "wp_name", "tcp_pose_x", "tcp_pose_y", "tcp_pose_z", "tcp_ort_x", "tcp_ort_y", "tcp_ort_z", "tcp_ort_w",
#                            "ja_left_e0", "ja_left_e1", "ja_left_s0", "ja_left_s1", "ja_left_w0", "ja_left_w1", "ja_left_w2"]

# # wp_labels_en
# wp_number_en = 0
# wp_name_en = 1
# tcp_pose_x_en = 2
# tcp_pose_y_en = 3
# tcp_pose_z_en = 4
# tcp_ort_x_en = 5
# tcp_ort_y_en = 6
# tcp_ort_z_en = 7
# tcp_ort_w_en = 8
# ja_left_e0_en = 9
# ja_left_e1_en = 10
# ja_left_s0_en = 11
# ja_left_s1_en = 12
# ja_left_w0_en = 13
# ja_left_w1_en = 14
# ja_left_w2_end = 15

# MOV_EE_WPS_ACTIVE_PY = "/home/smerx/ros_ws/src/rs_extractor2/scripts/mov_ee_wps_v14.py"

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
    # self._x_min = x_min # boundaries (m meters)
    # self._x_max = x_max
    # self._y_min = y_min
    # self._y_max = y_max
    # self._z_min = z_min
    # self._z_max = z_max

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

  # def load_init_pose_fromVar(self, init_pose):
  #   xyz = np.array(init_pose.wp_xyzxyzja6d)
  #   xyz = xyz.reshape(1,-1)
  #   # xyzw =  # np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  #   xyzxyzw = np.hstack((xyz, xyzw))
  #   print("load_waypoints(): xyz: %s:" % xyz )
  #   print("load_waypoints(): xyzw: %s:" % xyzw )
  #   print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
  #   self.waypoints = xyzxyzw.transpose()

  #   pdb.set_trace()
  #   return self.waypoints

  # def parse_waypoints(self, waypoints_input):
  #   # Try parsing JSON string
  #   try:
  #     wps = json.loads(waypoints_input)
  #     return np.array(wps)
  #   except:
  #     # Otherwise, assume it's a file path
  #     try:
  #       wps = np.loadtxt(waypoints_input, delimiter=",")
  #       return np.array(wps)
  #     except Exception as e:
  #       print("ERROR: Cannot parse waypoints input: %s" % e)
  #       sys.exit(1)

  # def load_waypoints_var(self, test_waypoints, loop_lim):
  #   xyz = np.array(test_waypoints)
  #   xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  #   xyzxyzw = np.hstack((xyz, xyzw))
  #   # print("load_waypoints(): xyz: %s:" % xyz )
  #   # print("load_waypoints(): xyzw: %s:" % xyzw )
  #   print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
  #   # pdb.set_trace()
  #   wps = xyzxyzw.copy()
  #   for i in range(loop_lim-1):
  #     wps = np.vstack((wps, xyzxyzw))
  #   self.waypoints = wps
  #   print("mov_ee_wps[ln:0175]: loaded waypoints: %s:" % self.waypoints )
  #   return self.waypoints

  # def load_init_pose_fromFile(self):
  #   xyz = np.loadtxt(waypoints_npfile, delimiter=",")
  #   xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  #   xyzxyzw = np.hstack((xyz, xyzw))
  #   # print("load_waypoints(): xyz: %s:" % xyz )
  #   # print("load_waypoints(): xyzw: %s:" % xyzw )
  #   # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
  #   # pdb.set_trace()
  #   self.waypoints = xyzxyzw[0,:]
  #   return self.waypoints

  # def load_waypoints(self):
  #   xyz = np.loadtxt(waypoints_npfile, delimiter=",")
  #   xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  #   xyzxyzw = np.hstack((xyz, xyzw))
  #   # print("load_waypoints(): xyz: %s:" % xyz )
  #   # print("load_waypoints(): xyzw: %s:" % xyzw )
  #   # print("load_waypoints(): xyzxyzw: %s:" % xyzxyzw )
  #   # pdb.set_trace()
  #   self.waypoints = xyzxyzw
  #   return self.waypoints

  # def gen_waypoints(self):
  #   Xs = list()
  #   Ys = list()
  #   Zs = list()
  #   for i in range(waypoints_num):
  #     # ------------------------------  cartesian constraint
  #     x = np.random.uniform(x_min, x_max)
  #     y = np.random.uniform(y_min, y_max)
  #     z = np.random.uniform(z_min, z_max)
  #     Xs.append(x)
  #     Ys.append(y)
  #     Zs.append(z)
  #   xyz = np.vstack((Xs,Ys,Zs)).transpose()
  #   self.waypoints = xyz
  #   # df = pd.DataFrame(df, columns=(['x','y','z']))
  #   return self.waypoints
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
    }

    print("ee pose: %s" % str(poses['left'].pose.position) )

    # ---------------------------- move end-effector
    # self.ikreq.pose_stamp = []
    # self.ikreq.pose_stamp.append(poses[limb])
    self.ikreq.pose_stamp = [poses[limb]]
    try:
      rospy.wait_for_service(self.ik_nodespace, 5.0)
      resp = self.iksvc(self.ikreq)
      # print("try:")
      # print(" IK resp: %s" % str(resp))
      IK_jointangles_names = resp.joints[0].name
      # pdb.set_trace()
      IK_jointangles = resp.joints[0].position
      IK_solValid = resp.isValid
      # print("IK solution: joint names: %s" % str(IK_jointangles_names))
      # print("IK solution: joint angles: %s" % str(IK_jointangles))
      # print("IK solution: valid: %s" % str(IK_solValid))
      # print("\n\nMove to: joint angles: %s" % str(IK_jointangles))
      # Set joint position speed ratio for execution
      self._limb.set_joint_position_speed(self._speed)
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      self._limb.move_to_joint_positions(limb_joints, timeout=20.0,
                                            threshold=self._accuracy)
      print("MOVED???\n\n\n")

    except (rospy.ServiceException, rospy.ROSException), e: # type: ignore
      rospy.logerr("Service call failed: %s" % (e,)) # type: ignore
      print("except: %s", e) # type: ignore
      print("except: %s", rospy.ServiceException)
      print("except: %s", rospy.ROSException)
      return 1

    # Check if result valid, and type of seed ultimately used to get solution
    # convert rospy's string representation of uint8[]'s to int's
    resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
    if (resp_seeds[0] != resp.RESULT_INVALID):
      print("IK valid: ") # %s" % str(IK_solValid))
      seed_str = {
                  self.ikreq.SEED_USER: 'User Provided Seed',
                  self.ikreq.SEED_CURRENT: 'Current Joint Angles',
                  self.ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                  }.get(resp_seeds[0], 'None')
      print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" %
            (seed_str,))
      limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
      # print("\nIK Joint Solution:\n %s", limb_joints)
      print("------------------")
    else:
      print("INVALID POSE - No Valid Joint Solution Found.")
    return
    # end of exec_wp()


  def exec_all_wps(self, waypoints):
    for waypoint in waypoints:
      self.exec_wp(waypoint)
    return

  def exec_traj(self):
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
      if rospy.is_shutdown():
        break
      self._limb.move_to_joint_positions(self.waypoints, timeout=20.0,
                                            threshold=self._accuracy)
      rospy.sleep(3.0)
    self._limb.set_joint_position_speed(mov_speed)

  def clean_shutdown(self):
      print("\nExiting example...")
      if not self._init_state:
          print("Disabling robot...")
          self._rs.disable()
      return True

# def parse_waypoints():
#   if len(sys.argv) < 2:
#     print("[ERROR] No waypoints provided.")
#     print("Usage: rosrun rs_extractor2 mov_ee_wps.py '[[x1,y1,z1],[x2,y2,z2]]'")
#     sys.exit(1)

#   arg_str = sys.argv[1]

#   # Try JSON first, fallback to literal_eval
#   try:
#     waypoints = json.loads(arg_str)
#   except Exception:
#     try:
#       waypoints = ast.literal_eval(arg_str)
#     except Exception as e:
#       print("[ERROR] Failed to parse waypoints: %s" % e)
#       print("Received string: %s" % arg_str)
#       sys.exit(1)

#   # Validate structure
#   if not isinstance(waypoints, list) or not all(isinstance(w, list) for w in waypoints):
#     print("[ERROR] Invalid waypoint format. Expected [[x,y,z], [x,y,z], ...]")
#     sys.exit(1)

#   print("[INFO] Parsed waypoints: %s" % waypoints)
#   return waypoints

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
    stacked_wps = []
    wp_str = ""
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += "(init_pose),\n"
    for i in range(waypoint_loop):
      stacked_wps.append(wp1)
      wp_str += "(%s),\n" % wp1.get("wp_name")
      stacked_wps.append(wp2)
      wp_str += "(%s),\n" % wp2.get("wp_name")
    stacked_wps.append(init_pose)  # add init pose at start
    wp_str += "(init_pose)\n"
    return stacked_wps, wp_str


  def gen_tcp_trajectory(self, waypoints, waypoint_loop, traj_increment_m):
    # Generate TCP trajectory from waypoints
    tcp_traj = []
    for i in range(waypoint_loop):
      for wp in waypoints:
        tcp_traj.append(self._extract_xyz(wp))

    # interpolate between waypoints with given increment
    interp_traj = []
    for i in range(len(tcp_traj)-1):
      start_wp = tcp_traj[i]
      end_wp = tcp_traj[i+1]
      vec = end_wp - start_wp
      dist = np.linalg.norm(vec)
      num_steps = int(np.ceil(dist / traj_increment_m))
      if num_steps < 1:
        num_steps = 1
      for step in range(num_steps):
        alpha = float(step) / float(num_steps)
        interp_wp = start_wp + alpha * vec
        interp_traj.append(interp_wp)
    # add final waypoint
    if len(tcp_traj) > 0:
      interp_traj.append(tcp_traj[-1])
    tcp_traj = interp_traj
    tcp_traj = np.vstack(tcp_traj)
    tcp_traj = add_color_to_traj(tcp_traj)
    plot3d_tcp_traj(tcp_traj)

    pdb.set_trace()
    return tcp_traj

  def mov_to_init_pose(self, manipulator, init_pose):
    # to do: move to init point via joint angles


    rospy.loginfo("[%s]:Moving to init pose: %s" % (script_name, str(init_pose)))

    pdb.set_trace()

    print("init_pose.joint_angles: %s" % str(init_pose.joint_angles))
    pdb.set_trace()
    # init_joint_angles = init_pose.joint_angles
    curr_pose = manipulator._limb.endpoint_pose()
    manipulator._limb.set_joint_position_speed(mov_speed)
    manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, init_pose.joint_angles)), timeout=20.0,
                                          threshold=accuracy)
    # manipulator.exec_wp(init_pose)
    rospy.loginfo("[%s]:Reached init pose." % (script_name))
    return



  def mov_ee_stack(self, manipulator, stk_wps):
    # move end effector through stacked waypoints
    rospy.loginfo("[%s]:Moving end effector through stacked waypoints..." % (script_name))
    for wp in stk_wps:
      manipulator._limb.set_joint_position_speed(mov_speed)
      manipulator._limb.move_to_joint_positions(dict(zip(jointangle_labels, wp)), timeout=20.0,
                                            threshold=accuracy)
    rospy.loginfo("[%s]:Finished moving end effector through stacked waypoints." % (script_name))
    return

  def run_test(self):
    # waypoints = [self.wp1, self.wp2]

    stk_wps, stk_wp_str = self.build_wp_stack_ls(self.wp1, self.wp2, self.init_pose, self.waypoint_loop)
    # print("stk_wp_str: %s" % (stk_wp_str))

    # pdb.set_trace()

    # test_wp_string = self.get_test_waypoints_string(self.wp1, self.wp2, self.waypoint_loop)

    # tcp_traj = self.gen_tcp_trajectory(waypoints, self.waypoint_loop, self.traj_increment_m)
    # init arm and ros node
    rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
    rospy.init_node(node_name, anonymous=True)
    # rospy.loginfo("[Parsed waypoints: \n%s" % (stk_wp_str))

    rospy.loginfo("[%s]: Node initialized successfully." % script_name)

    # move to init pose via joint angles
    manipulator = waypoint_manipulation_manager()

    # print test info
    rospy.loginfo("test info:" )
    rospy.loginfo("    test_name: %s" % self.test_name)
    rospy.loginfo("    testrun_loop: %d" % self.testrun_loop)
    rospy.loginfo("    waypoint_loop: %d" % self.waypoint_loop)
    rospy.loginfo("    wp_pair: %s" % self.wp_pair)
    rospy.loginfo("    stk_wp.len: %s" % (str(len(stk_wps))))
    rospy.loginfo("    waypoints:\n%s" % stk_wp_str)

    # prompt user to proceed with moving to init pose, press enter to continue, or ctrl-c to exit




    str_in = input("[init_pose]> Press Enter to continue with moving to init pose or Ctrl+c to exit...")

    # print("input: %s" % str_in)

    pdb.set_trace()

    # mov to init pose
    reached_init = self.mov_to_init_pose(manipulator, self.init_pose)


    pdb.set_trace()


    if reached_init != 0:
      print("ERROR: Failed to reach init pose. Exiting...")
      sys.exit(1)
    else:
      print("Reached init pose successfully.")
      print("[start test runs]> press enter to continue with test runs...")
      input()



    for i in range(self.testrun_loop):
      print("=== Starting test run loop #%d/%d ===" % (i+1, self.testrun_loop))


      # prompt user to proceed with test run, press enter to continue, or ctrl-c to exit
      input("[test_run %2d:%2d]> Press Enter to continue with test run loop..." % (i+1, self.testrun_loop))




      # print joint angle record command and ros bag record command with proper output path and filename
      traj_record_cmd = "rosrun baxter_tools joint_trajectory_recorder.py --lim b %s --output %s" % (limb, os.path.join(self.test_dir, "%s_%s_traj_record.csv" % (self.test_name, limb)))
      rosbag_record_cmd = "rosbag record -O %s /robot/joint_states /robot/limb/%s/joint_command" % (os.path.join(self.test_dir, "%s_%s.bag" % (self.test_name, limb)), limb)
      print("Joint trajectory record command:\n%s\n" % traj_record_cmd)
      print("ROS bag record command:\n%s\n" % rosbag_record_cmd)
      input("Press Enter to continue with test run or press ctrl+c to exit...")


      self.mov_ee_stack(manipulator, stk_wps)

      print("=== Completed test run loop #%d/%d ===" % (i+1, self.testrun_loop))
      rospy.sleep(self.post_mv_stk_sleep_secs)


    print("=== Completed all %d test run loops ===" % self.testrun_loop)
    print("Test completed: %s" % self.test_name)
    print("Test complete. Exiting...")
    pdb.set_trace()

    # self.mov_ee_stack(manipulator, stk_wps)

    # manipulator.load_waypoints_var(waypoints, loop_lim)
    # manipulator.exec_all_wps(manipulator.waypoints)
    # Register clean shutdown
    manipulator.clean_shutdown()
    rospy.on_shutdown(manipulator.clean_shutdown)
    rospy.loginfo("End of test: %s" % self.test_name)

    rospy.loginfo("[%s]:Shutting down node." % (script_name))


    # waypoints = parse_waypoints()

    # prompt user: the arm will move to init pose and config. Proceed? (y/n)
    # if no, exit

    # move arm to init pose and config (blocking), use joint angles

    # prompt user:
    #  - test info: test name, testrun loop count, waypoint loop count, wp_pair, wp1.wp_name, wp2.wp_name
    #  - ros baxter joint trajectory record command with proper output path and filename
    #  - ros bag record command with proper output path and filename
    # proceed with test run? (y/n)
    # if no, exit
    # test_name: XXX| test_run_loop: N | waypoint_loop: M | wp_pair: P |
      # start ros bag record command (non-blocking)
      # start joint trajectory record command (non-blocking)
      # ready to run test. Press Enter to continue...
      # run test: loop
        # move to wp1 (blocking)
        # move to wp2 (blocking)
      # end loop

    # prompt user press Enter to continue with test run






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
  parser.add_argument("--testsession_dir", default=TESTSET_DIR, \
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
  pdb.set_trace()

if __name__ == "__main__":
  main()
  print("[ln:0137]> End of main().\n")

# EOF
