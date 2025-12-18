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
import yaml


import pdb


from geometry_msgs.msg import (
    PoseStamped,
    Pose,
    Point,
    Quaternion,
)
from std_msgs.msg import Header
from sensor_msgs.msg import JointState
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest

from baxter_core_msgs.srv import (
    SolvePositionIK,
    SolvePositionIKRequest,
)


# --------------------------------------------------------------------- config
limb = "left" # right or left
speed = 0.3 # joint speed ratio (0.0 to 1.0)
tcp_speed_mps = 0.3 # desired TCP linear speed (m/s)
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
node_name = "baxter_ee_auto_mover_%s" % limb
script_name = os.path.basename(__file__)
post_wp_gen_sleep_secs = 1 # seconds
waypoints_num = 100 # number of 6D waypoints
loop_lim = 0
waypoints_npfile = "/home/smerx/ros_ws/src/rs_extractor2/scripts/lee_rob.txt"
init_pose_xyz = [0.467657276182, 1.03632715358, 0.562434023692] # center center
speed_config_path = "/home/smerx/bags/dataset_session_001/mov_ee_init_pos_config.yaml"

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
    try:
      self.moveit_ik = rospy.ServiceProxy("compute_ik", GetPositionIK)
    except Exception:
      self.moveit_ik = None
    # Optional MoveIt IK service (KDL DLS-style solver) for simulation fallback
    try:
      self.moveit_ik = rospy.ServiceProxy("compute_ik", GetPositionIK)
    except Exception:
      self.moveit_ik = None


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
    Computes inverse kinematics for a given 6D pose, then follows a Cartesian
    straight line toward it with approximate constant TCP speed.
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

    rospy.loginfo("Requesting IK for pose: pos=(%.3f, %.3f, %.3f) ori=(%.3f, %.3f, %.3f, %.3f)",
                  float(waypoint[0]), float(waypoint[1]), float(waypoint[2]), rot_x, rot_y, rot_z, rot_w)

    limb_joints, source = self._compute_ik_with_fallback(ps, waypoint, allow_fallback)
    if limb_joints is None:
      rospy.logerr("IK failed for pose even after fallback.")
      return 1

    rospy.loginfo("IK success via %s", source)
    self._limb.set_joint_position_speed(self._speed)
    self._follow_cartesian(ps)
    return 0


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

  def _compute_baxter_ik(self, pose_stamped, waypoint):
      """
      Call Baxter IK service with current joint seed.
      """
      ikreq = SolvePositionIKRequest()
      ikreq.pose_stamp = [pose_stamped]
      ikreq.seed_mode = ikreq.SEED_CURRENT

      current_js = self._limb.joint_angles()
      seed = JointState()
      seed.name = list(current_js.keys())
      seed.position = [current_js[n] for n in seed.name]
      ikreq.seed_angles = [seed]

      try:
        rospy.wait_for_service(self.ik_nodespace, 2.0)
        resp = self.iksvc(ikreq)
      except (rospy.ServiceException, rospy.ROSException) as e:
        rospy.logwarn("Baxter IK service call failed: %s" % (e,))
        return None

      resp_seeds = struct.unpack('<%dB' % len(resp.result_type),
                                 resp.result_type)
      if not resp.isValid or resp_seeds[0] == resp.RESULT_INVALID:
        seed_str = {
                    ikreq.SEED_USER: 'User Provided Seed',
                    ikreq.SEED_CURRENT: 'Current Joint Angles',
                    ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                   }.get(resp_seeds[0], 'None/invalid')
        rospy.logwarn("Baxter IK failed (seed used: %s)." % seed_str)
        return None
      return dict(zip(resp.joints[0].name, resp.joints[0].position))

  def _compute_moveit_ik(self, pose_stamped):
      """
      Call MoveIt compute_ik service (KDL DLS-based) as fallback.
      """
      if self.moveit_ik is None:
        return None
      try:
        rospy.wait_for_service("compute_ik", 2.0)
      except rospy.ROSException as e:
        rospy.logwarn("MoveIt compute_ik unavailable: %s" % e)
        return None

      req = GetPositionIKRequest()
      req.ik_request.group_name = limb + "_arm"
      req.ik_request.ik_link_name = limb + "_gripper"
      req.ik_request.pose_stamped = pose_stamped
      req.ik_request.timeout = rospy.Duration(0.5)
      req.ik_request.attempts = 5

      current_js = self._limb.joint_angles()
      req.ik_request.robot_state.joint_state.name = list(current_js.keys())
      req.ik_request.robot_state.joint_state.position = [current_js[n] for n in req.ik_request.robot_state.joint_state.name]

      try:
        resp = self.moveit_ik(req)
      except (rospy.ServiceException, rospy.ROSException) as e:
        rospy.logwarn("MoveIt IK call failed: %s" % (e,))
        return None

      if resp.error_code.val != resp.error_code.SUCCESS:
        rospy.logwarn("MoveIt IK failed with code %s" % resp.error_code.val)
        return None

      sol_js = resp.solution.joint_state
      sol_dict = dict(zip(sol_js.name, sol_js.position))
      ordered = {}
      for n in self._limb.joint_names():
        if n in sol_dict:
          ordered[n] = sol_dict[n]
      return ordered if ordered else None

  def _compute_ik_with_fallback(self, pose_stamped, waypoint, allow_fallback):
      limb_joints = self._compute_baxter_ik(pose_stamped, waypoint)
      ik_source = "baxter_ik"
      if limb_joints is None and self.moveit_ik is not None:
        limb_joints = self._compute_moveit_ik(pose_stamped)
        ik_source = "moveit_dls"

      if limb_joints is None and allow_fallback:
        fallback = np.array(waypoint, dtype=float)
        fallback[0] = np.clip(fallback[0], 0.3, 0.8)
        fallback[1] = np.clip(fallback[1], -0.6, 0.6)
        fallback[2] = np.clip(fallback[2], 0.1, 0.8)
        if not np.allclose(fallback[:3], waypoint[:3], atol=1e-4):
          rospy.logwarn("Retrying IK with clipped pose for sim reachability: (%0.3f, %0.3f, %0.3f)" %
                        (fallback[0], fallback[1], fallback[2]))
          return self._compute_ik_with_fallback(pose_stamped, fallback, False)
      if limb_joints is None:
        return None, None
      return limb_joints, ik_source

  def _follow_cartesian(self, target_pose):
      """
      Move along a straight line to target_pose using small Cartesian steps
      with approximate constant TCP speed.
      """
      current_pose = self._limb.endpoint_pose()
      if current_pose is None:
        rospy.logwarn("No current endpoint pose; skipping cartesian follow.")
        return
      cx, cy, cz = current_pose['position'].x, current_pose['position'].y, current_pose['position'].z
      tx, ty, tz = target_pose.pose.position.x, target_pose.pose.position.y, target_pose.pose.position.z
      dx, dy, dz = tx - cx, ty - cy, tz - cz
      dist = max(np.sqrt(dx*dx + dy*dy + dz*dz), 1e-6)
      step_time = 0.1
      steps = max(5, int(dist / (tcp_speed_mps * step_time)) + 1)

      for i in range(1, steps + 1):
        alpha = float(i) / steps
        interp_pose = PoseStamped()
        interp_pose.header.stamp = rospy.Time.now()
        interp_pose.header.frame_id = target_pose.header.frame_id
        interp_pose.pose.position = Point(x=cx + alpha * dx,
                                          y=cy + alpha * dy,
                                          z=cz + alpha * dz)
        interp_pose.pose.orientation = target_pose.pose.orientation

        joints, src = self._compute_ik_with_fallback(interp_pose,
                                                     [interp_pose.pose.position.x,
                                                      interp_pose.pose.position.y,
                                                      interp_pose.pose.position.z],
                                                     False)
        if joints is None:
          rospy.logwarn("IK failed during cartesian step %d/%d; stopping motion." % (i, steps))
          return
        self._limb.move_to_joint_positions(joints,
                                           timeout=step_time * 2.0,
                                           threshold=self._accuracy)

def write_speed_config():
  """
  Persist the TCP speed used, preserving other config keys if the file exists.
  """
  dir_path = os.path.dirname(speed_config_path)
  if dir_path:
    if not os.path.isdir(dir_path):
      try:
        os.makedirs(dir_path)
      except OSError:
        pass
  cfg = {}
  if os.path.isfile(speed_config_path):
    try:
      with open(speed_config_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}
    except Exception:
      cfg = {}
  cfg['tcp_speed_mps'] = tcp_speed_mps
  try:
    with open(speed_config_path, 'w') as f:
      yaml.safe_dump(cfg, f, default_flow_style=False)
    rospy.loginfo("Wrote tcp_speed_mps=%.3f to %s", tcp_speed_mps, speed_config_path)
  except Exception as e:
    rospy.logwarn("Failed to write speed config %s: %s", speed_config_path, e)



def main():


  rospy.loginfo("[%s]:Initializing node: %s ... " % (script_name, node_name))
  rospy.init_node(node_name, anonymous=True)
  write_speed_config()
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
