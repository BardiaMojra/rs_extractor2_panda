#!/usr/bin/env python


"""
Baxter RSDK Inverse Kinematics Example
"""
import math
import sys
import time

import rospy
from geometry_msgs.msg import Pose

import moveit_commander


## --------------------------------------- config
LIMB = 'left'
WP_POSE_TOL = 0.03 # m
WP_QUAT_TOL = 0.01 # q
PUB_RATE = 100 # hz
TCP_POSE_SPEED = .05 # m/s
TCP_QUAT_SPEED = .005 # q/s
TCP_POSE_ACC = .005 # m/s^2
TCP_QUAT_ACC = .005 # q/s^2
IK_TCP_POS_STEP_SIZE = TCP_POSE_SPEED / PUB_RATE # m
IK_TCP_QUAT_STEP_SIZE = TCP_QUAT_SPEED / PUB_RATE # q
JOINTANGLE_ACCURACY = 0.01 # rad
JOINTANGLE_TIMEOUT = 20.0 # seconds
# WPLA_JA_ORDER = [ 'left_e0', 'left_e1', 'left_s0', 'left_s1', 'left_w0', 'left_w1', 'left_w2']
WPLA_JA_ORDER = [ 'left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2'] ## SWAPPED COLUMN
# ROB_JA_ORDER = [ 'left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2']
JA_SPEED = .03 # rad/s



EEF_STEP = .01 # m - eef_step (resolution in meters)
JUMP_THRESHOLD = 0.0 # jump_threshold
CARTESIAN_FRACTION_REQUIRED = 0.999
EXEC_VEL_SCALE = 0.10
EXEC_ACC_SCALE = 0.10
STATE_WAIT_TIMEOUT = 8.0  # seconds (wall time)
STATE_MAX_AGE = 1.0       # seconds (ROS time)


WPLA_NUM    = 0
WPLA_NAME   = 1
WPLA_POSE_X = 2
WPLA_POSE_Y = 3
WPLA_POSE_Z = 4
WPLA_QUAT_X = 5
WPLA_QUAT_Y = 6
WPLA_QUAT_Z = 7
WPLA_QUAT_W = 8
WPLA_JA_0   = 9
WPLA_JA_1   = 10
WPLA_JA_2   = 11
WPLA_JA_3   = 12
WPLA_JA_4   = 13
WPLA_JA_5   = 14
WPLA_JA_6   = 15

wp_init = [0, "init", 0.507100, 1.051865, 0.565181, -0.575703, 0.454212, 0.260173, 0.628146,-0.8260486542762953, -0.43603403895642884, 1.7878546082804496, 1.727262367158976,  -2.2975197250553783, 0.5050631744112725, 0.6638301859574128]
wp_l1   = [ 1,  "l1", 0.290560, 1.366453, 0.516789, -0.575703, 0.454212, 0.260173, 0.628146,  0.08551942892461181, -0.0161067982727968, 1.9615779325084728, 0.88970885697354,   0.6312330942148477, -0.4486893804564835, -3.0426508927707183]
wp_l2   = [ 2,  "l2", 0.315034, 1.146965, 0.567392, -0.575703, 0.454212, 0.260173, 0.628146, -0.39500005288049406,  0.1292378813793461, 2.0091313369329207, 1.7721313052046241, 0.3405437349105618, -0.7470486437001965, -2.811403288996992]
wp_l3   = [ 3,  "l3", 0.353499, 0.946897, 0.592015, -0.575703, 0.454212, 0.260173, 0.628146, -0.6676651379271263,   0.1361407949248304, 2.265689623706756,  2.1935925266761416, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
wp_l4   = [ 4,  "l4", 0.404632, 1.382839, 0.483329, -0.575703, 0.454212, 0.260173, 0.628146,  0.21629129109184334,  0.1188835110611195, 2.3048061337978343, 0.6101408583814233, 0.3704563602743274, -0.3673883986985566, -3.0541557486798587]
wp_l5   = [ 5,  "l5", 0.302850, 1.261027, 0.400387, -0.575703, 0.454212, 0.260173, 0.628146, -0.13230584295511694,  0.3666214083046138, 1.9673303604630432, 1.4818254410973097, -0.026077673394052, -0.7232719414879726, -2.607383844208232]
wp_l6   = [ 6,  "l6", 0.196939, 1.052579, 0.500261, -0.575703, 0.454212, 0.260173, 0.628146, -0.4663301595171658,  -0.0383495196971353, 1.9220779272204234, 2.1406701894940947,  0.462878702744423, -1.0496263541105944, -2.5003886842532244]
wp_l7   = [ 7,  "l7", 0.278989, 1.402958, 0.226684, -0.575703, 0.454212, 0.260173, 0.628146,  0.2132233295160725,   0.3823447113804393, 2.0129662889026343, 0.6308495990178764, -0.746281653306253, -0.1135145783035206, -1.949689581402361]
wp_l8   = [ 8,  "l8", 0.224919, 1.236673, 0.252189, -0.575703, 0.454212, 0.260173, 0.628146, -0.1587670115461403,   0.4659466643201944, 1.721893434401377,  1.5750147739613485, -0.231247603773726, -0.7915340865488735, -2.1000196986151316]
wp_l9   = [ 9,  "l9", 0.222952, 1.115171, 0.262770, -0.575703, 0.454212, 0.260173, 0.628146, -0.36201946594095763,  0.4824369577899626, 1.4657186428245128, 1.9163254992658532, -0.546480655684178, -1.0289176134741413, -1.9750002644024702]
wp_c1   = [ 10, "c1", 0.471203, 1.329554, 0.616611, -0.575703, 0.454212, 0.260173, 0.628146,  0.00038349519697135, -0.3792767498046685, 1.5431846726127263, 0.5679563867145745, -1.515573018430788,  0.3025777104103979, -0.6638301859574128]
wp_c2   = [ 11, "c2", 0.445509, 1.161250, 0.605116, -0.575703, 0.454212, 0.260173, 0.628146, -0.5460971604872072,  -0.4391020005321996, 1.7951410170229054, 1.275888520323693,  -1.477990489127596,  0.4740000634565928, -0.4452379236837413]
wp_c3   = [ 12, "c3", 0.363156, 0.965861, 0.588572, -0.575703, 0.454212, 0.260173, 0.628146, -0.952602069276842,   -0.3236699462438223, 2.117660477675814,  1.8983012250081994, -1.645194395007106,  0.6611457195786133,  0.02684466378799474]
wp_c4   = [ 13, "c4", 0.513552, 1.320211, 0.506787, -0.575703, 0.454212, 0.260173, 0.628146, -0.0548398131669035,   0.0993252560155805, 2.227723599206592,  0.7175195135334023, -1.870689570826262,  0.3102476143498249, -0.9637234299890112]
wp_c5   = [ 14, "c5", 0.473434, 1.147849, 0.515840, -0.575703, 0.454212, 0.260173, 0.628146, -0.6350680461845613,  -0.5016117176385303, 1.4944807825973643, 1.3947720313848124, -1.009742853625573,  0.1012427320004373, -0.656543777214957]
wp_c6   = [ 15, "c6", 0.407304, 0.926258, 0.507701, -0.575703, 0.454212, 0.260173, 0.628146, -1.2352380294447294,  -0.7374612637759127, 1.7126895496740644, 2.0708740636453085, -0.462495207547452, -0.1641359443037392, -0.826815644670238]
wp_c7   = [ 16, "c7", 0.527163, 1.351736, 0.294569, -0.575703, 0.454212, 0.260173, 0.628146, 0.03681553890924993,   0.1127475879095779, 1.7464371270075436, 0.4467719044716267, -1.296213765763174,  0.0759320490003279, -0.9391797373828445]
wp_c8   = [ 17, "c8", 0.529186, 1.141731, 0.241844, -0.575703, 0.454212, 0.260173, 0.628146, -0.616276781532965,    0.5537670644266344, 1.8449953926291813, 1.4557477677032578, -2.495786741889568,  0.2197427478645855,  0.2718980946526896]
wp_c9   = [ 18, "c9", 0.520153, 1.003946, 0.199125, -0.575703, 0.454212, 0.260173, 0.628146, -0.8697671067310296,   0.0084368943333697, 1.1965050145506226, 1.8189177192351293, -0.723271941487972, -0.5119660879567568, -1.4733885467639398]
wp_r1   = [ 19, "r1", 0.676339, 1.221743, 0.658843, -0.575703, 0.454212, 0.260173, 0.628146, -0.19673303604630432, -0.2469709068495516, 1.8768254939778037, 0.4483058852595121, -1.004757416064946,  0.2991262536376556, -1.472238061173026]
wp_r2   = [ 20, "r2", 0.700124, 1.035409, 0.625299, -0.575703, 0.454212, 0.260173, 0.628146, -0.7754272882760767,  -0.2657621715011479, 1.889097340280887,  1.1504855909140603, -1.237539000626557,  0.4114903463502622, -0.9476166317162144]
wp_r3   = [ 21, "r3", 0.641043, 0.925350, 0.626877, -0.575703, 0.454212, 0.260173, 0.628146, -1.07953897947436,    -0.3390097541226764, 1.9493060862053895, 1.5075196192943903, -1.234854534247758,  0.4486893804564835, -0.7738933074881912]
wp_r4   = [ 22, "r4", 0.694849, 1.245123, 0.553874, -0.575703, 0.454212, 0.260173, 0.628146, -0.13460681413694506, -0.0418009764698775, 2.1399031991001523, 0.4555922940019679, -1.401291449733325,  0.2531068300010932, -1.4308205799001197]
wp_r5   = [ 23, "r5", 0.775117, 1.073463, 0.506922, -0.575703, 0.454212, 0.260173, 0.628146, -0.5633544443509182,   0.0383495196971353, 2.1598449493426624, 0.9809807138527221, -1.804344901750218,  0.6005534784571395, -0.7830971922155037]
wp_r6   = [ 24, "r6", 0.763780, 0.936668, 0.476401, -0.575703, 0.454212, 0.260173, 0.628146, -0.9564370212465555,   0.0011504855909140, 1.9558255045539026, 1.4419419406122889, -1.791689560250163,  0.5388107517447516, -0.3673883986985566]
wp_r7   = [ 25, "r7", 0.793732, 1.186533, 0.343696, -0.575703, 0.454212, 0.260173, 0.628146, -0.2542573155920073,   0.2339320701525256, 2.0455633806451994, 0.5886651273510275,  0.771208841109391, -0.0820679721518696, -3.024243123316093]
wp_r8   = [ 26, "r8", 0.638581, 1.076137, 0.433897, -0.575703, 0.454212, 0.260173, 0.628146, -0.7244224270788866,   0.1998009976220751, 1.8484468494019235, 1.5194079704005024,  0.426446659032145, -0.3965340336683794, -2.838247952784987]
wp_r9   = [ 27, "r9", 0.649395, 0.925262, 0.389231, -0.575703, 0.454212, 0.260173, 0.628146, -1.076471017898589,   -0.0575242795457030, 1.6866118762800124, 1.840393450265525,   0.670349604305925, -0.4670971499111085, -2.722432403299638]

test_wps = [wp_init, wp_l1, wp_l2, wp_l3, wp_l4, wp_init]
test_wps = [wp_init, wp_c1, wp_c2, wp_c3, wp_c4, wp_init]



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


def wait_for_fresh_robot_state(robot, timeout_sec=STATE_WAIT_TIMEOUT, max_age_sec=STATE_MAX_AGE):
  start_wall = time.time()
  last_reason = "no state received yet"

  while not rospy.is_shutdown() and (time.time() - start_wall) < timeout_sec:
    now = rospy.Time.now()
    use_sim_time = rospy.get_param('/use_sim_time', False)
    if use_sim_time and now.to_sec() == 0.0:
      last_reason = "ROS time is 0.0 while /use_sim_time is true (missing /clock)"
      rospy.sleep(0.1)
      continue

    try:
      state = robot.get_current_state()
    except Exception as exc:
      last_reason = "robot.get_current_state() failed: %s" % exc
      rospy.sleep(0.1)
      continue

    joint_state = state.joint_state
    if not joint_state.name:
      last_reason = "joint_state is empty"
      rospy.sleep(0.1)
      continue

    stamp = joint_state.header.stamp
    if stamp.to_sec() == 0.0:
      last_reason = "joint_state stamp is 0.0"
      rospy.sleep(0.1)
      continue

    age = (now - stamp).to_sec()
    if age < 0.0:
      last_reason = "joint_state timestamp is in the future by %.3fs" % (-age)
      rospy.sleep(0.1)
      continue
    if age > max_age_sec:
      last_reason = "joint_state is stale by %.3fs (max %.3fs)" % (age, max_age_sec)
      rospy.sleep(0.1)
      continue

    return True, age, len(joint_state.name), "fresh"

  return False, None, None, last_reason


def main():
  moveit_commander.roscpp_initialize(sys.argv)
  rospy.init_node('baxter_cartesian_move')

  robot = moveit_commander.RobotCommander()
  group = moveit_commander.MoveGroupCommander("left_arm")
  group.allow_replanning(True)
  group.set_planning_time(10.0)
  group.set_num_planning_attempts(5)
  group.set_goal_position_tolerance(WP_POSE_TOL)
  group.set_goal_orientation_tolerance(WP_QUAT_TOL)
  group.set_max_velocity_scaling_factor(EXEC_VEL_SCALE)
  group.set_max_acceleration_scaling_factor(EXEC_ACC_SCALE)

  state_ok, state_age, state_joint_count, state_reason = wait_for_fresh_robot_state(
      robot, timeout_sec=STATE_WAIT_TIMEOUT, max_age_sec=STATE_MAX_AGE
  )
  if not state_ok:
    rospy.logerr("No fresh robot state available: %s", state_reason)
    rospy.logerr("use_sim_time=%s ros_time=%.3f", rospy.get_param('/use_sim_time', False), rospy.Time.now().to_sec())
    rospy.logerr("Published JointState topics: %s", get_joint_state_topics())
    moveit_commander.roscpp_shutdown()
    return 5
  rospy.loginfo("Current robot state is fresh (joints=%d, age=%.3fs).", state_joint_count, state_age)

  waypoint_labels = [wp[WPLA_NAME] for wp in test_wps]
  waypoints = load_wps_moveit(test_wps)
  if not waypoints:
    rospy.logerr("No waypoints configured.")
    moveit_commander.roscpp_shutdown()
    return 1

  for idx, target in enumerate(waypoints):
    label = waypoint_labels[idx]
    current = group.get_current_pose().pose
    pos_err = pose_position_error(current, target)
    quat_err = pose_orientation_error_rad(current, target)
    if pos_err < WP_POSE_TOL and quat_err < WP_QUAT_TOL:
      rospy.loginfo(
          "WP %d/%d '%s' already reached (pos_err=%.4fm quat_err=%.4frad).",
          idx + 1, len(waypoints), label, pos_err, quat_err
      )
      continue

    group.set_start_state_to_current_state()
    plan, fraction = group.compute_cartesian_path(
        [target],
        EEF_STEP,
        JUMP_THRESHOLD
    )
    points = len(plan.joint_trajectory.points)
    rospy.loginfo(
        "WP %d/%d '%s': fraction=%.3f points=%d pos_err=%.4fm quat_err=%.4frad",
        idx + 1, len(waypoints), label, fraction, points, pos_err, quat_err
    )

    if fraction < CARTESIAN_FRACTION_REQUIRED:
      rospy.logerr(
          "Skipping execution for '%s': incomplete Cartesian plan (fraction=%.3f).",
          label, fraction
      )
      moveit_commander.roscpp_shutdown()
      return 2

    if points == 0:
      rospy.logerr("Skipping execution for '%s': no trajectory points.", label)
      moveit_commander.roscpp_shutdown()
      return 3

    # Retime to keep Baxter's joint trajectory controller happier.
    try:
      plan = group.retime_trajectory(robot.get_current_state(), plan, EXEC_VEL_SCALE, EXEC_ACC_SCALE)
    except TypeError:
      plan = group.retime_trajectory(robot.get_current_state(), plan, EXEC_VEL_SCALE)
    except Exception as exc:
      rospy.logwarn("Retime failed for '%s': %s. Executing unretimed plan.", label, exc)

    ok = group.execute(plan, wait=True)
    group.stop()
    if not ok:
      rospy.logerr("Controller execution failed at waypoint '%s'.", label)
      moveit_commander.roscpp_shutdown()
      return 4

    rospy.sleep(0.2)

  group.stop()
  group.clear_pose_targets()
  moveit_commander.roscpp_shutdown()
  rospy.loginfo("All %d waypoints executed successfully.", len(waypoints))
  return 0

if __name__ == '__main__':
    sys.exit(main())
