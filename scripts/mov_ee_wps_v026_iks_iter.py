#!/usr/bin/env python


"""
Baxter RSDK Inverse Kinematics Example
"""
import argparse
import struct
import sys
from tkinter import W

import numpy as np

import rospy
import baxter_interface, baxter_pykdl
from PyKDL import Rotation as R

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
np.set_printoptions(formatter={'float': '{:.4g}'.format})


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
JOINTANGLE_ACCURACY = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad
JOINTANGLE_TIMEOUT = 20.0 # seconds
# WPLA_JA_ORDER = [ 'left_e0', 'left_e1', 'left_s0', 'left_s1', 'left_w0', 'left_w1', 'left_w2']
WPLA_JA_ORDER = [ 'left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2'] ## SWAPPED COLUMN
# ROB_JA_ORDER = [ 'left_s0', 'left_s1', 'left_e0', 'left_e1', 'left_w0', 'left_w1', 'left_w2']
JA_SPEED = .03 # rad/s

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


def get_quat_w(err_xyz):
  x = err_xyz[0]
  y = err_xyz[1]
  z = err_xyz[2]
  w = np.sqrt(1 - x**2 - y**2 - z**2)
  return np.array([x, y, z, w])

def unroll_quaternion(cur_xyzw):
  if cur_xyzw[3] < 0:
    return -cur_xyzw
  else:
    return cur_xyzw


class manipulation_manager(object): # manipulation manager
  def __init__(self):
    # ----------------------------------- load config
    self._arm = LIMB
    self._wp_pose_tol = WP_POSE_TOL
    self._wp_quat_tol = WP_QUAT_TOL
    self._pub_rate = PUB_RATE
    self._tcp_pose_speed = TCP_POSE_SPEED
    self._tcp_quat_speed = TCP_QUAT_SPEED
    self._tcp_pose_acc = TCP_POSE_ACC
    self._tcp_quat_acc = TCP_POSE_ACC
    self._ik_tcp_pos_step_size = IK_TCP_POS_STEP_SIZE
    self._ik_tcp_quat_step_size = IK_TCP_QUAT_STEP_SIZE
    self._jointangle_tolerance = JOINTANGLE_ACCURACY
    self._jointangle_timeout = JOINTANGLE_TIMEOUT
    self._wpla_ja_order = WPLA_JA_ORDER
    self._ja_speed = JA_SPEED
    # init IK SERVICE CLINENT NODE (the only node)
    rospy.init_node("rsdk_ik_service_client")
    self.rate = rospy.Rate(self._pub_rate)
    self.ikns = "ExternalTools/" + self._arm + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ikns, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()

    # ------------- Create baxter_interface limb instance
    self._left_arm = baxter_interface.limb.Limb(self._arm)
    self._left_joint_names = self._left_arm.joint_names()
    # --------------------------  Verify robot is enabled
    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()


  def get_quat_err_old(self, des_xyzw, curr_xyzw):
    des_xyzw = unroll_quaternion(des_xyzw)
    curr_xyzw = unroll_quaternion(curr_xyzw)

    des_q = R.Quaternion(des_xyzw[0], des_xyzw[1], des_xyzw[2], des_xyzw[3])
    cur_q = R.Quaternion(curr_xyzw[0], curr_xyzw[1], curr_xyzw[2], curr_xyzw[3])

    pdb.set_trace()
    if np.dot(des_q.GetQuaternion(), cur_q.GetQuaternion()) < 0: # ensure shortest rotation - due to double cover issue
      des_xyzw = -des_xyzw
      des_q = R.Quaternion(des_xyzw[0], des_xyzw[1], des_xyzw[2], des_xyzw[3])
      print("[0160]> des_q: %s" % str(des_q))

    err_q = des_q.GetQuaternion().inverse() * cur_q.GetQuaternion()
    err_q = err_q.normalized()
    print("[0162]. q_err: %s" % str(err_q))
    pdb.set_trace()


    err_q_mag = np.sqrt(err_q.x**2 + err_q.y**2 + err_q.z**2)
    err_xyzw = np.array([err_q.x, err_q.y, err_q.z, err_q.w])

    return err_xyzw, err_q_mag, err_q


  def get_quat_err(self, des_xyzw, cur_xyzw):
    """
    Computes orientation error for Jacobian IK.
    Format: [x, y, z, w]
    """
    # 1. Shortest path check (4D Dot Product)
    # Including the last term (w) is essential
    dot = np.dot(cur_xyzw, des_xyzw)
    if dot < 0.0:
        des_xyzw = -des_xyzw

    # 2. Compute Error Quaternion: q_e = des_xyzw * q_current_inv
    # Extract components (w is last)
    x1, y1, z1, w1 = des_xyzw

    # q_current_inv (conjugate) is [-x, -y, -z, w]
    x2, y2, z2, w2 = -cur_xyzw[0], -cur_xyzw[1], -cur_xyzw[2], cur_xyzw[3]

    # Hamilton Product logic adjusted for [x, y, z, w] layout:
    w_e = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x_e = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y_e = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z_e = w1*z2 + x1*y2 - y1*x2 + z1*w2

    # 3. Extract 3D Angular Error Vector (e_o)
    # The sign of w_e ensures we take the shortest path in the log map
    sign = 1.0 if w_e >= 0 else -1.0
    err_xyz = 2.0 * sign * np.array([x_e, y_e, z_e])

    err_mag = np.sqrt(err_xyz[0]**2 + err_xyz[1]**2 + err_xyz[2]**2)

    return err_xyz, err_mag






  def check_wp_reached(self, wp):
    '''
    Docstring for check_wp_reached

    :param self: self
    :param wp: in wp list format
    '''

    curr_xyz = np.array(self._left_arm.endpoint_pose()['position'])
    cur_xyzw = np.array(self._left_arm.endpoint_pose()['orientation'])
    cur_xyzw = unroll_quaternion(cur_xyzw)
    wp_xyz = np.array(wp[WPLA_POSE_X:WPLA_POSE_Z+1])
    wp_xyzw = np.array(wp[WPLA_QUAT_X:WPLA_QUAT_W+1])
    wp_xyzw = unroll_quaternion(wp_xyzw)

    err_xyz = wp_xyz - curr_xyz
    err_xyz_mag = np.linalg.norm(err_xyz)
    q_err_xyz, q_err_mag = self.get_quat_err(wp_xyzw, cur_xyzw)
    # err_xyzw_mag = np.linalg.norm(err_xyzw)

    # print("[0219]> err_xyz = %s" % err_xyz)
    # print("[0220]> err_xyz_mag = %f" % err_xyz_mag)
    # print("[0221]> err_xyzw = %s" % err_xyzw)
    # print("[0222]> err_xyzw_mag = %f" % err_q_mag)

    wp_reached = False
    if err_xyz_mag < self._wp_pose_tol and q_err_mag < self._wp_quat_tol:
      wp_reached = True
      print("[0184]> WP %s reached." % wp[WPLA_NAME])
      print("[0185]> err_xyz_mag = %f, err_xyzw_mag = %f" % (err_xyz_mag, q_err_mag))
    else:
      wp_reached = False
      print("[0184]> WP %s NOT reached." % wp[WPLA_NAME])
      print("[0185]> err_xyz_mag = %f, err_xyzw_mag = %f" % (err_xyz_mag, q_err_mag))

    return wp_reached, err_xyz_mag, q_err_mag, err_xyz, q_err_xyz



  def move_to_init_pose(self, wp_init):

    # pdb.set_trace()
    print("[0204]> self._left_arm.joint_names(): \n%s" % str(self._left_arm.joint_names()))
    print("[0206]> WPLA_JA_ORDER: \n%s" % str(self._wpla_ja_order))
    # pdb.set_trace()

    self._left_arm.set_joint_position_speed(self._ja_speed)

    # ja_robot = reorder_joint_angles(wp_ja,
    #                                 wp.get("jointangle_labels", jointangle_labels),
    #                                 manipulator._joint_names)

    print("[0265]> len(wp_init[WPLA_JA_0:WPLA_JA_6+1]): %d" % len(wp_init[WPLA_JA_0:WPLA_JA_6+1]))
    # print("[]>")
    # print("[]>")
    # print("[]>")

    self._left_arm.move_to_joint_positions(dict(zip(self._wpla_ja_order, \
      wp_init[WPLA_JA_0:WPLA_JA_6+1])),
                                        timeout=self._jointangle_timeout,
                                        threshold=self._jointangle_tolerance)

    init_reached, _, _, _, _ = self.check_wp_reached(wp_init)
    return init_reached


  def compute_next_increment_wp_pose(self, err_xyz_mag, cur_xyz, wp_xyz):
    """Compute the next Cartesian step toward the target waypoint."""
    if err_xyz_mag <= self._ik_tcp_pos_step_size:
      return wp_xyz.copy()
    t = self._ik_tcp_pos_step_size / err_xyz_mag
    nwp_xyz = cur_xyz + t * (wp_xyz - cur_xyz)
    return nwp_xyz


  def compute_next_increment_wp_quat(self, err_q_mag, cur_xyzw, wp_xyzw):
    """Compute the next quaternion step toward the target waypoint."""
    wp_xyzw = wp_xyzw.copy()
    if np.dot(cur_xyzw, wp_xyzw) < 0.0:
      wp_xyzw = -wp_xyzw

    if err_q_mag <= self._ik_tcp_quat_step_size:
      nwp_xyzw = wp_xyzw
    else:
      t = self._ik_tcp_quat_step_size / err_q_mag
      nwp_xyzw = cur_xyzw + t * (wp_xyzw - cur_xyzw)

    nwp_xyzw = nwp_xyzw / np.linalg.norm(nwp_xyzw)
    nwp_xyzw = unroll_quaternion(nwp_xyzw)
    return nwp_xyzw



  def move_to_wp(self, wp):




    # get cur_xyzxyzw
    cur_pose = self._left_arm.endpoint_pose()
    cur_xyz = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
    cur_xyzw = np.array([cur_pose['orientation'].x, cur_pose['orientation'].y, cur_pose['orientation'].z, cur_pose['orientation'].w])
    cur_xyzw = unroll_quaternion(cur_xyzw)
    wp_xyz = np.array(wp[WPLA_POSE_X:WPLA_POSE_Z+1])
    wp_xyzw = np.array(wp[WPLA_QUAT_X:WPLA_QUAT_W+1])
    wp_xyzw = unroll_quaternion(wp_xyzw)

    wp_reached, err_xyz_mag, err_q_mag, err_xyz, err_xyzw = self.check_wp_reached(wp)
    while not rospy.is_shutdown() and not wp_reached:



      cur_pose = self._left_arm.endpoint_pose()
      cur_xyz = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
      cur_xyzw = np.array([cur_pose['orientation'].x, cur_pose['orientation'].y, cur_pose['orientation'].z, cur_pose['orientation'].w])
      cur_xyzw = unroll_quaternion(cur_xyzw)
      wp_xyz = np.array(wp[WPLA_POSE_X:WPLA_POSE_Z+1])
      wp_xyzw = np.array(wp[WPLA_QUAT_X:WPLA_QUAT_W+1])
      wp_xyzw = unroll_quaternion(wp_xyzw)

      wp_reached, err_xyz_mag, err_q_mag, err_xyz, err_xyzw = self.check_wp_reached(wp)



      nX_xyz = self.compute_next_increment_wp_pose(err_xyz_mag, cur_xyz, wp_xyz)
      nQ_xyzw = self.compute_next_increment_wp_quat(err_q_mag, cur_xyzw, wp_xyzw)



      hdr = Header(stamp=rospy.Time.now(), frame_id='base')
      poses = {
          'left': PoseStamped(
              header=hdr,
              pose=Pose(
                  position=Point(
                      x = nX_xyz[0],
                      y = nX_xyz[1],
                      z = nX_xyz[2],
                  ),
                  orientation=Quaternion(
                      x = nQ_xyzw[0],
                      y = nQ_xyzw[1],
                      z = nQ_xyzw[2],
                      w = nQ_xyzw[3],
                  ),
              ),
          ),
          # 'right': PoseStamped(
          #     header=hdr,
          #     pose=Pose(
          #         position=Point(
          #             x=0.656982770038,
          #             y=-0.852598021641,
          #             z=0.0388609422173,
          #         ),
          #         orientation=Quaternion(
          #             x=0.367048116303,
          #             y=0.885911751787,
          #             z=-0.108908281936,
          #             w=0.261868353356,
          #         ),
          #     ),
          # ),
      }

      ikreq = SolvePositionIKRequest()
      ikreq.pose_stamp.append(poses[self._arm])
      try:
          rospy.wait_for_service(self.ikns, 5.0)
          resp = self.iksvc(ikreq)
      except (rospy.ServiceException, rospy.ROSException), e:
          rospy.logerr("Service call failed: %s" % (e,))
          return 1

      # Check if result valid, and type of seed ultimately used to get solution
      # convert rospy's string representation of uint8[]'s to int's
      resp_seeds = struct.unpack('<%dB' % len(resp.result_type),
                                resp.result_type)
      if (resp_seeds[0] != resp.RESULT_INVALID):
          seed_str = {
                      ikreq.SEED_USER: 'User Provided Seed',
                      ikreq.SEED_CURRENT: 'Current Joint Angles',
                      ikreq.SEED_NS_MAP: 'Nullspace Setpoints',
                    }.get(resp_seeds[0], 'None')
          print("SUCCESS - Valid Joint Solution Found from Seed Type: %s" %
                (seed_str,))
          # Format solution into Limb API-compatible dictionary
          limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
          self._left_arm.set_joint_positions(limb_joints)
          print("\nIK Joint Solution:\n %s" % limb_joints)
          print("------------------")
          print("Response Message:\n%s" % resp)
      else:
          print("INVALID POSE - No Valid Joint Solution Found.")

      wp_reached, err_xyz_mag, err_q_mag, err_xyz, err_xyzw = self.check_wp_reached(wp)

      self.rate.sleep()
      # end of while

    print("[0339]> end of move_to_wp()...")
    return wp_reached

def main():



  # init
  # load test
  # init arm
  arm = manipulation_manager()

  # prompt 1 - overview
  # move to init pose
  arm.move_to_init_pose(wp_init)

  # load wps
  tar_wps = test_wps

  for wp in tar_wps:
    print("[0113]> Moving towards %s" % wp[WPLA_NAME])

    wp_reached, _, _, _, _= arm.check_wp_reached(wp)
    while not rospy.is_shutdown() and not wp_reached:

      # move towards wp
      # compute err_xyz, err_xyz_mag, err_xyzw, err_xyzw_mag
      #
      # compute tar_wp_step_xyz, tar_wp_step_xyzw
      wp_reached = arm.move_to_wp(wp)



if __name__ == '__main__':
    sys.exit(main())
