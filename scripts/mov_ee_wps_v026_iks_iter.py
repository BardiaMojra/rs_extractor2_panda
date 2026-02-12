#!/usr/bin/env python

# Copyright (c) 2013-2015, Rethink Robotics
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. Neither the name of the Rethink Robotics nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""
Baxter RSDK Inverse Kinematics Example
"""
import argparse
import struct
import sys

import rospy
import baxter_interface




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


## --------------------------------------- config
LIMB = 'left'
WP_POSE_TOL = 0.01 # m
WP_QUAT_TOL = 0.01 # q
PUB_RATE = 100 # hz
TCP_POSE_SPEED = .01 # m/s
TCP_QUAT_SPEED = .01 # q/s
TCP_ACC = .01 # m/s^2
# IK_STEP_SIZE = 0.001 # m
IK_TCP_POS_STEP_SIZE = TCP_POSE_SPEED / PUB_RATE # m
IK_TCP_POS_STEP_SIZE = TCP_QUAT_SPEED / PUB_RATE # m
JOINTANGLE_ACCURACY = baxter_interface.settings.JOINT_ANGLE_TOLERANCE # 0.01 rad

WPLA_NUM    = 0
WPLA_NAME   = 1
WPLA_POSE_X = 2
WPLA_POSE_Y = 3
WPLA_POSE_Z = 4
WPLA_ORI_X  = 5
WPLA_ORI_Y  = 6
WPLA_ORI_Z  = 7
WPLA_ORI_W  = 8
WPLA_JA_0   = 9
WPLA_JA_1   = 10
WPLA_JA_2   = 11
WPLA_JA_3   = 12
WPLA_JA_4   = 13
WPLA_JA_5   = 14
WPLA_JA_6   = 15

wp_init = [0, "init", 0.507100, 1.051865, 0.565181, -0.575703, 0.454212, 0.260173, 0.628146, 1.7878546082804496, 1.727262367158976, -0.8260486542762953, -0.43603403895642884, -2.2975197250553783, 0.5050631744112725, 0.6638301859574128]
wp_l1   = [ 1,  "l1", 0.290560, 1.366453, 0.516789, -0.575703, 0.454212, 0.260173, 0.628146, 1.9615779325084728, 0.88970885697354,    0.08551942892461181, -0.0161067982727968, 0.6312330942148477, -0.4486893804564835, -3.0426508927707183]
wp_l2   = [ 2,  "l2", 0.315034, 1.146965, 0.567392, -0.575703, 0.454212, 0.260173, 0.628146, 2.0091313369329207, 1.7721313052046241, -0.39500005288049406,  0.1292378813793461, 0.3405437349105618, -0.7470486437001965, -2.811403288996992]
wp_l3   = [ 3,  "l3", 0.353499, 0.946897, 0.592015, -0.575703, 0.454212, 0.260173, 0.628146, 2.265689623706756,  2.1935925266761416, -0.6676651379271263,   0.1361407949248304, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
wp_l4   = [ 4,  "l4", 0.404632, 1.382839, 0.483329, -0.575703, 0.454212, 0.260173, 0.628146, 2.3048061337978343, 0.6101408583814233,  0.21629129109184334,  0.1188835110611195, 0.3704563602743274, -0.3673883986985566, -3.0541557486798587]
wp_l5   = [ 5,  "l5", 0.302850, 1.261027, 0.400387, -0.575703, 0.454212, 0.260173, 0.628146, 1.9673303604630432, 1.4818254410973097, -0.13230584295511694,  0.3666214083046138, -0.026077673394052, -0.7232719414879726, -2.607383844208232]
wp_l6   = [ 6,  "l6", 0.196939, 1.052579, 0.500261, -0.575703, 0.454212, 0.260173, 0.628146, 1.9220779272204234, 2.1406701894940947, -0.4663301595171658,  -0.0383495196971353,  0.462878702744423, -1.0496263541105944, -2.5003886842532244]
wp_l7   = [ 7,  "l7", 0.278989, 1.402958, 0.226684, -0.575703, 0.454212, 0.260173, 0.628146, 2.0129662889026343, 0.6308495990178764,  0.2132233295160725,   0.3823447113804393, -0.746281653306253, -0.1135145783035206, -1.949689581402361]
wp_l8   = [ 8,  "l8", 0.224919, 1.236673, 0.252189, -0.575703, 0.454212, 0.260173, 0.628146, 1.721893434401377,  1.5750147739613485, -0.1587670115461403,   0.4659466643201944, -0.231247603773726, -0.7915340865488735, -2.1000196986151316]
wp_l9   = [ 9,  "l9", 0.222952, 1.115171, 0.262770, -0.575703, 0.454212, 0.260173, 0.628146, 1.4657186428245128, 1.9163254992658532, -0.36201946594095763,  0.4824369577899626, -0.546480655684178, -1.0289176134741413, -1.9750002644024702]
wp_c1   = [ 10, "c1", 0.471203, 1.329554, 0.616611, -0.575703, 0.454212, 0.260173, 0.628146, 1.5431846726127263, 0.5679563867145745,  0.00038349519697135, -0.3792767498046685, -1.515573018430788,  0.3025777104103979, -0.6638301859574128]
wp_c2   = [ 11, "c2", 0.445509, 1.161250, 0.605116, -0.575703, 0.454212, 0.260173, 0.628146, 1.7951410170229054, 1.275888520323693,  -0.5460971604872072,  -0.4391020005321996, -1.477990489127596,  0.4740000634565928, -0.4452379236837413]
wp_c3   = [ 12, "c3", 0.363156, 0.965861, 0.588572, -0.575703, 0.454212, 0.260173, 0.628146, 2.117660477675814,  1.8983012250081994, -0.952602069276842,   -0.3236699462438223, -1.645194395007106,  0.6611457195786133,  0.02684466378799474]
wp_c4   = [ 13, "c4", 0.513552, 1.320211, 0.506787, -0.575703, 0.454212, 0.260173, 0.628146, 2.227723599206592,  0.7175195135334023, -0.0548398131669035,   0.0993252560155805, -1.870689570826262,  0.3102476143498249, -0.9637234299890112]
wp_c5   = [ 14, "c5", 0.473434, 1.147849, 0.515840, -0.575703, 0.454212, 0.260173, 0.628146, 1.4944807825973643, 1.3947720313848124, -0.6350680461845613,  -0.5016117176385303, -1.009742853625573,  0.1012427320004373, -0.656543777214957]
wp_c6   = [ 15, "c6", 0.407304, 0.926258, 0.507701, -0.575703, 0.454212, 0.260173, 0.628146, 1.7126895496740644, 2.0708740636453085, -1.2352380294447294,  -0.7374612637759127, -0.462495207547452, -0.1641359443037392, -0.826815644670238]
wp_c7   = [ 16, "c7", 0.527163, 1.351736, 0.294569, -0.575703, 0.454212, 0.260173, 0.628146, 1.7464371270075436, 0.4467719044716267, 0.03681553890924993,   0.1127475879095779, -1.296213765763174,  0.0759320490003279, -0.9391797373828445]
wp_c8   = [ 17, "c8", 0.529186, 1.141731, 0.241844, -0.575703, 0.454212, 0.260173, 0.628146, 1.8449953926291813, 1.4557477677032578, -0.616276781532965,    0.5537670644266344, -2.495786741889568,  0.2197427478645855,  0.2718980946526896]
wp_c9   = [ 18, "c9", 0.520153, 1.003946, 0.199125, -0.575703, 0.454212, 0.260173, 0.628146, 1.1965050145506226, 1.8189177192351293, -0.8697671067310296,   0.0084368943333697, -0.723271941487972, -0.5119660879567568, -1.4733885467639398]
wp_r1   = [ 19, "r1", 0.676339, 1.221743, 0.658843, -0.575703, 0.454212, 0.260173, 0.628146, 1.8768254939778037, 0.4483058852595121, -0.19673303604630432, -0.2469709068495516, -1.004757416064946,  0.2991262536376556, -1.472238061173026]
wp_r2   = [ 20, "r2", 0.700124, 1.035409, 0.625299, -0.575703, 0.454212, 0.260173, 0.628146, 1.889097340280887,  1.1504855909140603, -0.7754272882760767,  -0.2657621715011479, -1.237539000626557,  0.4114903463502622, -0.9476166317162144]
wp_r3   = [ 21, "r3", 0.641043, 0.925350, 0.626877, -0.575703, 0.454212, 0.260173, 0.628146, 1.9493060862053895, 1.5075196192943903, -1.07953897947436,    -0.3390097541226764, -1.234854534247758,  0.4486893804564835, -0.7738933074881912]
wp_r4   = [ 22, "r4", 0.694849, 1.245123, 0.553874, -0.575703, 0.454212, 0.260173, 0.628146, 2.1399031991001523, 0.4555922940019679, -0.13460681413694506, -0.0418009764698775, -1.401291449733325,  0.2531068300010932, -1.4308205799001197]
wp_r5   = [ 23, "r5", 0.775117, 1.073463, 0.506922, -0.575703, 0.454212, 0.260173, 0.628146, 2.1598449493426624, 0.9809807138527221, -0.5633544443509182,   0.0383495196971353, -1.804344901750218,  0.6005534784571395, -0.7830971922155037]
wp_r6   = [ 24, "r6", 0.763780, 0.936668, 0.476401, -0.575703, 0.454212, 0.260173, 0.628146, 1.9558255045539026, 1.4419419406122889, -0.9564370212465555,   0.0011504855909140, -1.791689560250163,  0.5388107517447516, -0.3673883986985566]
wp_r7   = [ 25, "r7", 0.793732, 1.186533, 0.343696, -0.575703, 0.454212, 0.260173, 0.628146, 2.0455633806451994, 0.5886651273510275, -0.2542573155920073,   0.2339320701525256,  0.771208841109391, -0.0820679721518696, -3.024243123316093]
wp_r8   = [ 26, "r8", 0.638581, 1.076137, 0.433897, -0.575703, 0.454212, 0.260173, 0.628146, 1.8484468494019235, 1.5194079704005024, -0.7244224270788866,   0.1998009976220751,  0.426446659032145, -0.3965340336683794, -2.838247952784987]
wp_r9   = [ 27, "r9", 0.649395, 0.925262, 0.389231, -0.575703, 0.454212, 0.260173, 0.628146, 1.6866118762800124, 1.840393450265525,  -1.076471017898589,   -0.0575242795457030,  0.670349604305925, -0.4670971499111085, -2.722432403299638]

test_wps = [wp_init, wp_l1, wp_l2, wp_l3, wp_l4, wp_init]


def unroll_quaternion(cur_xyzw):
  if cur_xyzw[3] < 0:
    return -cur_xyzw
  else:
    return cur_xyzw


class manipulation_manager(object): # manipulation manager
  def __init__(self):
    # ----------------------------------- load config
    self._arm = LIMB
    self._wp_reach_tol = WP_POS_TOL
    self._pub_rate = PUB_RATE
    self._tcp_speed = TCP_POSE_SPEED
    self._tcp_acc = TCP_ACC
    self._ik_step_size = IK_TCP_POS_STEP_SIZE
    self._accuracy = JOINTANGLE_ACCURACY

    # ------------- Create baxter_interface limb instance
    self._left_arm = baxter_interface.limb.Limb(self._arm)
    self._left_joint_names = self._left_arm.joint_names()
    # --------------------------  Verify robot is enabled
    print("Getting robot state... ")
    self._rs = baxter_interface.RobotEnable()
    self._init_state = self._rs.state().enabled
    print("Enabling robot... ")
    self._rs.enable()


    # init IK SERVICE CLINENT NODE (the only node)
    rospy.init_node("rsdk_ik_service_client")
    self.ikns = "ExternalTools/" + self._arm + "/PositionKinematicsNode/IKService"
    self.iksvc = rospy.ServiceProxy(self.ikns, SolvePositionIK)
    self.ikreq = SolvePositionIKRequest()


def ik_test(limb):

  # init
  # manipulator = manipulator_manager(limb)







  tar_wps = test_wps

  for wp in tar_wps:
    print("[0113]> Moving towards %s" % wp[WPLA_NAME])

    wp_reached = check_wp_reached(wp, WP_POS_TOL)
    while not rospy.is_shutdown() and not wp_reached:

      # move towards wp
      # compute err_xyz, err_xyz_mag, err_xyzw, err_xyzw_mag
      #
      # compute tar_wp_step_xyz, tar_wp_step_xyzw



  # get cur_xyzxyzw
  cur_pose = self._left_arm.endpoint_pose()
  cur_xyz = np.array([cur_pose['position'].x, cur_pose['position'].y, cur_pose['position'].z])
  cur_xyzw = np.array([cur_pose['orientation'].x, cur_pose['orientation'].y, cur_pose['orientation'].z, cur_pose['orientation'].w])
  cur_xyzw = unroll_quaternion(cur_xyzw)


  cur_rotm = Rotation.Quaternion(cur_pose['orientation'].x,
                                 cur_pose['orientation'].y,
                                  cur_pose['orientation'].z,
                                  cur_pose['orientation'].w)


    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    poses = {
        'left': PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(
                    x=0.657579481614,
                    y=0.851981417433,
                    z=0.0388352386502,
                ),
                orientation=Quaternion(
                    x=-0.366894936773,
                    y=0.885980397775,
                    z=0.108155782462,
                    w=0.262162481772,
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

    ikreq.pose_stamp.append(poses[limb])
    try:
        rospy.wait_for_service(ns, 5.0)
        resp = iksvc(ikreq)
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
        print("\nIK Joint Solution:\n %s" % limb_joints)
        print("------------------")
        print("Response Message:\n%s" % resp)
    else:
        print("INVALID POSE - No Valid Joint Solution Found.")

    return 0


def main():


    return ik_test(LIMB)

if __name__ == '__main__':
    sys.exit(main())
