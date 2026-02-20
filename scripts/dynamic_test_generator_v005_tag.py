#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate random waypoint-pair tests for Baxter experiments.

Python 2.7

Functionality:
  1. Define 27 XYZ waypoints, a default orientation, and named joint-angle sets (see JOINTANGLE_NAMES).
  2. Generate all unordered pairs of waypoints.
  3. Uniformly sample NUM_TESTS pairs from all combinations.
  4. For each sampled pair:
       - Create a directory under ~/home/dynamic_tests/<SESSION_NAME>/test_XXX
       - Create test_XXX_config.json and test_XXX_config.yaml containing pose and joint-angle entries keyed by joint_names
"""

from __future__ import print_function

import os
import json
import yaml
import random
import itertools
import pypcd
import datetime
import numpy as np
import pdb
import test
try:
    import matplotlib
    # Use interactive backend when a display is available; otherwise fall back to Agg.
    if not (os.environ.get("DISPLAY") or os.name == "nt"):
      matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

try:
    import numpy as np
except ImportError:
    np = None
# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

NUM_TESTS = 5 # Number of tests (pairs) to sample
RANDOM_SEED = 42 # Optional fixed seed for reproducibility (set to None for non-deterministic)
# SESSION_NAME = "dataset_session_004_newformat"
SESSION_NAME = "dataset_session_000_qual"
SESSION_NAME = "dataset_session_001"
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions #
# QUAL_TEST_EN = True
QUAL_TEST_EN = False
TEST_LEN = 3
WAYPOINT_LOOP = 2
TESTRUN_LOOP = 1
WP_JOINT_VEL = .3 # rad/s
WP_TCP_VEL = 1.0 # m/s
WP_TCP_ACCEL = 0.10 # m/s^2
WP_POSE_TOL = 0.03 # m
WP_QUAT_TOL = 0.01 # q
TESTRUN_SLEEP_SECS = 2.0 # seconds
WP_SLEEP_SECS  = 0.2 # seconds   self.waypoint_sleep_secs


# Default orientation (same for all waypoints)
# rot_x, rot_y, rot_z, rot_w = -0.58, 0.41, 0.27, 0.65

# Home/init pose waypoint
# INIT_POSE_XYZ = [0.467657276182, 1.03632715358, 0.562434023692]


# Workspace bounds (approximate reachable box for Baxter left arm in sim)
X_MIN, X_MAX = 0.2, 0.9
Y_MIN, Y_MAX = -0.8, 0.8
Z_MIN, Z_MAX = 0.0, 1.0


BOUNDBOX_NPOINTS = 20
# ARM_BASE_XYZ = [0.0, 0.7, 0.0]  # approximate left arm base position in world frame
# ARM_BASE_XYZ = [0.0, 0.0, 0.0]  # approximate left arm base position in world frame
# ARM_REACH_RADIUS = 0.9  # meters

ARM_BASE_XYZ = [0.024645, 0.219645, 0.118588]  # approximate left arm base position in world frame
ARM_REACH_RADIUS = 1.32  # meters
# (0.024645, 0.219645, 0.118588) with rpy = (0, 0, 0.7854) rad

REFERENCE_PCD_PATH = "pcd_crop/dlo_crop_box.pcd"

b1 = [0.16414 , 0.25408, 0.12935]
b2 = [0.059559, 0.302181, 0.108142]
b3 = [0.004151, 0.245974, 0.146156]
ARM_BASE_XYZ = [b1[0]-b2[0], b1[1]-b2[1], b1[2]-b2[2]]

# visual pcd crop bounds (in world frame)
CROP_X_MIN, CROP_X_MAX = 0.1, 0.9
CROP_Y_MIN, CROP_Y_MAX = 0.85, 1.8
CROP_Z_MIN, CROP_Z_MAX = 0.0, 1.0

# ---------------------------------------------------------------------------
# WAYPOINT DEFINITIONS (27 XYZ points)
# ---------------------------------------------------------------------------


# wpoint_labels = ["wp_number", "wp_name", "tcp_pose_x", "tcp_pose_y", "tcp_pose_z", "tcp_ort_x", "tcp_ort_y", "tcp_ort_z", "tcp_ort_w",
#                            "ja_left_e0", "ja_left_e1", "ja_left_s0", "ja_left_s1", "ja_left_w0", "ja_left_w1", "ja_left_w2"]

# l1 = [ 1,  "l1", 0.290560, 1.366453, 0.516789, -0.608471, 0.393209, 0.294908, 0.623040, 1.9615779325084728, 0.88970885697354,    0.08551942892461181, -0.0161067982727968, 0.6312330942148477, -0.4486893804564835, -3.0426508927707183]
# l2 = [ 2,  "l2", 0.315034, 1.146965, 0.567392, -0.585330, 0.339004, 0.280215, 0.681135, 2.0091313369329207, 1.7721313052046241, -0.39500005288049406,  0.1292378813793461, 0.3405437349105618, -0.7470486437001965, -2.811403288996992]
# l3 = [ 3,  "l3", 0.353499, 0.946897, 0.592015, -0.602497, 0.392824, 0.254001, 0.646661, 2.265689623706756,  2.1935925266761416, -0.6676651379271263,   0.1361407949248304, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
# l4 = [ 4,  "l4", 0.404632, 1.382839, 0.483329, -0.536836, 0.483561, 0.298610, 0.623544, 2.3048061337978343, 0.6101408583814233,  0.21629129109184334,  0.1188835110611195, 0.3704563602743274, -0.3673883986985566, -3.0541557486798587]
# l5 = [ 5,  "l5", 0.302850, 1.261027, 0.400387, -0.566890, 0.426987, 0.278062, 0.647302, 1.9673303604630432, 1.4818254410973097, -0.13230584295511694,  0.3666214083046138, -0.026077673394052, -0.7232719414879726, -2.607383844208232]
# l6 = [ 6,  "l6", 0.196939, 1.052579, 0.500261, -0.626037, 0.376713, 0.302613, 0.612038, 1.9220779272204234, 2.1406701894940947, -0.4663301595171658,  -0.0383495196971353,  0.462878702744423, -1.0496263541105944, -2.5003886842532244]
# l7 = [ 7,  "l7", 0.278989, 1.402958, 0.226684, -0.611618, 0.390742, 0.298606, 0.619741, 2.0129662889026343, 0.6308495990178764,  0.2132233295160725,   0.3823447113804393, -0.746281653306253, -0.1135145783035206, -1.949689581402361]
# l8 = [ 8,  "l8", 0.224919, 1.236673, 0.252189, -0.532791, 0.505945, 0.356248, 0.577270, 1.721893434401377,  1.5750147739613485, -0.1587670115461403,   0.4659466643201944, -0.231247603773726, -0.7915340865488735, -2.1000196986151316]
# l9 = [ 9,  "l9", 0.222952, 1.115171, 0.262770, -0.507445, 0.452939, 0.331858, 0.653617, 1.4657186428245128, 1.9163254992658532, -0.36201946594095763,  0.4824369577899626, -0.546480655684178, -1.0289176134741413, -1.9750002644024702]
# c1 = [ 10, "c1", 0.471203, 1.329554, 0.616611, -0.623974, 0.334459, 0.174940, 0.684244, 1.5431846726127263, 0.5679563867145745,  0.00038349519697135, -0.3792767498046685, -1.515573018430788,  0.3025777104103979, -0.6638301859574128]
# c2 = [ 11, "c2", 0.445509, 1.161250, 0.605116, -0.675111, 0.340454, 0.251060, 0.604388, 1.7951410170229054, 1.275888520323693,  -0.5460971604872072,  -0.4391020005321996, -1.477990489127596,  0.4740000634565928, -0.4452379236837413]
# c3 = [ 12, "c3", 0.363156, 0.965861, 0.588572, -0.667690, 0.388679, 0.316193, 0.550582, 2.117660477675814,  1.8983012250081994, -0.952602069276842,   -0.3236699462438223, -1.645194395007106,  0.6611457195786133,  0.02684466378799474]
# c4 = [ 13, "c4", 0.513552, 1.320211, 0.506787, -0.603289, 0.353153, 0.248662, 0.670442, 2.227723599206592,  0.7175195135334023, -0.0548398131669035,   0.0993252560155805, -1.870689570826262,  0.3102476143498249, -0.9637234299890112]
# c5 = [ 14, "c5", 0.473434, 1.147849, 0.515840, -0.645736, 0.357409, 0.305357, 0.601699, 1.4944807825973643, 1.3947720313848124, -0.6350680461845613,  -0.5016117176385303, -1.009742853625573,  0.1012427320004373, -0.656543777214957]
# c6 = [ 15, "c6", 0.407304, 0.926258, 0.507701, -0.613013, 0.410083, 0.347354, 0.579131, 1.7126895496740644, 2.0708740636453085, -1.2352380294447294,  -0.7374612637759127, -0.462495207547452, -0.1641359443037392, -0.826815644670238]
# c7 = [ 16, "c7", 0.527163, 1.351736, 0.294569, -0.568917, 0.476964, 0.274288, 0.611233, 1.7464371270075436, 0.4467719044716267, 0.03681553890924993,   0.1127475879095779, -1.296213765763174,  0.0759320490003279, -0.9391797373828445]
# c8 = [ 17, "c8", 0.529186, 1.141731, 0.241844, -0.484919, 0.537222, 0.437020, 0.534097, 1.8449953926291813, 1.4557477677032578, -0.616276781532965,    0.5537670644266344, -2.495786741889568,  0.2197427478645855,  0.2718980946526896]
# c9 = [ 18, "c9", 0.520153, 1.003946, 0.199125, -0.597554, 0.409107, 0.249132, 0.643034, 1.1965050145506226, 1.8189177192351293, -0.8697671067310296,   0.0084368943333697, -0.723271941487972, -0.5119660879567568, -1.4733885467639398]
# r1 = [ 19, "r1", 0.676339, 1.221743, 0.658843, -0.563344, 0.351856, 0.169681, 0.728045, 1.8768254939778037, 0.4483058852595121, -0.19673303604630432, -0.2469709068495516, -1.004757416064946,  0.2991262536376556, -1.472238061173026]
# r2 = [ 20, "r2", 0.700124, 1.035409, 0.625299, -0.612179, 0.367948, 0.192129, 0.673007, 1.889097340280887,  1.1504855909140603, -0.7754272882760767,  -0.2657621715011479, -1.237539000626557,  0.4114903463502622, -0.9476166317162144]
# r3 = [ 21, "r3", 0.641043, 0.925350, 0.626877, -0.640089, 0.360903, 0.190199, 0.651045, 1.9493060862053895, 1.5075196192943903, -1.07953897947436,    -0.3390097541226764, -1.234854534247758,  0.4486893804564835, -0.7738933074881912]
# r4 = [ 22, "r4", 0.694849, 1.245123, 0.553874, -0.570940, 0.374636, 0.151220, 0.714708, 2.1399031991001523, 0.4555922940019679, -0.13460681413694506, -0.0418009764698775, -1.401291449733325,  0.2531068300010932, -1.4308205799001197]
# r5 = [ 23, "r5", 0.775117, 1.073463, 0.506922, -0.599545, 0.461638, 0.176867, 0.629408, 2.1598449493426624, 0.9809807138527221, -0.5633544443509182,   0.0383495196971353, -1.804344901750218,  0.6005534784571395, -0.7830971922155037]
# r6 = [ 24, "r6", 0.763780, 0.936668, 0.476401, -0.571183, 0.504095, 0.206124, 0.614127, 1.9558255045539026, 1.4419419406122889, -0.9564370212465555,   0.0011504855909140, -1.791689560250163,  0.5388107517447516, -0.3673883986985566]
# r7 = [ 25, "r7", 0.793732, 1.186533, 0.343696, -0.399768, 0.597829, 0.292250, 0.630377, 2.0455633806451994, 0.5886651273510275, -0.2542573155920073,   0.2339320701525256,  0.771208841109391, -0.0820679721518696, -3.024243123316093]
# r8 = [ 26, "r8", 0.638581, 1.076137, 0.433897, -0.549040, 0.443043, 0.221284, 0.673277, 1.8484468494019235, 1.5194079704005024, -0.7244224270788866,   0.1998009976220751,  0.426446659032145, -0.3965340336683794, -2.838247952784987]
# r9 = [ 27, "r9", 0.649395, 0.925262, 0.389231, -0.585415, 0.491603, 0.186192, 0.617210, 1.6866118762800124, 1.840393450265525,  -1.076471017898589,   -0.0575242795457030,  0.670349604305925, -0.4670971499111085, -2.722432403299638]


wpoint_labels = ["wp_number", "wp_name", "tcp_pose_x", "tcp_pose_y", "tcp_pose_z", "tcp_ort_x", "tcp_ort_y", "tcp_ort_z", "tcp_ort_w",
                           "left_e0", "left_e1", "left_s0", "left_s1", "left_w0", "left_w1", "left_w2"]
# static tcp orientation: -0.575703, 0.454212, 0.260173, 0.628146
l1 = [ 1,  "l1", 0.290560, 1.366453, 0.516789, -0.575703, 0.454212, 0.260173, 0.628146, 1.9615779325084728, 0.88970885697354,    0.08551942892461181, -0.0161067982727968, 0.6312330942148477, -0.4486893804564835, -3.0426508927707183]
l2 = [ 2,  "l2", 0.315034, 1.146965, 0.567392, -0.575703, 0.454212, 0.260173, 0.628146, 2.0091313369329207, 1.7721313052046241, -0.39500005288049406,  0.1292378813793461, 0.3405437349105618, -0.7470486437001965, -2.811403288996992]
l3 = [ 3,  "l3", 0.353499, 0.946897, 0.592015, -0.575703, 0.454212, 0.260173, 0.628146, 2.265689623706756,  2.1935925266761416, -0.6676651379271263,   0.1361407949248304, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
l4 = [ 4,  "l4", 0.404632, 1.382839, 0.483329, -0.575703, 0.454212, 0.260173, 0.628146, 2.3048061337978343, 0.6101408583814233,  0.21629129109184334,  0.1188835110611195, 0.3704563602743274, -0.3673883986985566, -3.0541557486798587]
l5 = [ 5,  "l5", 0.302850, 1.261027, 0.400387, -0.575703, 0.454212, 0.260173, 0.628146, 1.9673303604630432, 1.4818254410973097, -0.13230584295511694,  0.3666214083046138, -0.026077673394052, -0.7232719414879726, -2.607383844208232]
l6 = [ 6,  "l6", 0.196939, 1.052579, 0.500261, -0.575703, 0.454212, 0.260173, 0.628146, 1.9220779272204234, 2.1406701894940947, -0.4663301595171658,  -0.0383495196971353,  0.462878702744423, -1.0496263541105944, -2.5003886842532244]
l7 = [ 7,  "l7", 0.278989, 1.402958, 0.226684, -0.575703, 0.454212, 0.260173, 0.628146, 2.0129662889026343, 0.6308495990178764,  0.2132233295160725,   0.3823447113804393, -0.746281653306253, -0.1135145783035206, -1.949689581402361]
l8 = [ 8,  "l8", 0.224919, 1.236673, 0.252189, -0.575703, 0.454212, 0.260173, 0.628146, 1.721893434401377,  1.5750147739613485, -0.1587670115461403,   0.4659466643201944, -0.231247603773726, -0.7915340865488735, -2.1000196986151316]
l9 = [ 9,  "l9", 0.222952, 1.115171, 0.262770, -0.575703, 0.454212, 0.260173, 0.628146, 1.4657186428245128, 1.9163254992658532, -0.36201946594095763,  0.4824369577899626, -0.546480655684178, -1.0289176134741413, -1.9750002644024702]
c1 = [ 10, "c1", 0.471203, 1.329554, 0.616611, -0.575703, 0.454212, 0.260173, 0.628146, 1.5431846726127263, 0.5679563867145745,  0.00038349519697135, -0.3792767498046685, -1.515573018430788,  0.3025777104103979, -0.6638301859574128]
c2 = [ 11, "c2", 0.445509, 1.161250, 0.605116, -0.575703, 0.454212, 0.260173, 0.628146, 1.7951410170229054, 1.275888520323693,  -0.5460971604872072,  -0.4391020005321996, -1.477990489127596,  0.4740000634565928, -0.4452379236837413]
c3 = [ 12, "c3", 0.363156, 0.965861, 0.588572, -0.575703, 0.454212, 0.260173, 0.628146, 2.117660477675814,  1.8983012250081994, -0.952602069276842,   -0.3236699462438223, -1.645194395007106,  0.6611457195786133,  0.02684466378799474]
c4 = [ 13, "c4", 0.513552, 1.320211, 0.506787, -0.575703, 0.454212, 0.260173, 0.628146, 2.227723599206592,  0.7175195135334023, -0.0548398131669035,   0.0993252560155805, -1.870689570826262,  0.3102476143498249, -0.9637234299890112]
c5 = [ 14, "c5", 0.473434, 1.147849, 0.515840, -0.575703, 0.454212, 0.260173, 0.628146, 1.4944807825973643, 1.3947720313848124, -0.6350680461845613,  -0.5016117176385303, -1.009742853625573,  0.1012427320004373, -0.656543777214957]
c6 = [ 15, "c6", 0.407304, 0.926258, 0.507701, -0.575703, 0.454212, 0.260173, 0.628146, 1.7126895496740644, 2.0708740636453085, -1.2352380294447294,  -0.7374612637759127, -0.462495207547452, -0.1641359443037392, -0.826815644670238]
c7 = [ 16, "c7", 0.527163, 1.351736, 0.294569, -0.575703, 0.454212, 0.260173, 0.628146, 1.7464371270075436, 0.4467719044716267, 0.03681553890924993,   0.1127475879095779, -1.296213765763174,  0.0759320490003279, -0.9391797373828445]
c8 = [ 17, "c8", 0.529186, 1.141731, 0.241844, -0.575703, 0.454212, 0.260173, 0.628146, 1.8449953926291813, 1.4557477677032578, -0.616276781532965,    0.5537670644266344, -2.495786741889568,  0.2197427478645855,  0.2718980946526896]
c9 = [ 18, "c9", 0.520153, 1.003946, 0.199125, -0.575703, 0.454212, 0.260173, 0.628146, 1.1965050145506226, 1.8189177192351293, -0.8697671067310296,   0.0084368943333697, -0.723271941487972, -0.5119660879567568, -1.4733885467639398]
r1 = [ 19, "r1", 0.676339, 1.221743, 0.658843, -0.575703, 0.454212, 0.260173, 0.628146, 1.8768254939778037, 0.4483058852595121, -0.19673303604630432, -0.2469709068495516, -1.004757416064946,  0.2991262536376556, -1.472238061173026]
r2 = [ 20, "r2", 0.700124, 1.035409, 0.625299, -0.575703, 0.454212, 0.260173, 0.628146, 1.889097340280887,  1.1504855909140603, -0.7754272882760767,  -0.2657621715011479, -1.237539000626557,  0.4114903463502622, -0.9476166317162144]
r3 = [ 21, "r3", 0.641043, 0.925350, 0.626877, -0.575703, 0.454212, 0.260173, 0.628146, 1.9493060862053895, 1.5075196192943903, -1.07953897947436,    -0.3390097541226764, -1.234854534247758,  0.4486893804564835, -0.7738933074881912]
r4 = [ 22, "r4", 0.694849, 1.245123, 0.553874, -0.575703, 0.454212, 0.260173, 0.628146, 2.1399031991001523, 0.4555922940019679, -0.13460681413694506, -0.0418009764698775, -1.401291449733325,  0.2531068300010932, -1.4308205799001197]
r5 = [ 23, "r5", 0.775117, 1.073463, 0.506922, -0.575703, 0.454212, 0.260173, 0.628146, 2.1598449493426624, 0.9809807138527221, -0.5633544443509182,   0.0383495196971353, -1.804344901750218,  0.6005534784571395, -0.7830971922155037]
r6 = [ 24, "r6", 0.763780, 0.936668, 0.476401, -0.575703, 0.454212, 0.260173, 0.628146, 1.9558255045539026, 1.4419419406122889, -0.9564370212465555,   0.0011504855909140, -1.791689560250163,  0.5388107517447516, -0.3673883986985566]
r7 = [ 25, "r7", 0.793732, 1.186533, 0.343696, -0.575703, 0.454212, 0.260173, 0.628146, 2.0455633806451994, 0.5886651273510275, -0.2542573155920073,   0.2339320701525256,  0.771208841109391, -0.0820679721518696, -3.024243123316093]
r8 = [ 26, "r8", 0.638581, 1.076137, 0.433897, -0.575703, 0.454212, 0.260173, 0.628146, 1.8484468494019235, 1.5194079704005024, -0.7244224270788866,   0.1998009976220751,  0.426446659032145, -0.3965340336683794, -2.838247952784987]
r9 = [ 27, "r9", 0.649395, 0.925262, 0.389231, -0.575703, 0.454212, 0.260173, 0.628146, 1.6866118762800124, 1.840393450265525,  -1.076471017898589,   -0.0575242795457030,  0.670349604305925, -0.4670971499111085, -2.722432403299638]


wp_init = [0, "init", 0.507100, 1.051865, 0.565181, -0.575703, 0.454212, 0.260173, 0.628146, 1.7878546082804496, 1.727262367158976, -0.8260486542762953, -0.43603403895642884, -2.2975197250553783, 0.5050631744112725, 0.6638301859574128]


wpoints = [
    l1, l2, l3, l4, l5, l6, l7, l8, l9,
    c1, c2, c3, c4, c5, c6, c7, c8, c9,
    r1, r2, r3, r4, r5, r6, r7, r8, r9
]

wp_names = [
    'l1', 'l2', 'l3', 'l4', 'l5', 'l6', 'l7', 'l8', 'l9',
    'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9',
    'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9'
]

if QUAL_TEST_EN:
  TEST_LEN = len(wpoints)  # number of waypoints to test in a single run (set to all for full test)
  NUM_TESTS = 1
  WAYPOINT_LOOP = 1
  TESTRUN_LOOP = 1


# ---------------------------------------------------------------------------
# JOINT ANGLES FOR INIT POSE
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# JOINT ANGLES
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
    # self.startend = startend # "start" or "end"
    self.tcp_xyz = tcp_xyz
    self.tcp_xyzw = tcp_xyzw
    self.joint_angles = joint_angles
    self.jointangle_labels = jointangle_labels
    # self.wp_xyzxyzwja6d = tcp_xyz + tcp_xyzw + joint_angles

    print("Created waypoint_obj: %s" % self.wp_name)
    # print("  wp.wp_xyzxyzwja6d: %s" % str(self.wp_xyzxyzwja6d))
    # pdb.set_trace()

class dyn_test_obj:
  def __init__(self, test_name, wp_list, wp_init):
    self.test_name = test_name
    # self.wp_start = wp_start
    # self.wp_end = wp_end
    self.wp_set = wp_list
    self.wp_init = wp_init

    # self.tcp_speed = TCP_SPEED  # m/s
    # self.tcp_accel = TCP_ACCEL  # m/s^2
    # self.testrun_loop = TESTRUN_LOOP  # number of times to repeat the test
    # self.waypoint_loop = WAYPOINT_LOOP  # number of times to repeat the waypoint motion within a test run






def _normalize_waypoint_entry(entry):
  """
  Convert a raw waypoint list/dict/object into a normalized dictionary with
  xyz, quaternion, and joint angles as float lists.
  """
  if isinstance(entry, waypoint_obj):
    return {
        "wp_number": entry.wp_number,
        "wp_name": entry.wp_name,
        "tcp_xyz": [float(v) for v in entry.tcp_xyz],
        "tcp_xyzw": [float(v) for v in entry.tcp_xyzw],
        "joint_angles": [float(v) for v in entry.joint_angles],
        "jointangle_labels": list(entry.jointangle_labels)
        # "wp_xyzxyzwja6d": [float(v) for v in entry.wp_xyzxyzwja6d]
    }
  if isinstance(entry, dict):
    return {
        "wp_number": int(entry["wp_number"]),
        "wp_name": entry["wp_name"],
        "tcp_xyz": [float(v) for v in entry["tcp_xyz"]],
        "tcp_xyzw": [float(v) for v in entry["tcp_xyzw"]],
        "joint_angles": [float(v) for v in entry["joint_angles"]],
        "jointangle_labels": list(entry.get("jointangle_labels", jointangle_labels)),
        # "wp_xyzxyzwja6d": [float(v) for v in entry["wp_xyzxyzwja6d"]],
    }
  if not isinstance(entry, (list, tuple)) or len(entry) < 8:
    raise ValueError("Waypoint entry must include name, pose, and joint angles, and wp_xyzxyzwja6d")
  # pdb.set_trace()
  return {
      "wp_number": int(entry[0]),
      "wp_name": entry[1],
      "tcp_xyz": [float(entry[2]), float(entry[3]), float(entry[4])],
      "tcp_xyzw": [float(entry[5]), float(entry[6]), float(entry[7]), float(entry[8])],
      "joint_angles": [float(v) for v in entry[9:9 + len(jointangle_labels)]],
      "jointangle_labels": jointangle_labels,
      # "wp_xyzxyzwja6d": [float(v) for v in entry[2:5]] + [float(v) for v in entry[5:9]] + [float(v) for v in entry[9:9 + len(jointangle_labels)]]
  }

# Normalized waypoint lookups
WAYPOINTS_BY_NAME = dict((name, _normalize_waypoint_entry(wp)) for name, wp in zip(wp_names, wpoints)) #todo sort by wp_number instead of name?
INIT_WAYPOINT = _normalize_waypoint_entry(wp_init)
JOINTANGLES_BY_NAME = dict((name, data["joint_angles"]) for name, data in WAYPOINTS_BY_NAME.items())
JOINTANGLES_INIT = INIT_WAYPOINT["joint_angles"]

# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def ensure_dir(path):
  """Create directory if it does not exist (Python 2.7-compatible)."""
  if not os.path.isdir(path):
    try:
      os.makedirs(path)
    except OSError:
      # Path may have been created between check and makedirs
      if not os.path.isdir(path):
        raise

def waypoint_to_dict(wp):
  """Normalize waypoint-like input (dict or waypoint_obj) to a plain dict."""
  if isinstance(wp, (dict, waypoint_obj, list, tuple)):
    wp_norm = _normalize_waypoint_entry(wp)
  else:
    raise TypeError("Unsupported waypoint type: %r" % type(wp))
  return {
          "wp_number": wp_norm["wp_number"],
          "wp_name": wp_norm["wp_name"],
          # "startend": wp.startend, # "start" or "end"
          "tcp_xyz": wp_norm["tcp_xyz"],
          "tcp_xyzw": wp_norm["tcp_xyzw"],
          "joint_angles": wp_norm["joint_angles"],
          "jointangle_labels": wp_norm["jointangle_labels"],
          # "wp_xyzxyzwja6d": wp_norm["tcp_xyz"] + wp_norm["tcp_xyzw"] + wp_norm["joint_angles"],
          }


def joint_angles_to_dict(joint_values):
  """Map ordered joint angle list to a named dictionary using JOINTANGLE_NAMES."""
  if len(joint_values) != len(jointangle_labels):
    raise ValueError("Expected %d joint angles, got %d" % (len(jointangle_labels), len(joint_values)))
  return {name: float(val) for name, val in zip(jointangle_labels, joint_values)}


# def clamp_point(entry):
#   """Clamp a waypoint's xyz position to the reachable workspace box."""
#   wp_norm = _normalize_waypoint_entry(entry)
#   x, y, z = wp_norm["tcp_xyz"]
#   x = min(max(x, X_MIN), X_MAX)
#   y = min(max(y, Y_MIN), Y_MAX)
#   z = min(max(z, Z_MIN), Z_MAX)
#   wp_norm["tcp_xyz"] = [x, y, z]
#   return wp_norm


def write_wps_table(config_dir, wps_by_name, init_wp=None):
  ensure_dir(config_dir)
  wps_table_path = os.path.join(config_dir, "waypoints_table.csv")
  with open(wps_table_path, "w") as f:
    f.write("wp_number,wp_name,tcp_pose_x,tcp_pose_y,tcp_pose_z,tcp_ort_x,tcp_ort_y,tcp_ort_z,tcp_ort_w,left_e0,left_e1,left_s0,left_s1,left_w0,left_w1,left_w2")
    if init_wp is not None:
      f.write("\n%d,%s,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f" % (
        init_wp["wp_number"],
        init_wp["wp_name"],
        init_wp["tcp_xyz"][0],
        init_wp["tcp_xyz"][1],
        init_wp["tcp_xyz"][2],
        init_wp["tcp_xyzw"][0],
        init_wp["tcp_xyzw"][1],
        init_wp["tcp_xyzw"][2],
        init_wp["tcp_xyzw"][3],
        init_wp["joint_angles"][0],
        init_wp["joint_angles"][1],
        init_wp["joint_angles"][2],
        init_wp["joint_angles"][3],
        init_wp["joint_angles"][4],
        init_wp["joint_angles"][5],
        init_wp["joint_angles"][6],
      ))
    for name, wp in wps_by_name.items():
      f.write("\n%d,%s,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f" % (
        wp["wp_number"],
        wp["wp_name"],
        wp["tcp_xyz"][0],
        wp["tcp_xyz"][1],
        wp["tcp_xyz"][2],
        wp["tcp_xyzw"][0],
        wp["tcp_xyzw"][1],
        wp["tcp_xyzw"][2],
        wp["tcp_xyzw"][3],
        wp["joint_angles"][0],
        wp["joint_angles"][1],
        wp["joint_angles"][2],
        wp["joint_angles"][3],
        wp["joint_angles"][4],
        wp["joint_angles"][5],
        wp["joint_angles"][6],
      ))
  print("Waypoints table written to: %s", wps_table_path)
  return wps_table_path

def write_test_summary(config_dir, sess_name, num_tests, tests):
  ensure_dir(config_dir)
  summary_path = os.path.join(config_dir, "test_summary.yaml")
  with open(summary_path, "w") as f:
    f.write("session name: %s\n" % sess_name)
    f.write("number of tests: %d\n" % num_tests)
    f.write("tests:\n")

    for i, test in enumerate(tests):
      name = "test_%03d" % (i + 1)
      f.write("  [%03d] %s: %s\n" % (i+1, name, str(test)))
  print("test summary yaml file written to: %s", summary_path)
  return

# def write_test_cfg(config_dir, test_list):
#   # summary_path = os.path.join(config_dir, "test_summary.yaml")
#   for i in range(len(test_list)):
#     ensure_dir(os.path.join(config_dir,test_list[i].test_name))
#     test_cfg_path = os.path.join(config_dir, test_list[i].test_name, "%s_config.yaml" % test_list[i].test_name)
#     # write test config yaml file with sub-class objects
#     with open(test_cfg_path, "w") as f:
#       yaml.dump({
#           "test_name": test_list[i].test_name,
#           "wp_init": waypoint_to_dict(waypoint_obj(
#             wp_number=test_list[i].wp_init[0],
#             wp_name=test_list[i].wp_init[1],
#             startend="init",
#             tcp_xyz=test_list[i].wp_init[2:5],
#             tcp_xyzw=test_list[i].wp_init[5:9],
#             joint_angles=test_list[i].wp_init[9:],
#             # wp_xyzxyzwja6d=test_list[i].wp_init[2:5] + test_list[i].wp_init[5:9] + test_list[i].wp_init[9:],
#           )),
#           "wp_1": waypoint_to_dict(waypoint_obj(
#               wp_number=test_list[i].wp_start[0],
#               wp_name=test_list[i].wp_start[1],
#               startend="start",
#               tcp_xyz=test_list[i].wp_start[2:5],
#               tcp_xyzw=test_list[i].wp_start[5:9],
#               joint_angles=test_list[i].wp_start[9:],
#               # wp_xyzxyzwja6d=test_list[i].wp_start[2:5] + test_list[i].wp_start[5:9] + test_list[i].wp_start[9:],
#           )),
#           "wp_2": waypoint_to_dict(waypoint_obj(
#               wp_number=test_list[i].wp_end[0],
#               wp_name=test_list[i].wp_end[1],
#               startend="end",
#               tcp_xyz=test_list[i].wp_end[2:5],
#               tcp_xyzw=test_list[i].wp_end[5:9],
#               joint_angles=test_list[i].wp_end[9:],
#               # wp_xyzxyzwja6d=test_list[i].wp_end[2:5] + test_list[i].wp_end[5:9] + test_list[i].wp_end[9:],
#           )),
#           "tcp_speed": test_list[i].tcp_speed,
#           "tcp_accel": test_list[i].tcp_accel,
#           "testrun_loop": test_list[i].testrun_loop,
#           "waypoint_loop": test_list[i].waypoint_loop,
#       }, f, default_flow_style=False)






# def write_clamped_summary(config_dir, clamped_dict):
#   ensure_dir(config_dir)
#   clamped_path = os.path.join(config_dir, "clamped_waypoints.json")
#   with open(clamped_path, "w") as f:
#       json.dump(clamped_dict, f, indent=2, sort_keys=True)
#   print("Wrote clamped waypoint summary to %s" % clamped_path)
#   return clamped_path


# def save_pointcloud_txt(config_dir, clamped_list, names):
#     path = os.path.join(config_dir, "waypoints_pointcloud.txt")
#     with open(path, "w") as f:
#         f.write("# name x y z\n")
#         for name, pt in zip(names, clamped_list):
#             f.write("%s %.6f %.6f %.6f\n" % (name, pt[0], pt[1], pt[2]))
#     print("Saved waypoint pointcloud TXT to %s" % path)
#     return path


def save_pointcloud_pcd(config_dir, points, filename):
    """
    Save a list of 3D points to an ASCII PCD (no compression).
    """
    path = os.path.join(config_dir, filename)
    count = len(points)
    with open(path, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z\n")
        f.write("SIZE 4 4 4\n")
        f.write("TYPE F F F\n")
        f.write("COUNT 1 1 1\n")
        f.write("WIDTH %d\n" % count)
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write("POINTS %d\n" % count)
        f.write("DATA ascii\n")
        for pt in points:
            f.write("%.6f %.6f %.6f\n" % (pt[0], pt[1], pt[2]))
    print("Saved PCD to %s" % path)
    return path


def sav_pcd_from_xyzrgb(xyzrgb, pcd_out_dir, pcd_fname):
  if xyzrgb.shape[0] < 1:
    print("[ln:1167]>Not enough points in the point cloud to save: xyzrgb_lee.shape[0]: %s" % str(xyzrgb.shape[0]))
    pass
  else:
    rgb_lee = xyzrgb[:,3:6]
    rgb_lee = rgb_lee * 255.0  # Convert to 0-255 range
    # print("rgb_lee.dtype", rgb_lee.dtype)
    # rgb_lee = get_rgb_int_comp(rgb_lee)
    pcd_dlo_fname = os.path.join(pcd_out_dir, pcd_fname)
    rgb_encoded = pypcd.encode_rgb_for_pcl((rgb_lee).astype(np.uint8))
    new_data = np.hstack((xyzrgb[:,:3], rgb_encoded[:, np.newaxis])).astype(np.float32)
    pcd_lee = pypcd.make_xyz_rgb_point_cloud(new_data)
    pcd_lee.save_pcd(pcd_dlo_fname)
  return

def save_scatter_plot(config_dir, clamped_list, names):
    if not HAVE_MPL or np is None:
        print("matplotlib or numpy not available; skipping scatter plot.")
        return None
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    xs = [p[0] for p in clamped_list]
    ys = [p[1] for p in clamped_list]
    zs = [p[2] for p in clamped_list]
    ax.scatter(xs, ys, zs, c='blue', s=40, depthshade=True)
    for n, x, y, z in zip(names, xs, ys, zs):
        ax.text(x, y, z, n, fontsize=8)

    # Workspace box as scatter of its 8 corners
    reach_corners = [
        [X_MIN, Y_MIN, Z_MIN],
        [X_MAX, Y_MIN, Z_MIN],
        [X_MAX, Y_MAX, Z_MIN],
        [X_MIN, Y_MAX, Z_MIN],
        [X_MIN, Y_MIN, Z_MAX],
        [X_MAX, Y_MIN, Z_MAX],
        [X_MAX, Y_MAX, Z_MAX],
        [X_MIN, Y_MAX, Z_MAX],
    ]
    rcx = [p[0] for p in reach_corners]
    rcy = [p[1] for p in reach_corners]
    rcz = [p[2] for p in reach_corners]
    ax.scatter(rcx, rcy, rcz, c='red', s=30, alpha=0.6, label='reach bounds')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Waypoints and Baxter Left Arm Reach Bounds')
    ax.set_xlim([X_MIN - 0.05, X_MAX + 0.05])
    ax.set_ylim([Y_MIN - 0.05, Y_MAX + 0.05])
    ax.set_zlim([Z_MIN - 0.05, Z_MAX + 0.05])

    ensure_dir(config_dir)
    img_path = os.path.join(config_dir, "waypoints_scatter.png")
    plt.tight_layout()
    plt.savefig(img_path, dpi=150)
    plt.close(fig)
    print("Saved waypoint scatter plot to %s" % img_path)
    return img_path

def load_pcd_to_np(path):
  pc = pypcd.PointCloud.from_path(path)
  x = pc.pc_data['x']
  y = pc.pc_data['y']
  z = pc.pc_data['z']
  xyz = np.vstack((x, y, z)).T

  # Try to extract color if present
  if 'rgb' in pc.pc_data.dtype.names:
    # Decode PCL-style packed float32 RGB
    rgb_float = pc.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))
  # join xyz and rgb
  xyzrgb = np.hstack((xyz, rgb))
  return xyzrgb

def load_pcd(path):
  pc = pypcd.PointCloud.from_path(path)
  return pc

def create_bound_box_np(npoints, x_min, x_max, y_min, y_max, z_min, z_max):
  """
  Create points along the 12 edges of an axis-aligned bounding box.
  Returns an array of shape (npoints*12, 6) suitable for scatter/PCD output,
  with XYZ plus RGB (0-1) giving each edge a unique color.
  """
  if np is None:
    raise ImportError("numpy is required to generate bounding-box points")
  npoints = max(int(npoints), 2)

  def _edge(p0, p1):
    return np.linspace(p0, p1, npoints)

  corners = [
    np.array([x_min, y_min, z_min]),
    np.array([x_max, y_min, z_min]),
    np.array([x_max, y_max, z_min]),
    np.array([x_min, y_max, z_min]),
    np.array([x_min, y_min, z_max]),
    np.array([x_max, y_min, z_max]),
    np.array([x_max, y_max, z_max]),
    np.array([x_min, y_max, z_max]),
  ]

  edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
  ]

  edge_colors = [
    (1.0, 0.0, 0.0),   # red
    (0.0, 1.0, 0.0),   # green
    (0.0, 0.0, 1.0),   # blue
    (1.0, 1.0, 0.0),   # yellow
    (1.0, 0.0, 1.0),   # magenta
    (0.0, 1.0, 1.0),   # cyan
    (0.5, 0.5, 0.0),   # olive
    (0.5, 0.0, 0.5),   # purple
    (0.0, 0.5, 0.5),   # teal
    (0.8, 0.3, 0.3),   # soft red
    (0.3, 0.8, 0.3),   # soft green
    (0.3, 0.3, 0.8),   # soft blue
  ]

  pts_with_colors = []
  for (i, j), color in zip(edges, edge_colors):
    line_pts = _edge(corners[i], corners[j])
    color_block = np.tile(np.array(color), (line_pts.shape[0], 1))
    pts_with_colors.append(np.hstack((line_pts, color_block)))

  return np.vstack(pts_with_colors)


def join_np_to_pcd(ref_pcd, points_np):
  """
  Convert ref_pcd to xyzrgb, append points_np (3- or 6-col), and return a new PointCloud.
  """
  def _pack_rgb(rgb_arr):
    """Pack Nx3 RGB (0-1 or 0-255) into a float32 'rgb' field for PCL."""
    arr = np.asarray(rgb_arr, dtype=float)
    if arr.ndim == 1:
      arr = arr.reshape(1, -1)
    if arr.size == 0:
      return np.zeros((0,), dtype=np.float32)
    if arr.shape[1] != 3:
      raise ValueError("RGB array must have shape (N,3)")
    if arr.max() > 2.0:
      arr255 = np.clip(arr, 0, 255)
    else:
      arr255 = np.clip(arr * 255.0, 0, 255)
    arr_uint = arr255.astype(np.uint32)
    packed = (arr_uint[:, 0] << 16) | (arr_uint[:, 1] << 8) | arr_uint[:, 2]
    return packed.view(np.float32)

  # Extract xyz from ref
  x = ref_pcd.pc_data['x']
  y = ref_pcd.pc_data['y']
  z = ref_pcd.pc_data['z']
  xyz = np.vstack((x, y, z)).T

  # Extract or default RGB
  if 'rgb' in ref_pcd.pc_data.dtype.names:
    rgb_float = ref_pcd.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  elif all(ch in ref_pcd.pc_data.dtype.names for ch in ('r', 'g', 'b')):
    r = ref_pcd.pc_data['r']
    g = ref_pcd.pc_data['g']
    b = ref_pcd.pc_data['b']
    rgb = np.vstack((r, g, b)).T
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))

  base_xyzrgb = np.hstack((xyz, rgb))

  # Normalize incoming points to xyzrgb
  pts = np.asarray(points_np, dtype=float)
  if pts.ndim == 1:
    pts = pts.reshape(1, -1)
  if pts.size == 0:
    new_pts = np.zeros((0, 6))
  elif pts.shape[1] >= 6:
    new_pts = pts[:, :6]
  elif pts.shape[1] == 3:
    default_color = np.array([[0.6, 0.6, 0.6]])
    colors = np.tile(default_color, (pts.shape[0], 1))
    new_pts = np.hstack((pts, colors))
  else:
    raise ValueError("points_np must have 3 or 6 columns")

  comb_xyzrgb_np = np.vstack((base_xyzrgb, new_pts)).astype(np.float32)
  packed_rgb = _pack_rgb(comb_xyzrgb_np[:, 3:6])

  # Build structured array
  dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
           ('rgb', 'f4')]
  pc_data = np.zeros(comb_xyzrgb_np.shape[0], dtype=dtype)
  pc_data['x'] = comb_xyzrgb_np[:, 0]
  pc_data['y'] = comb_xyzrgb_np[:, 1]
  pc_data['z'] = comb_xyzrgb_np[:, 2]
  pc_data['rgb'] = packed_rgb

  metadata = {
    'version': '0.7',
    'fields': ['x', 'y', 'z', 'rgb'],
    'size': [4, 4, 4, 4],
    'type': ['F', 'F', 'F', 'F'],
    'count': [1, 1, 1, 1],
    'width': pc_data.shape[0],
    'height': 1,
    'points': pc_data.shape[0],
    'viewpoint': ref_pcd.metadata.get('viewpoint', [0, 0, 0, 1, 0, 0, 0]) if hasattr(ref_pcd, 'metadata') else [0, 0, 0, 1, 0, 0, 0],
    'data': 'ascii',
  }

  comb_xyzrgb_pcd = pypcd.PointCloud(metadata, pc_data)
  return comb_xyzrgb_pcd


def create_sphere_mesh( radius,
                          center,
                          n_theta=70,
                          n_phi=70):
    """
    Generate a spherical surface mesh as a point cloud.
    Parameters
    ----------
    radius : float
        Sphere radius.
    n_theta : int
        Number of polar samples.
    n_phi : int
        Number of azimuthal samples.
    center : tuple of float
        Sphere center (x, y, z).

    Returns
    -------
    points : ndarray of shape (N, 3)
        3D Cartesian coordinates of the sphere surface.
    """
    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    theta, phi = np.meshgrid(theta, phi)

    x = radius * np.sin(theta) * np.cos(phi) + center[0]
    y = radius * np.sin(theta) * np.sin(phi) + center[1]
    z = radius * np.cos(theta) + center[2]

    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return points


def plot_scene_pcd_with_mesh_sphere(scene_pcd, sphere_np, save_dir, filename):
  """
  Plot scene point cloud + sphere overlay and save combined PCD (x,y,z,r,g,b).
  scene_pcd: pypcd.PointCloud
  sphere_np: Nx3 (xyz) or Nx6 (xyzrgb)
  save_dir: directory (or file path; directory will be derived)
  filename: output PCD filename
  """
  # Derive output directory
  out_dir = save_dir
  if save_dir.endswith('.pcd'):
    out_dir = os.path.dirname(save_dir)
  out_dir = out_dir if out_dir else "."
  ensure_dir(out_dir)
  pcd_path = os.path.join(out_dir, filename)

  # 2. scatter plot 3D
  # Convert scene PCD to xyzrgb np
  x = scene_pcd.pc_data['x']
  y = scene_pcd.pc_data['y']
  z = scene_pcd.pc_data['z']
  xyz = np.vstack((x, y, z)).T
  if 'rgb' in scene_pcd.pc_data.dtype.names:
    rgb_float = scene_pcd.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  elif all(ch in scene_pcd.pc_data.dtype.names for ch in ('r', 'g', 'b')):
    r = scene_pcd.pc_data['r']
    g = scene_pcd.pc_data['g']
    b = scene_pcd.pc_data['b']
    rgb = np.vstack((r, g, b)).T
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))
  scene_xyzrgb = np.hstack((xyz, rgb))

  # 3. wire mesh sphere
  # 4. save combined as PCD
  # Normalize sphere input to xyzrgb
  sphere_np = np.asarray(sphere_np)
  if sphere_np.size == 0:
    sphere_xyzrgb = np.zeros((0, 6))
  elif sphere_np.shape[1] >= 6:
    sphere_xyzrgb = sphere_np[:, :6]
  else:
    default_color = np.array([1.0, 0.4, 0.0])  # orange
    colors = np.tile(default_color, (sphere_np.shape[0], 1))
    sphere_xyzrgb = np.hstack((sphere_np[:, :3], colors))

  combined = np.vstack((scene_xyzrgb, sphere_xyzrgb))

  def _pack_rgb(rgb_arr):
    arr = np.asarray(rgb_arr, dtype=float)
    if arr.ndim == 1:
      arr = arr.reshape(1, -1)
    if arr.size == 0:
      return np.zeros((0,), dtype=np.float32)
    if arr.shape[1] != 3:
      raise ValueError("RGB array must have shape (N,3)")
    if arr.max() > 2.0:
      arr255 = np.clip(arr, 0, 255)
    else:
      arr255 = np.clip(arr * 255.0, 0, 255)
    arr_uint = arr255.astype(np.uint32)
    packed = (arr_uint[:, 0] << 16) | (arr_uint[:, 1] << 8) | arr_uint[:, 2]
    return packed.view(np.float32)

  # Save combined PCD (ASCII) with packed rgb field for compatibility
  with open(pcd_path, "w") as f:
    f.write("# .PCD v0.7 - Point Cloud Data file format\n")
    f.write("VERSION 0.7\n")
    f.write("FIELDS x y z rgb\n")
    f.write("SIZE 4 4 4 4\n")
    f.write("TYPE F F F F\n")
    f.write("COUNT 1 1 1 1\n")
    f.write("WIDTH %d\n" % combined.shape[0])
    f.write("HEIGHT 1\n")
    f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
    f.write("POINTS %d\n" % combined.shape[0])
    f.write("DATA ascii\n")
    packed_rgb = _pack_rgb(combined[:, 3:6])
    # Write packed rgb float; use scientific notation to preserve bits
    for (xv, yv, zv), rgb_val in zip(combined[:, :3], packed_rgb):
      f.write("{:.6f} {:.6f} {:.6f} {:.9e}\n".format(xv, yv, zv, float(rgb_val)))

  # Optional visualization
  if HAVE_MPL and np is not None:

    # Matplotlib (esp. older versions) expects a 1D list of per-point colors.
    # Normalize to 0-1 and convert to tuples to avoid shape errors.
    def _prep_colors(rgb_block):
      arr = np.asarray(rgb_block, dtype=float)
      if arr.size == 0:
        return []
      max_val = arr.max()
      # Treat clearly 0-255 data by scaling; otherwise clamp normalized ranges.
      if max_val > 2.0:
        arr = arr / 255.0
      arr = np.clip(arr, 0.0, 1.0)
      return [tuple(row) for row in arr]

    scene_colors = _prep_colors(scene_xyzrgb[:, 3:6])

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(scene_xyzrgb[:, 0], scene_xyzrgb[:, 1], scene_xyzrgb[:, 2],
               c=scene_colors, s=4, alpha=0.6, label='scene')
    if sphere_xyzrgb.size:
      sphere_colors = _prep_colors(sphere_xyzrgb[:, 3:6])
      ax.scatter(sphere_xyzrgb[:, 0], sphere_xyzrgb[:, 1], sphere_xyzrgb[:, 2],
                 c=sphere_colors, s=4, alpha=0.4, label='sphere')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend(loc='best')
    plt.tight_layout()
    png_path = os.path.join(out_dir, os.path.splitext(filename)[0] + ".png")
    plt.savefig(png_path, dpi=150)
    print("Saved scatter plot to %s" % png_path)
    backend = matplotlib.get_backend().lower()
    if backend.startswith('agg'):
      print("Matplotlib backend '%s' is non-interactive; PNG saved only." % backend)
    else:
      plt.show(block=True)
    plt.close(fig)

  print("Saved combined scene + sphere PCD to %s" % pcd_path)
  return pcd_path



def plot_scene_pcd_with_mesh_sphere_crop(scene_pcd, sphere_np, save_dir, filename):
  """
  Plot scene point cloud + sphere overlay and save combined PCD (x,y,z,r,g,b).
  scene_pcd: pypcd.PointCloud
  sphere_np: Nx3 (xyz) or Nx6 (xyzrgb)
  save_dir: directory (or file path; directory will be derived)
  filename: output PCD filename
  """
  # Derive output directory
  out_dir = save_dir
  if save_dir.endswith('.pcd'):
    out_dir = os.path.dirname(save_dir)
  out_dir = out_dir if out_dir else "."
  ensure_dir(out_dir)
  pcd_path = os.path.join(out_dir, filename)

  # 2. scatter plot 3D
  # Convert scene PCD to xyzrgb np
  x = scene_pcd.pc_data['x']
  y = scene_pcd.pc_data['y']
  z = scene_pcd.pc_data['z']
  xyz = np.vstack((x, y, z)).T
  if 'rgb' in scene_pcd.pc_data.dtype.names:
    rgb_float = scene_pcd.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  elif all(ch in scene_pcd.pc_data.dtype.names for ch in ('r', 'g', 'b')):
    r = scene_pcd.pc_data['r']
    g = scene_pcd.pc_data['g']
    b = scene_pcd.pc_data['b']
    rgb = np.vstack((r, g, b)).T
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))
  scene_xyzrgb = np.hstack((xyz, rgb))

  # 3. wire mesh sphere
  # 4. save combined as PCD
  # Normalize sphere input to xyzrgb
  sphere_np = np.asarray(sphere_np)
  if sphere_np.size == 0:
    sphere_xyzrgb = np.zeros((0, 6))
  elif sphere_np.shape[1] >= 6:
    sphere_xyzrgb = sphere_np[:, :6]
  else:
    default_color = np.array([1.0, 0.4, 0.0])  # orange
    colors = np.tile(default_color, (sphere_np.shape[0], 1))
    sphere_xyzrgb = np.hstack((sphere_np[:, :3], colors))

  # Crop scene and sphere independently so both saved PCD and visualization
  # show exactly the same (cropped) region.
  scene_xyzrgb_crop = crop_xyzrgb(scene_xyzrgb, CROP_X_MIN, CROP_X_MAX, CROP_Y_MIN, CROP_Y_MAX, CROP_Z_MIN, CROP_Z_MAX)
  sphere_xyzrgb_crop = crop_xyzrgb(sphere_xyzrgb, CROP_X_MIN, CROP_X_MAX, CROP_Y_MIN, CROP_Y_MAX, CROP_Z_MIN, CROP_Z_MAX)

  combinedn = np.vstack((scene_xyzrgb_crop, sphere_xyzrgb_crop))

  def _pack_rgb(rgb_arr):
    arr = np.asarray(rgb_arr, dtype=float)
    if arr.ndim == 1:
      arr = arr.reshape(1, -1)
    if arr.size == 0:
      return np.zeros((0,), dtype=np.float32)
    if arr.shape[1] != 3:
      raise ValueError("RGB array must have shape (N,3)")
    if arr.max() > 2.0:
      arr255 = np.clip(arr, 0, 255)
    else:
      arr255 = np.clip(arr * 255.0, 0, 255)
    arr_uint = arr255.astype(np.uint32)
    packed = (arr_uint[:, 0] << 16) | (arr_uint[:, 1] << 8) | arr_uint[:, 2]
    return packed.view(np.float32)

  # Save combined PCD (ASCII) with packed rgb field for compatibility
  with open(pcd_path, "w") as f:
    f.write("# .PCD v0.7 - Point Cloud Data file format\n")
    f.write("VERSION 0.7\n")
    f.write("FIELDS x y z rgb\n")
    f.write("SIZE 4 4 4 4\n")
    f.write("TYPE F F F F\n")
    f.write("COUNT 1 1 1 1\n")
    f.write("WIDTH %d\n" % combinedn.shape[0])
    f.write("HEIGHT 1\n")
    f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
    f.write("POINTS %d\n" % combinedn.shape[0])
    f.write("DATA ascii\n")
    packed_rgb = _pack_rgb(combinedn[:, 3:6])
    # Write packed rgb float; use scientific notation to preserve bits
    for (xv, yv, zv), rgb_val in zip(combinedn[:, :3], packed_rgb):
      f.write("{:.6f} {:.6f} {:.6f} {:.9e}\n".format(xv, yv, zv, float(rgb_val)))

  # Optional visualization
  if HAVE_MPL and np is not None:
    # Matplotlib (esp. older versions) expects a 1D list of per-point colors.
    # Normalize to 0-1 and convert to tuples to avoid shape errors.
    def _prep_colors(rgb_block):
      arr = np.asarray(rgb_block, dtype=float)
      if arr.size == 0:
        return []
      max_val = arr.max()
      # Treat clearly 0-255 data by scaling; otherwise clamp normalized ranges.
      if max_val > 2.0:
        arr = arr / 255.0
      arr = np.clip(arr, 0.0, 1.0)
      return [tuple(row) for row in arr]

    scene_colors = _prep_colors(scene_xyzrgb_crop[:, 3:6])

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(scene_xyzrgb_crop[:, 0], scene_xyzrgb_crop[:, 1], scene_xyzrgb_crop[:, 2],
               c=scene_colors, s=4, alpha=0.6, label='scene (cropped)')
    if sphere_xyzrgb_crop.size:
      sphere_colors = _prep_colors(sphere_xyzrgb_crop[:, 3:6])
      ax.scatter(sphere_xyzrgb_crop[:, 0], sphere_xyzrgb_crop[:, 1], sphere_xyzrgb_crop[:, 2],
                 c=sphere_colors, s=4, alpha=0.4, label='sphere (cropped)')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend(loc='best')
    plt.tight_layout()
    png_path = os.path.join(out_dir, os.path.splitext(filename)[0] + ".png")
    plt.savefig(png_path, dpi=150)
    print("Saved scatter plot to %s" % png_path)
    backend = matplotlib.get_backend().lower()
    if backend.startswith('agg'):
      print("Matplotlib backend '%s' is non-interactive; PNG saved only." % backend)
    else:
      plt.show(block=True)
    plt.close(fig)

  print("Saved combined scene + sphere PCD to %s" % pcd_path)
  return pcd_path


def crop_xyzrgb(combined, CROP_X_MIN, CROP_X_MAX, CROP_Y_MIN, CROP_Y_MAX, CROP_Z_MIN, CROP_Z_MAX):
  mask = (
    (combined[:, 0] >= CROP_X_MIN) & (combined[:, 0] <= CROP_X_MAX) &
    (combined[:, 1] >= CROP_Y_MIN) & (combined[:, 1] <= CROP_Y_MAX) &
    (combined[:, 2] >= CROP_Z_MIN) & (combined[:, 2] <= CROP_Z_MAX)
  )
  new_combined = combined[mask].copy()
  return new_combined


def main():
  # Set random seed if configured
  if RANDOM_SEED is not None:
      random.seed(RANDOM_SEED)


  # 1. gen all pairs
  # if QUAL_TEST_EN:
  #   test_list = list(wp_names)
  # else:
  all_testsets = list(itertools.combinations(wp_names, TEST_LEN))


  # pdb.set_trace()
  num_pairs = len(all_testsets)

  print("Total unordered waypoint pairs available: %d" % num_pairs)

  if NUM_TESTS > num_pairs:
    raise ValueError("NUM_TESTS (%d) cannot exceed total pairs (%d)"
                        % (NUM_TESTS, num_pairs))

  # 2. sampled pairs - uniform
  tests = random.sample(all_testsets, NUM_TESTS)
  print("Sampled %d pairs." % NUM_TESTS)

  # 3. Base session directory (e.g., ~/home/dynamic_tests/session_001)
  session_dir = os.path.join(BASE_ROOT, SESSION_NAME)
  ensure_dir(session_dir)
  config_dir = os.path.join(session_dir, "config")
  ensure_dir(config_dir)
  print("Session directory: %s" % session_dir)

  # Normalize and clamp all waypoints once for plotting/PCD output
  all_waypoints = [WAYPOINTS_BY_NAME[name] for name in wp_names]

  # plot clamped waypoints, waypoint bound box, reference pcd, and arm reach bound sphere
  # print("all_waypoints shape:", np.array(all_waypoints).shape)

  # Shape (N, 3) so downstream scatter/PCD keep correct xyz and default colors
  all_waypoints = np.array([wp["tcp_xyz"] for wp in all_waypoints])
  # pdb.set_trace()
  all_waypoints_xyzrgb = np.hstack((all_waypoints, np.tile(np.array([[1.0, 0.0, 0.0]]), (all_waypoints.shape[0], 1))))

  test_scene_pcd_dir = os.path.join(config_dir, "test_scene_reference.pcd")
  tcp_xmin, tcp_xmax = all_waypoints[:,0].min(), all_waypoints[:,0].max()
  tcp_ymin, tcp_ymax = all_waypoints[:,1].min(), all_waypoints[:,1].max()
  tcp_zmin, tcp_zmax = all_waypoints[:,2].min(), all_waypoints[:,2].max()
  wps_boundbox_np = create_bound_box_np(BOUNDBOX_NPOINTS, tcp_xmin, tcp_xmax, tcp_ymin, tcp_ymax, tcp_zmin, tcp_zmax)

  ref_pcd = load_pcd(REFERENCE_PCD_PATH)
  test_scene_pcd = join_np_to_pcd(ref_pcd, wps_boundbox_np)
  test_scene_pcd = join_np_to_pcd(test_scene_pcd, all_waypoints_xyzrgb)

  arm_reach_bound_sphere_np = create_sphere_mesh(radius=ARM_REACH_RADIUS, center=ARM_BASE_XYZ)

  plot_scene_pcd_with_mesh_sphere(test_scene_pcd, arm_reach_bound_sphere_np, test_scene_pcd_dir, "test_scene_with_bounds.pcd")
  plot_scene_pcd_with_mesh_sphere_crop(test_scene_pcd, arm_reach_bound_sphere_np, test_scene_pcd_dir, "test_scene_with_bounds_crop.pcd")

  write_wps_table(config_dir, WAYPOINTS_BY_NAME, INIT_WAYPOINT)
  write_test_summary(config_dir, SESSION_NAME, NUM_TESTS, tests)
  print("Wrote test summary and waypoint table to file.")



  save_pointcloud_pcd(config_dir, all_waypoints_xyzrgb, "waypoints_pointcloud.pcd")

  save_scatter_plot(config_dir, all_waypoints, wp_names)

  # 4. For each sampled pair, create directory + JSON/YAML config
  for idx, wp_list in enumerate(tests, start=1):
    test_name = "test_%03d" % idx
    test_dir = os.path.join(session_dir, test_name)
    ensure_dir(test_dir)

    # config_path = os.path.join(test_dir, "%s_config.json" % test_name)
    config_yaml_path = os.path.join(test_dir, "%s_config.yaml" % test_name)


    config_data = {
        "test_id": int(idx),
        "test_name": test_name,
        "wp_list": list(wp_list),
        "num_tests": int(NUM_TESTS),
        "random_seed": int(RANDOM_SEED),
        "session_name": SESSION_NAME,
        "qual_test_en": QUAL_TEST_EN,
        "test_len": int(TEST_LEN),
        "waypoint_loop": int(WAYPOINT_LOOP),
        "testrun_loop": int(TESTRUN_LOOP),
        "wp_joint_vel": float(WP_JOINT_VEL),
        "wp_tcp_vel": float(WP_TCP_VEL),
        "wp_tcp_accel": float(WP_TCP_ACCEL),
        "wp_pose_tol": float(WP_POSE_TOL),
        "wp_quat_tol": float(WP_QUAT_TOL),
        "testrun_sleep_secs": float(TESTRUN_SLEEP_SECS),
        "wp_sleep_secs": float(WP_SLEEP_SECS),
    }

    with open(config_yaml_path, "w") as f:
      yaml.safe_dump(config_data, f, default_flow_style=False)

    print("Created: %s" % (config_yaml_path))

  print("Done. Generated %d test configurations." % NUM_TESTS)


if __name__ == "__main__":
    main()
