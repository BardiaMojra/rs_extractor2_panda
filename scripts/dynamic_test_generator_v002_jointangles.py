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
SESSION_NAME = "dataset_session_001_jointangles_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M") # Session name and base directory (under user home)
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions

WAYPOINT_LOOP = 5
TESTRUN_LOOP = 3
# Default orientation (same for all waypoints)
rot_x, rot_y, rot_z, rot_w = -0.58, 0.41, 0.27, 0.65

# Home/init pose waypoint
INIT_POSE_XYZ = [0.467657276182, 1.03632715358, 0.562434023692]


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

# ---------------------------------------------------------------------------
# WAYPOINT DEFINITIONS (27 XYZ points)
# ---------------------------------------------------------------------------
# # all left have x = 0.35
# l1 = [0.35, 1.00, 0.65]
# l2 = [0.35, 1.15, 0.65]
# l3 = [0.35, 1.30, 0.65]
# l4 = [0.35, 1.00, 0.50]
# l5 = [0.35, 1.15, 0.50]
# l6 = [0.35, 1.30, 0.50]
# l7 = [0.35, 1.00, 0.30]
# l8 = [0.35, 1.15, 0.30]
# l9 = [0.35, 1.30, 0.30]
# c1 = [0.50, 1.00, 0.65]
# c2 = [0.50, 1.15, 0.65]
# c3 = [0.50, 1.30, 0.65]
# c4 = [0.50, 1.00, 0.50]
# c5 = [0.50, 1.15, 0.50]
# c6 = [0.50, 1.30, 0.50]
# c7 = [0.50, 1.00, 0.30]
# c8 = [0.50, 1.15, 0.30]
# c9 = [0.50, 1.30, 0.30]
# r1 = [0.65, 1.00, 0.65]
# r2 = [0.65, 1.15, 0.65]
# r3 = [0.65, 1.30, 0.65]
# r4 = [0.65, 1.00, 0.50]
# r5 = [0.65, 1.15, 0.50]
# r6 = [0.65, 1.30, 0.50]
# r7 = [0.65, 1.00, 0.30]
# r8 = [0.65, 1.15, 0.30]
# r9 = [0.65, 1.30, 0.30]


wpoint_labels = ["wp_lab", "tcp_pose_x", "tcp_pose_y", "tcp_pose_z", "tcp_ort_x", "tcp_ort_y", "tcp_ort_z", "tcp_ort_w",
                           "ja_left_e0", "ja_left_e1", "ja_left_s0", "ja_left_s1", "ja_left_w0", "ja_left_w1", "ja_left_w2"]

l1 = ["l1", 0.290560, 1.366453, 0.516789, -0.608471, 0.393209, 0.294908, 0.623040, 1.9615779325084728, 0.88970885697354,    0.08551942892461181, -0.0161067982727968, 0.6312330942148477, -0.4486893804564835, -3.0426508927707183]
l2 = ["l2", 0.315034, 1.146965, 0.567392, -0.585330, 0.339004, 0.280215, 0.681135, 2.0091313369329207, 1.7721313052046241, -0.39500005288049406,  0.1292378813793461, 0.3405437349105618, -0.7470486437001965, -2.811403288996992]
l3 = ["l3", 0.353499, 0.946897, 0.592015, -0.602497, 0.392824, 0.254001, 0.646661, 2.265689623706756,  2.1935925266761416, -0.6676651379271263,   0.1361407949248304, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
l4 = ["l4", 0.404632, 1.382839, 0.483329, -0.536836, 0.483561, 0.298610, 0.623544, 2.3048061337978343, 0.6101408583814233,  0.21629129109184334,  0.1188835110611195, 0.3704563602743274, -0.3673883986985566, -3.0541557486798587]
l5 = ["l5", 0.302850, 1.261027, 0.400387, -0.566890, 0.426987, 0.278062, 0.647302, 1.9673303604630432, 1.4818254410973097, -0.13230584295511694,  0.3666214083046138, -0.026077673394052, -0.7232719414879726, -2.607383844208232]
l6 = ["l6", 0.196939, 1.052579, 0.500261, -0.626037, 0.376713, 0.302613, 0.612038, 1.9220779272204234, 2.1406701894940947, -0.4663301595171658,  -0.0383495196971353,  0.462878702744423, -1.0496263541105944, -2.5003886842532244]
l7 = ["l7", 0.278989, 1.402958, 0.226684, -0.611618, 0.390742, 0.298606, 0.619741, 2.0129662889026343, 0.6308495990178764,  0.2132233295160725,   0.3823447113804393, -0.746281653306253, -0.1135145783035206, -1.949689581402361]
l8 = ["l8", 0.224919, 1.236673, 0.252189, -0.532791, 0.505945, 0.356248, 0.577270, 1.721893434401377,  1.5750147739613485, -0.1587670115461403,   0.4659466643201944, -0.231247603773726, -0.7915340865488735, -2.1000196986151316]
l9 = ["l9", 0.222952, 1.115171, 0.262770, -0.507445, 0.452939, 0.331858, 0.653617, 1.4657186428245128, 1.9163254992658532, -0.36201946594095763,  0.4824369577899626, -0.546480655684178, -1.0289176134741413, -1.9750002644024702]
c1 = ["c1", 0.471203, 1.329554, 0.616611, -0.623974, 0.334459, 0.174940, 0.684244, 1.5431846726127263, 0.5679563867145745,  0.00038349519697135, -0.3792767498046685, -1.515573018430788,  0.3025777104103979, -0.6638301859574128]
c2 = ["c2", 0.445509, 1.161250, 0.605116, -0.675111, 0.340454, 0.251060, 0.604388, 1.7951410170229054, 1.275888520323693,  -0.5460971604872072,  -0.4391020005321996, -1.477990489127596,  0.4740000634565928, -0.4452379236837413]
c3 = ["c3", 0.363156, 0.965861, 0.588572, -0.667690, 0.388679, 0.316193, 0.550582, 2.117660477675814,  1.8983012250081994, -0.952602069276842,   -0.3236699462438223, -1.645194395007106,  0.6611457195786133,  0.02684466378799474]
c4 = ["c4", 0.513552, 1.320211, 0.506787, -0.603289, 0.353153, 0.248662, 0.670442, 2.227723599206592,  0.7175195135334023, -0.0548398131669035,   0.0993252560155805, -1.870689570826262,  0.3102476143498249, -0.9637234299890112]
c5 = ["c5", 0.473434, 1.147849, 0.515840, -0.645736, 0.357409, 0.305357, 0.601699, 1.4944807825973643, 1.3947720313848124, -0.6350680461845613,  -0.5016117176385303, -1.009742853625573,  0.1012427320004373, -0.656543777214957]
c6 = ["c6", 0.407304, 0.926258, 0.507701, -0.613013, 0.410083, 0.347354, 0.579131, 1.7126895496740644, 2.0708740636453085, -1.2352380294447294,  -0.7374612637759127, -0.462495207547452, -0.1641359443037392, -0.826815644670238]
c7 = ["c7", 0.527163, 1.351736, 0.294569, -0.568917, 0.476964, 0.274288, 0.611233, 1.7464371270075436, 0.4467719044716267, 0.03681553890924993,   0.1127475879095779, -1.296213765763174,  0.0759320490003279, -0.9391797373828445]
c8 = ["c8", 0.529186, 1.141731, 0.241844, -0.484919, 0.537222, 0.437020, 0.534097, 1.8449953926291813, 1.4557477677032578, -0.616276781532965,    0.5537670644266344, -2.495786741889568,  0.2197427478645855,  0.2718980946526896]
c9 = ["c9", 0.520153, 1.003946, 0.199125, -0.597554, 0.409107, 0.249132, 0.643034, 1.1965050145506226, 1.8189177192351293, -0.8697671067310296,   0.0084368943333697, -0.723271941487972, -0.5119660879567568, -1.4733885467639398]
r1 = ["r1", 0.676339, 1.221743, 0.658843, -0.563344, 0.351856, 0.169681, 0.728045, 1.8768254939778037, 0.4483058852595121, -0.19673303604630432, -0.2469709068495516, -1.004757416064946,  0.2991262536376556, -1.472238061173026]
r2 = ["r2", 0.700124, 1.035409, 0.625299, -0.612179, 0.367948, 0.192129, 0.673007, 1.889097340280887,  1.1504855909140603, -0.7754272882760767,  -0.2657621715011479, -1.237539000626557,  0.4114903463502622, -0.9476166317162144]
r3 = ["r3", 0.641043, 0.925350, 0.626877, -0.640089, 0.360903, 0.190199, 0.651045, 1.9493060862053895, 1.5075196192943903, -1.07953897947436,    -0.3390097541226764, -1.234854534247758,  0.4486893804564835, -0.7738933074881912]
r4 = ["r4", 0.694849, 1.245123, 0.553874, -0.570940, 0.374636, 0.151220, 0.714708, 2.1399031991001523, 0.4555922940019679, -0.13460681413694506, -0.0418009764698775, -1.401291449733325,  0.2531068300010932, -1.4308205799001197]
r5 = ["r5", 0.775117, 1.073463, 0.506922, -0.599545, 0.461638, 0.176867, 0.629408, 2.1598449493426624, 0.9809807138527221, -0.5633544443509182,   0.0383495196971353, -1.804344901750218,  0.6005534784571395, -0.7830971922155037]
r6 = ["r6", 0.763780, 0.936668, 0.476401, -0.571183, 0.504095, 0.206124, 0.614127, 1.9558255045539026, 1.4419419406122889, -0.9564370212465555,   0.0011504855909140, -1.791689560250163,  0.5388107517447516, -0.3673883986985566]
r7 = ["r7", 0.793732, 1.186533, 0.343696, -0.399768, 0.597829, 0.292250, 0.630377, 2.0455633806451994, 0.5886651273510275, -0.2542573155920073,   0.2339320701525256,  0.771208841109391, -0.0820679721518696, -3.024243123316093]
r8 = ["r8", 0.638581, 1.076137, 0.433897, -0.549040, 0.443043, 0.221284, 0.673277, 1.8484468494019235, 1.5194079704005024, -0.7244224270788866,   0.1998009976220751,  0.426446659032145, -0.3965340336683794, -2.838247952784987]
r9 = ["r9", 0.649395, 0.925262, 0.389231, -0.585415, 0.491603, 0.186192, 0.617210, 1.6866118762800124, 1.840393450265525,  -1.076471017898589,   -0.0575242795457030,  0.670349604305925, -0.4670971499111085, -2.722432403299638]



# # waypoints
# l1=[0.290560, 1.366453, 0.516789];  l1_tcp_ort=[-0.608471, 0.393209, 0.294908, 0.623040]
# l2=[0.315034, 1.146965, 0.567392];  l2_tcp_ort=[-0.585330, 0.339004, 0.280215, 0.681135]
# l3=[0.353499, 0.946897, 0.592015];  l3_tcp_ort=[-0.602497, 0.392824, 0.254001, 0.646661]
# l4=[0.404632, 1.382839, 0.483329];  l4_tcp_ort=[-0.536836, 0.483561, 0.298610, 0.623544]
# l5=[0.302850, 1.261027, 0.400387];  l5_tcp_ort=[-0.566890, 0.426987, 0.278062, 0.647302]
# l6=[0.196939, 1.052579, 0.500261];  l6_tcp_ort=[-0.626037, 0.376713, 0.302613, 0.612038]
# l7=[0.278989, 1.402958, 0.226684];  l7_tcp_ort=[-0.611618, 0.390742, 0.298606, 0.619741]
# l8=[0.224919, 1.236673, 0.252189];  l8_tcp_ort=[-0.532791, 0.505945, 0.356248, 0.577270]
# l9=[0.222952, 1.115171, 0.262770];  l9_tcp_ort=[-0.507445, 0.452939, 0.331858, 0.653617]
# c1=[0.471203, 1.329554, 0.616611];  c1_tcp_ort=[-0.623974, 0.334459, 0.174940, 0.684244]
# c2=[0.445509, 1.161250, 0.605116];  c2_tcp_ort=[-0.675111, 0.340454, 0.251060, 0.604388]
# c3=[0.363156, 0.965861, 0.588572];  c3_tcp_ort=[-0.667690, 0.388679, 0.316193, 0.550582]
# c4=[0.513552, 1.320211, 0.506787];  c4_tcp_ort=[-0.603289, 0.353153, 0.248662, 0.670442]
# c5=[0.473434, 1.147849, 0.515840];  c5_tcp_ort=[-0.645736, 0.357409, 0.305357, 0.601699]
# c6=[0.407304, 0.926258, 0.507701];  c6_tcp_ort=[-0.613013, 0.410083, 0.347354, 0.579131]
# c7=[0.527163, 1.351736, 0.294569];  c7_tcp_ort=[-0.568917, 0.476964, 0.274288, 0.611233]
# c8=[0.529186, 1.141731, 0.241844];  c8_tcp_ort=[-0.484919, 0.537222, 0.437020, 0.534097]
# c9=[0.520153, 1.003946, 0.199125];  c9_tcp_ort=[-0.597554, 0.409107, 0.249132, 0.643034]
# r1=[0.676339, 1.221743, 0.658843];  r1_tcp_ort=[-0.563344, 0.351856, 0.169681, 0.728045]
# r2=[0.700124, 1.035409, 0.625299];  r2_tcp_ort=[-0.612179, 0.367948, 0.192129, 0.673007]
# r3=[0.641043, 0.925350, 0.626877];  r3_tcp_ort=[-0.640089, 0.360903, 0.190199, 0.651045]
# r4=[0.694849, 1.245123, 0.553874];  r4_tcp_ort=[-0.570940, 0.374636, 0.151220, 0.714708]
# r5=[0.775117, 1.073463, 0.506922];  r5_tcp_ort=[-0.599545, 0.461638, 0.176867, 0.629408]
# r6=[0.763780, 0.936668, 0.476401];  r6_tcp_ort=[-0.571183, 0.504095, 0.206124, 0.614127]
# r7=[0.793732, 1.186533, 0.343696];  r7_tcp_ort=[-0.399768, 0.597829, 0.292250, 0.630377]
# r8=[0.638581, 1.076137, 0.433897];  r8_tcp_ort=[-0.549040, 0.443043, 0.221284, 0.673277]
# r9=[0.649395, 0.925262, 0.389231];  r9_tcp_ort=[-0.585415, 0.491603, 0.186192, 0.617210]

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


# ---------------------------------------------------------------------------
# JOINT ANGLES FOR INIT POSE
# ---------------------------------------------------------------------------
wp_init = ["init", 0.507100, 1.051865, 0.565181, -0.575703, 0.454212, 0.260173, 0.628146, 1.7878546082804496, 1.727262367158976, -0.8260486542762953, -0.43603403895642884, -2.2975197250553783, 0.5050631744112725, 0.6638301859574128]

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
# JOINTANGLES_L1 = [1.9615779325084728, 0.88970885697354, 0.08551942892461181, -0.016106798272796843, 0.6312330942148477, -0.44868938045648354, -3.0426508927707183]
# JOINTANGLES_L2 = [2.0091313369329207, 1.7721313052046241, -0.39500005288049406, 0.1292378813793461, 0.34054373491056183, -0.7470486437001965, -2.811403288996992]
# JOINTANGLES_L3 = [2.265689623706756, 2.1935925266761416, -0.6676651379271263, 0.13614079492483047, 0.7148350471546028, -1.1408982109897765, -2.925301362497484]
# JOINTANGLES_L4 = [2.3048061337978343, 0.6101408583814233, 0.21629129109184334, 0.11888351106111957, 0.37045636027432743, -0.3673883986985566, -3.0541557486798587]
# JOINTANGLES_L5 = [1.9673303604630432, 1.4818254410973097, -0.13230584295511694, 0.36662140830461387, -0.026077673394052033, -0.7232719414879726, -2.607383844208232]
# JOINTANGLES_L6 = [1.9220779272204234, 2.1406701894940947, -0.4663301595171658, -0.03834951969713534, 0.4628787027444236, -1.0496263541105944, -2.5003886842532244]
# JOINTANGLES_L7 = [2.0129662889026343, 0.6308495990178764, 0.2132233295160725, 0.38234471138043935, -0.7462816533062537, -0.11351457830352062, -1.949689581402361]
# JOINTANGLES_L8 = [1.721893434401377, 1.5750147739613485, -0.1587670115461403, 0.46594666432019444, -0.23124760377372613, -0.7915340865488735, -2.1000196986151316]
# JOINTANGLES_L9 = [1.4657186428245128, 1.9163254992658532, -0.36201946594095763, 0.48243695778996265, -0.5464806556841787, -1.0289176134741413, -1.9750002644024702]
# JOINTANGLES_C1 = [1.5431846726127263, 0.5679563867145745, 0.0003834951969713534, -0.3792767498046685, -1.5155730184307887, 0.3025777104103979, -0.6638301859574128]
# JOINTANGLES_C2 = [1.7951410170229054, 1.275888520323693, -0.5460971604872072, -0.43910200053219967, -1.4779904891275961, 0.47400006345659285, -0.4452379236837413]
# JOINTANGLES_C3 = [2.117660477675814, 1.8983012250081994, -0.952602069276842, -0.3236699462438223, -1.6451943950071062, 0.6611457195786133, 0.02684466378799474]
# JOINTANGLES_C4 = [2.227723599206592, 0.7175195135334023, -0.05483981316690354, 0.09932525601558054, -1.870689570826262, 0.31024761434982495, -0.9637234299890112]
# JOINTANGLES_C5 = [1.4944807825973643, 1.3947720313848124, -0.6350680461845613, -0.5016117176385303, -1.0097428536255737, 0.1012427320004373, -0.656543777214957]
# JOINTANGLES_C6 = [1.7126895496740644, 2.0708740636453085, -1.2352380294447294, -0.7374612637759127, -0.46249520754745227, -0.16413594430373926, -0.826815644670238]
# JOINTANGLES_C7 = [1.7464371270075436, 0.44677190447162674, 0.03681553890924993, 0.11274758790957791, -1.2962137657631747, 0.07593204900032798, -0.9391797373828445]
# JOINTANGLES_C8 = [1.8449953926291813, 1.4557477677032578, -0.616276781532965, 0.5537670644266344, -2.4957867418895683, 0.21974274786458553, 0.2718980946526896]
# JOINTANGLES_C9 = [1.1965050145506226, 1.8189177192351293, -0.8697671067310296, 0.008436894333369775, -0.7232719414879726, -0.5119660879567568, -1.4733885467639398]
# JOINTANGLES_R1 = [1.8768254939778037, 0.44830588525951215, -0.19673303604630432, -0.2469709068495516, -1.004757416064946, 0.29912625363765566, -1.472238061173026]
# JOINTANGLES_R2 = [1.889097340280887, 1.1504855909140603, -0.7754272882760767, -0.26576217150114795, -1.2375390006265576, 0.4114903463502622, -0.9476166317162144]
# JOINTANGLES_R3 = [1.9493060862053895, 1.5075196192943903, -1.07953897947436, -0.3390097541226764, -1.2348545342477582, 0.44868938045648354, -0.7738933074881912]
# JOINTANGLES_R4 = [2.1399031991001523, 0.4555922940019679, -0.13460681413694506, -0.04180097646987752, -1.4012914497333255, 0.25310683000109324, -1.4308205799001197]
# JOINTANGLES_R5 = [2.1598449493426624, 0.9809807138527221, -0.5633544443509182, 0.03834951969713534, -1.804344901750218, 0.6005534784571395, -0.7830971922155037]
# JOINTANGLES_R6 = [1.9558255045539026, 1.4419419406122889, -0.9564370212465555, 0.0011504855909140602, -1.7916895602501632, 0.5388107517447516, -0.3673883986985566]
# JOINTANGLES_R7 = [2.0455633806451994, 0.5886651273510275, -0.2542573155920073, 0.2339320701525256, 0.7712088411093918, -0.08206797215186963, -3.024243123316093]
# JOINTANGLES_R8 = [1.8484468494019235, 1.5194079704005024, -0.7244224270788866, 0.19980099762207515, 0.426446659032145, -0.39653403366837947, -2.838247952784987]
# JOINTANGLES_R9 = [1.6866118762800124, 1.840393450265525, -1.076471017898589, -0.057524279545703015, 0.6703496043059258, -0.4670971499111085, -2.722432403299638]

WAYPOINTS_BY_NAME = dict(zip(wp_names, wpoints))
# JOINTANGLES_BY_NAME = dict(zip(
#     wp_names,
#     [
#         JOINTANGLES_L1, JOINTANGLES_L2, JOINTANGLES_L3, JOINTANGLES_L4, JOINTANGLES_L5,
#         JOINTANGLES_L6, JOINTANGLES_L7, JOINTANGLES_L8, JOINTANGLES_L9,
#         JOINTANGLES_C1, JOINTANGLES_C2, JOINTANGLES_C3, JOINTANGLES_C4, JOINTANGLES_C5,
#         JOINTANGLES_C6, JOINTANGLES_C7, JOINTANGLES_C8, JOINTANGLES_C9,
#         JOINTANGLES_R1, JOINTANGLES_R2, JOINTANGLES_R3, JOINTANGLES_R4, JOINTANGLES_R5,
#         JOINTANGLES_R6, JOINTANGLES_R7, JOINTANGLES_R8, JOINTANGLES_R9
#     ]
# ))

class waypoint_obj:
  def __init__(self, wp_name, startend, tcp_xyz, tcp_xyzw, joint_angles):
    self.wp_name = wp_name
    self.startend = startend # "start" or "end"
    self.tcp_xyz = tcp_xyz
    self.tcp_xyzw = tcp_xyzw
    self.joint_angles = joint_angles
    self.jointangle_labels = jointangle_labels

class dyn_test_obj:
  def __init__(self, test_name, wp_start, wp_end, ):
    self.test_name = test_name
    self.wp_start = wp_start
    self.wp_end = wp_end
    self.wp_pair = [wp_start[0], wp_end[0]]
    self.wp_init = wp_init
    self.tcp_speed = 0.1  # m/s
    self.tcp_accel = 0.1  # m/s^2
    self.testrun_loop = 3  # number of times to repeat the test
    self.waypoint_loop = 5  # number of times to repeat the waypoint motion within a test run

# ---------------------------------------------------------------------------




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
  return {
          "wp_name": wp.wp_name,
          "startend": wp.startend, # "start" or "end"
          "tcp_xyz": wp.tcp_xyz,
          "tcp_xyzw": wp.tcp_xyzw,
          "joint_angles": wp.joint_angles,
          "jointangle_labels": wp.jointangle_labels,
          }


# def joint_angles_to_dict(joint_values):
#   """Map ordered joint angle list to a named dictionary using JOINTANGLE_NAMES."""
#   if len(joint_values) != len(jointangle_labels):
#     raise ValueError("Expected %d joint angles, got %d" % (len(jointangle_labels), len(joint_values)))
#   return {name: float(val) for name, val in zip(jointangle_labels, joint_values)}


# def clamp_point(point):
#   """Clamp a waypoint to the reachable workspace box."""
#   x = min(max(point[0], X_MIN), X_MAX)
#   y = min(max(point[1], Y_MIN), Y_MAX)
#   z = min(max(point[2], Z_MIN), Z_MAX)
#   return [x, y, z]


def write_test_summary(config_dir, test_list):
  ensure_dir(config_dir)
  summary_path = os.path.join(config_dir, "test_summary.yaml")


  # # for i in range(len(test_list)):
  # test_%3.d:    % (i, test_list[i,0], test_list[i,1])
  # output yaml file format
  with open(summary_path, "w") as f:
      f.write("tests:\n")
      for i, test in enumerate(test_list):
          f.write("  test_%03d:\n" % i)
          f.write("    name: %s\n" % test.test_name)
          f.write("    waypoint_start: %s\n" % test.wp_pair[0])
          f.write("    waypoint_end: %s\n" % test.wp_pair[1])
          f.write("    tcp_speed: %.3f\n" % test.tcp_speed)
          f.write("    tcp_accel: %.3f\n" % test.tcp_accel)
          f.write("    testrun_loop: %d\n" % test.testrun_loop)
          f.write("    waypoint_loop: %d\n" % test.waypoint_loop)

  return


def write_clamped_summary(config_dir, clamped_dict):
  ensure_dir(config_dir)
  clamped_path = os.path.join(config_dir, "clamped_waypoints.json")
  with open(clamped_path, "w") as f:
      json.dump(clamped_dict, f, indent=2, sort_keys=True)
  print("Wrote clamped waypoint summary to %s" % clamped_path)
  return clamped_path


def save_pointcloud_txt(config_dir, clamped_list, names):
    path = os.path.join(config_dir, "waypoints_pointcloud.txt")
    with open(path, "w") as f:
        f.write("# name x y z\n")
        for name, pt in zip(names, clamped_list):
            f.write("%s %.6f %.6f %.6f\n" % (name, pt[0], pt[1], pt[2]))
    print("Saved waypoint pointcloud TXT to %s" % path)
    return path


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

  # Build structured array
  dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
           ('r', 'f4'), ('g', 'f4'), ('b', 'f4')]
  pc_data = np.zeros(comb_xyzrgb_np.shape[0], dtype=dtype)
  pc_data['x'] = comb_xyzrgb_np[:, 0]
  pc_data['y'] = comb_xyzrgb_np[:, 1]
  pc_data['z'] = comb_xyzrgb_np[:, 2]
  pc_data['r'] = comb_xyzrgb_np[:, 3]
  pc_data['g'] = comb_xyzrgb_np[:, 4]
  pc_data['b'] = comb_xyzrgb_np[:, 5]

  metadata = {
    'version': '0.7',
    'fields': ['x', 'y', 'z', 'r', 'g', 'b'],
    'size': [4, 4, 4, 4, 4, 4],
    'type': ['F', 'F', 'F', 'F', 'F', 'F'],
    'count': [1, 1, 1, 1, 1, 1],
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
                          n_theta=50,
                          n_phi=50):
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

  # Save combined PCD (ASCII) with explicit r/g/b fields
  with open(pcd_path, "w") as f:
    f.write("# .PCD v0.7 - Point Cloud Data file format\n")
    f.write("VERSION 0.7\n")
    f.write("FIELDS x y z r g b\n")
    f.write("SIZE 4 4 4 4 4 4\n")
    f.write("TYPE F F F F F F\n")
    f.write("COUNT 1 1 1 1 1 1\n")
    f.write("WIDTH %d\n" % combined.shape[0])
    f.write("HEIGHT 1\n")
    f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
    f.write("POINTS %d\n" % combined.shape[0])
    f.write("DATA ascii\n")
    for row in combined:
      f.write("%.6f %.6f %.6f %.6f %.6f %.6f\n" %
              (row[0], row[1], row[2], row[3], row[4], row[5]))

  # Optional visualization
  if HAVE_MPL and np is not None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(scene_xyzrgb[:, 0], scene_xyzrgb[:, 1], scene_xyzrgb[:, 2],
               c=scene_xyzrgb[:, 3:6], s=4, alpha=0.6, label='scene')
    if sphere_xyzrgb.size:
      ax.scatter(sphere_xyzrgb[:, 0], sphere_xyzrgb[:, 1], sphere_xyzrgb[:, 2],
                 c=sphere_xyzrgb[:, 3:6], s=4, alpha=0.4, label='sphere')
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




def main():
    # Set random seed if configured
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)



    # Build clamped base waypoints (for visualization) and prepare joint-space pair combinations
    # clamped_wpoints = [clamp_point(pt) for pt in wpoints]
    # clamped_records = {name: {"x": pt[0], "y": pt[1], "z": pt[2]} for name, pt in zip(wp_names, clamped_wpoints)}

    # 1. Generate all unordered combinations (pairs) by waypoint name so joint angles can be carried through
    all_pairs = list(itertools.combinations(wp_names, 2))
    num_pairs = len(all_pairs)

    print("Total unordered waypoint pairs available: %d" % num_pairs)

    if NUM_TESTS > num_pairs:
      raise ValueError("NUM_TESTS (%d) cannot exceed total pairs (%d)"
                         % (NUM_TESTS, num_pairs))

    # 2. Uniformly sample NUM_TESTS pairs without replacement
    sampled_pairs = random.sample(all_pairs, NUM_TESTS)

    pdb.set_trace()
    print("Sampled %d pairs." % NUM_TESTS)

    # 3. Base session directory (e.g., ~/home/dynamic_tests/session_001)
    session_dir = os.path.join(BASE_ROOT, SESSION_NAME)
    ensure_dir(session_dir)
    config_dir = os.path.join(session_dir, "config")
    ensure_dir(config_dir)
    print("Session directory: %s" % session_dir)


    # plot clamped waypoints, waypoint bound box, reference pcd, and arm reach bound sphere
    test_scene_pcd_dir = os.path.join(config_dir, "test_scene_reference.pcd")
    wps_clamped_boundbox_np = create_bound_box_np(BOUNDBOX_NPOINTS, X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX)
    org_xmin, org_xmax = min([pt[0] for pt in wpoints]), max([pt[0] for pt in wpoints])
    org_ymin, org_ymax = min([pt[1] for pt in wpoints]), max([pt[1] for pt in wpoints])
    org_zmin, org_zmax = min([pt[2] for pt in wpoints]), max([pt[2] for pt in wpoints])
    wps_boundbox_np = create_bound_box_np(BOUNDBOX_NPOINTS, org_xmin, org_xmax, org_ymin, org_ymax, org_zmin, org_zmax)



    ref_pcd = load_pcd(REFERENCE_PCD_PATH)
    # test_scene_pcd = join_np_to_pcd(ref_pcd, wps_clamped_boundbox_np)
    # test_scene_pcd = join_np_to_pcd(test_scene_pcd, clamped_wpoints)

    test_scene_pcd = join_np_to_pcd(ref_pcd, wps_boundbox_np)
    test_scene_pcd = join_np_to_pcd(test_scene_pcd, wpoints)

    arm_reach_bound_sphere_np = create_sphere_mesh(radius=ARM_REACH_RADIUS, center=ARM_BASE_XYZ)

    plot_scene_pcd_with_mesh_sphere(test_scene_pcd, arm_reach_bound_sphere_np, test_scene_pcd_dir, "test_scene_with_bounds.pcd")


    pdb.set_trace()
    write_test_summary(config_dir, sampled_pairs)
    write_clamped_summary(config_dir, clamped_records)
    save_pointcloud_txt(config_dir, wpoints, wp_names)
    save_pointcloud_txt_ja(config_dir, wpoints, wp_names)
    save_pointcloud_pcd(config_dir, clamped_wpoints, "waypoints_pointcloud.pcd")
    # Save reach boundary corners as a PCD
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
    save_pointcloud_pcd(config_dir, reach_corners, "reach_bounds.pcd")
    save_scatter_plot(config_dir, clamped_wpoints, wp_names)

    init_pose_dict = waypoint_to_dict(INIT_POSE_XYZ)
    init_joint_dict = joint_angles_to_dict(JOINTANGLES_INIT)

    # 4. For each sampled pair, create directory + JSON/YAML config
    for idx, pair in enumerate(sampled_pairs, start=1):
        test_name = "test_%03d" % idx
        test_dir = os.path.join(session_dir, test_name)
        ensure_dir(test_dir)

        config_path = os.path.join(test_dir, "%s_config.json" % test_name)
        config_yaml_path = os.path.join(test_dir, "%s_config.yaml" % test_name)

        wp1_name, wp2_name = pair
        wp1_raw = WAYPOINTS_BY_NAME[wp1_name]
        wp2_raw = WAYPOINTS_BY_NAME[wp2_name]
        safe_wp1 = clamp_point(wp1_raw)
        safe_wp2 = clamp_point(wp2_raw)
        if safe_wp1 != wp1_raw:
            print("Waypoint %s clamped from %s to %s for %s" % (wp1_name, wp1_raw, safe_wp1, test_name))
        if safe_wp2 != wp2_raw:
            print("Waypoint %s clamped from %s to %s for %s" % (wp2_name, wp2_raw, safe_wp2, test_name))

        pose_waypoints = [
            waypoint_to_dict(safe_wp1),
            waypoint_to_dict(safe_wp2)
        ]

        joint_waypoints = []
        for wp_name, pose_wp in ((wp1_name, safe_wp1), (wp2_name, safe_wp2)):
            angles = JOINTANGLES_BY_NAME[wp_name]
            joint_waypoints.append({
                "name": wp_name,
                "joint_angles": joint_angles_to_dict(angles),
                "joint_angles_list": [float(v) for v in angles],
                "pose": waypoint_to_dict(pose_wp)
            })

        config_data = {
            "test_name": test_name,
            "joint_names": jointangle_labels,
            "init_joint_angles": init_joint_dict,
            "waypoints": joint_waypoints,
            "joint_waypoints": joint_waypoints,
            "cartesian_waypoints": pose_waypoints,
            "init_pose": init_pose_dict,
            "waypoint_loop": WAYPOINT_LOOP,
            "testrun_loop": TESTRUN_LOOP
        }

        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2, sort_keys=True)

        with open(config_yaml_path, "w") as f:
            yaml.safe_dump(config_data, f, default_flow_style=False)

        print("Created %s and %s" % (config_path, config_yaml_path))

    print("Done. Generated %d test configurations." % NUM_TESTS)


if __name__ == "__main__":
    main()
