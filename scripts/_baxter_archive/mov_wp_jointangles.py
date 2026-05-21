#!/usr/bin/env python

import sys
import argparse
import rospy
import baxter_interface
from baxter_interface import CHECK_VERSION



S0_DEFAULT = 0.0
S1_DEFAULT = -0.55
E0_DEFAULT = 0.0
E1_DEFAULT = 0.75
W0_DEFAULT = 0.0
W1_DEFAULT = 1.26
W2_DEFAULT = 0.0




# Reference for Baxter's Left Arm Joint Limits (Radians)
JOINT_LIMITS = {
    'left_s0': [-1.701, 1.701], 'left_s1': [-2.147, 1.047],
    'left_e0': [-3.054, 3.054], 'left_e1': [-0.050, 2.618],
    'left_w0': [-3.059, 3.059], 'left_w1': [-1.570, 2.094], 'left_w2': [-3.059, 3.059]
}

def move_baxter_named(target_dict):
    """
    Moves Baxter's left arm using a dictionary of joint names and angles.
    """
    rospy.init_node('baxter_named_joint_setter', anonymous=False)

    # 1. Check and Enable Robot
    rs = baxter_interface.RobotEnable(CHECK_VERSION)
    if not rs.state().enabled:
        rospy.loginfo("Enabling robot...")
        rs.enable()

    # 2. Initialize Limb
    limb = baxter_interface.Limb('left')

    # 3. Validate Limits before commanding movement
    for joint, angle in target_dict.items():
        low, high = JOINT_LIMITS[joint]
        if not (low <= angle <= high):
            rospy.logerr("ABORT: Joint %s value %f is outside limits [%f, %f]",
                         joint, angle, low, high)
            return

    rospy.loginfo("Moving to requested configuration...")
    # 4. Execute Movement (Blocking call)
    limb.move_to_joint_positions(target_dict)

    rospy.loginfo("Movement complete. Holding position. Node exiting...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Control Baxter joints by name. python baxter_joints.py --s0 0.5 --s1 -0.2 --w1 1.0")

    # Define individual arguments for each joint
    # Default values are set to a neutral 'ready' pose
    parser.add_argument('--s0', type=float, default=S0_DEFAULT,  help='Shoulder Roll (s0)')
    parser.add_argument('--s1', type=float, default=S1_DEFAULT, help='Shoulder Pitch (s1)')
    parser.add_argument('--e0', type=float, default=E0_DEFAULT,  help='Elbow Roll (e0)')
    parser.add_argument('--e1', type=float, default=E1_DEFAULT, help='Elbow Pitch (e1)')
    parser.add_argument('--w0', type=float, default=W0_DEFAULT,  help='Wrist Roll (w0)')
    parser.add_argument('--w1', type=float, default=W1_DEFAULT, help='Wrist Pitch (w1)')
    parser.add_argument('--w2', type=float, default=W2_DEFAULT,  help='Wrist Twist (w2)')

    args = parser.parse_args()

    # Map the CLI arguments to the exact string names Baxter expects
    command_dict = {
        'left_s0': args.s0,
        'left_s1': args.s1,
        'left_e0': args.e0,
        'left_e1': args.e1,
        'left_w0': args.w0,
        'left_w1': args.w1,
        'left_w2': args.w2
    }

    try:
        move_baxter_named(command_dict)
    except rospy.ROSInterruptException:
        pass
