#!/usr/bin/env python
"""Move Panda to a safe neutral starting pose via MoveIt before a data collection run."""

import sys
import rospy
import moveit_commander
from geometry_msgs.msg import Pose

MOVE_GROUP = "panda_arm"
# Safe neutral pose: arm raised, roughly in front of robot
INIT_JOINT_DEG = [0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0]  # degrees

def main():
    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("panda_init_pos", anonymous=True)

    group = moveit_commander.MoveGroupCommander(MOVE_GROUP)
    group.set_max_velocity_scaling_factor(0.3)
    group.set_max_acceleration_scaling_factor(0.1)

    import math
    joint_goal = [math.radians(d) for d in INIT_JOINT_DEG]
    group.set_joint_value_target(joint_goal)

    rospy.loginfo("Moving Panda to init position...")
    success = group.go(wait=True)
    group.stop()
    group.clear_pose_targets()

    if success:
        rospy.loginfo("Init position reached.")
    else:
        rospy.logwarn("Failed to reach init position.")

    moveit_commander.roscpp_shutdown()

if __name__ == "__main__":
    main()
