#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Baxter move end effector to 6D poses using inverse kinematics.
Loads configuration and waypoints from a JSON file.
"""

import os
import sys
import json
import struct
import numpy as np
import rospy
import baxter_interface
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from std_msgs.msg import Header
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest


class WaypointManipulator(object):
    def __init__(self, config_file):
        with open(config_file, 'r') as f:
            cfg = json.load(f)

        # Configuration
        self._arm = cfg.get("limb", "left")
        self._speed = cfg.get("speed", 0.3)
        self._accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE
        self._rot = cfg.get("rotation", {"x": -0.58, "y": 0.40, "z": 0.26, "w": 0.64})
        self._bounds = cfg.get("bounds", {"x_min": 0, "x_max": 1, "y_min": 0, "y_max": 1, "z_min": 0, "z_max": 1})
        self._loop_lim = cfg.get("loop_lim", 1)
        self._waypoints = np.array(cfg["waypoints"])

        # Initialize ROS Baxter interfaces
        print("Enabling Baxter robot...")
        self._rs = baxter_interface.RobotEnable()
        self._init_state = self._rs.state().enabled
        self._rs.enable()

        self._limb = baxter_interface.Limb(self._arm)

        # IK setup
        self._ik_ns = "ExternalTools/" + self._arm + "/PositionKinematicsNode/IKService"
        self._iksvc = rospy.ServiceProxy(self._ik_ns, SolvePositionIK)
        self._ikreq = SolvePositionIKRequest()

        # Prepare waypoint array with rotations
        xyzw = np.tile([self._rot["x"], self._rot["y"], self._rot["z"], self._rot["w"]], (self._waypoints.shape[0], 1))
        self._waypoints = np.hstack((self._waypoints, xyzw))

        # Repeat for loop_lim
        if self._loop_lim > 1:
            self._waypoints = np.tile(self._waypoints, (self._loop_lim, 1))

    def exec_wp(self, waypoint):
        hdr = Header(stamp=rospy.Time.now(), frame_id='base')
        pose = PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(x=waypoint[0], y=waypoint[1], z=waypoint[2]),
                orientation=Quaternion(x=waypoint[3], y=waypoint[4], z=waypoint[5], w=waypoint[6]),
            ),
        )

        self._ikreq.pose_stamp = [pose]

        try:
            rospy.wait_for_service(self._ik_ns, 5.0)
            resp = self._iksvc(self._ikreq)
        except (rospy.ServiceException, rospy.ROSException) as e:
            rospy.logerr("Service call failed: %s" % e)
            return

        if len(resp.joints) == 0 or not resp.isValid[0]:
            print("Invalid IK solution for pose:", waypoint[:3])
            return

        joint_angles = dict(zip(resp.joints[0].name, resp.joints[0].position))
        self._limb.set_joint_position_speed(self._speed)
        self._limb.move_to_joint_positions(joint_angles, timeout=20.0, threshold=self._accuracy)
        print("Moved to:", waypoint[:3])

    def exec_all(self):
        for wp in self._waypoints:
            if rospy.is_shutdown():
                break
            self.exec_wp(wp)

    def clean_shutdown(self):
        print("\nExiting...")
        if not self._init_state:
            print("Disabling robot...")
            self._rs.disable()


def main():
    if len(sys.argv) < 2:
        print("Usage: baxter_ee_move_json.py <config.json>")
        sys.exit(1)

    config_file = sys.argv[1]

    rospy.init_node("baxter_ee_auto_mover_json", anonymous=True)
    manip = WaypointManipulator(config_file)

    rospy.sleep(1.0)
    manip.exec_all()
    manip.clean_shutdown()


if __name__ == '__main__':
    main()
