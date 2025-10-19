#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
mov_ee_wps.py
Move Baxter end-effector along a list of waypoints passed as a JSON string or file.
Python 2.7 compatible.
"""

import sys
import json
import rospy
import numpy as np
import baxter_interface
from baxter_interface import Limb
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from std_msgs.msg import Header
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
import struct

# ----------------------------- Robot & default orientation
limb_name = "left"
rot_x, rot_y, rot_z, rot_w = -0.583028843698, 0.407520456862, 0.269104916197, 0.649297303809
speed = 0.3
accuracy = baxter_interface.settings.JOINT_ANGLE_TOLERANCE

# ----------------------------- Waypoint Manipulator
class WaypointManipulator(object):
    def __init__(self, waypoints_input):
        self._limb = Limb(limb_name)
        self._speed = speed
        self._accuracy = accuracy

        # IK service
        self.ik_nodespace = "ExternalTools/%s/PositionKinematicsNode/IKService" % limb_name
        self.iksvc = rospy.ServiceProxy(self.ik_nodespace, SolvePositionIK)
        self.ikreq = SolvePositionIKRequest()

        # Parse waypoints input
        self.waypoints = self.parse_waypoints(waypoints_input)

    def parse_waypoints(self, waypoints_input):
        # Try parsing JSON string
        try:
            wps = json.loads(waypoints_input)
            return np.array(wps)
        except:
            # Otherwise, assume it's a file path
            try:
                wps = np.loadtxt(waypoints_input, delimiter=",")
                return np.array(wps)
            except Exception as e:
                print("ERROR: Cannot parse waypoints input: %s" % e)
                sys.exit(1)

    def exec_wp(self, waypoint):
        hdr = Header(stamp=rospy.Time.now(), frame_id='base')
        pose_stamped = PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(*waypoint),
                orientation=Quaternion(rot_x, rot_y, rot_z, rot_w)
            )
        )
        self.ikreq.pose_stamp = [pose_stamped]

        try:
            rospy.wait_for_service(self.ik_nodespace, 5.0)
            resp = self.iksvc(self.ikreq)
            IK_solValid = resp.isValid
            if not IK_solValid:
                print("INVALID POSE - No valid IK solution")
                return False

            limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
            self._limb.set_joint_position_speed(self._speed)
            self._limb.move_to_joint_positions(limb_joints, timeout=20.0, threshold=self._accuracy)
            return True

        except (rospy.ServiceException, rospy.ROSException) as e:
            print("Service call failed: %s" % e)
            return False

    def exec_all_wps(self):
        for wp in self.waypoints:
            self.exec_wp(wp)

# ----------------------------- Main
def main():
    if len(sys.argv) < 2:
        print("Usage: mov_ee_wps.py '<waypoints_json_or_file>'")
        sys.exit(1)

    waypoints_input = sys.argv[1]

    rospy.init_node("mov_ee_wps_node", anonymous=True)
    manip = WaypointManipulator(waypoints_input)
    manip.exec_all_wps()

if __name__ == "__main__":
    main()
