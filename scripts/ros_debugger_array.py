#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# rosrun <your_package> debug_pub.py
#
# topics:
# rostopic echo /debug/pos_xyz
# rostopic echo /debug/quat_xyzw
# rostopic echo /debug/rpy
#
#
# rqt_plot \
#   /debug/pos_xyz/data[0] /debug/pos_xyz/data[1] /debug/pos_xyz/data[2] \
#   /debug/rpy/data[0] /debug/rpy/data[1] /debug/rpy/data[2]
#
# rqt_plot /debug/quat_xyzw/data[0] /debug/quat_xyzw/data[1] /debug/quat_xyzw/data[2] /debug/quat_xyzw/data[3]


import math
import rospy
from std_msgs.msg import Float64MultiArray, MultiArrayDimension

def make_layout(label, size):
    """
    Creates a 1D MultiArray layout for rqt/debug readability.
    """
    dim = MultiArrayDimension()
    dim.label = label
    dim.size = size
    dim.stride = size
    return [dim]

def euler_to_quat(roll, pitch, yaw):
    """
    Convert RPY (rad) -> quaternion [x,y,z,w]
    ROS convention: quaternion is (x,y,z,w).
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return [qx, qy, qz, qw]

class DebugArraysPublisher(object):
    def __init__(self):
        self.pub_pos  = rospy.Publisher('/debug/pos_xyz',    Float64MultiArray, queue_size=10)
        self.pub_quat = rospy.Publisher('/debug/quat_xyzw',  Float64MultiArray, queue_size=10)
        self.pub_rpy  = rospy.Publisher('/debug/rpy',        Float64MultiArray, queue_size=10)

        self.rate_hz = rospy.get_param('~rate_hz', 50.0)
        self.rate = rospy.Rate(self.rate_hz)
        self.t0 = rospy.Time.now()

        # Pre-build layouts once
        self.layout_pos  = make_layout("xyz", 3)
        self.layout_quat = make_layout("xyzw", 4)
        self.layout_rpy  = make_layout("rpy", 3)

    def compute_debug(self):
        """
        Replace this with your real values.
        Return:
          pos_xyz: [x,y,z]
          quat_xyzw: [qx,qy,qz,qw]
          rpy: [roll,pitch,yaw]
        """
        t = (rospy.Time.now() - self.t0).to_sec()

        # Example motion
        x = 0.5 * t
        y = 0.2 * math.sin(t)
        z = 0.1

        roll  = 0.1 * math.sin(t)
        pitch = 0.2 * math.sin(0.5 * t)
        yaw   = 0.3 * t

        quat = euler_to_quat(roll, pitch, yaw)

        return [x, y, z], quat, [roll, pitch, yaw]

    def pub_array(self, pub, layout, data_list):
        msg = Float64MultiArray()
        msg.layout.dim = layout
        msg.layout.data_offset = 0
        msg.data = [float(v) for v in data_list]
        pub.publish(msg)

    def spin(self):
        while not rospy.is_shutdown():
            pos_xyz, quat_xyzw, rpy = self.compute_debug()

            self.pub_array(self.pub_pos,  self.layout_pos,  pos_xyz)
            self.pub_array(self.pub_quat, self.layout_quat, quat_xyzw)
            self.pub_array(self.pub_rpy,  self.layout_rpy,  rpy)

            self.rate.sleep()

def main():
    rospy.init_node('debug_arrays_publisher', anonymous=False)
    node = DebugArraysPublisher()
    rospy.loginfo("Publishing /debug/pos_xyz, /debug/quat_xyzw, /debug/rpy as Float64MultiArray")
    node.spin()

if __name__ == '__main__':
    main()
