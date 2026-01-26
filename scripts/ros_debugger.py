#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# rosrun <your_package> debug_pub.py
#
# topics:
# /debug/error/data
# /debug/cmd/data
# /debug/meas/data
#
# rqt_plot /debug/error/data /debug/cmd/data /debug/meas/data


import rospy
from std_msgs.msg import Float64

class DebugPublisher(object):
    def __init__(self):
        # Namespace is optional; use "~" (private) params if desired.
        self.pub_err   = rospy.Publisher('/debug/error', Float64, queue_size=10)
        self.pub_cmd   = rospy.Publisher('/debug/cmd',   Float64, queue_size=10)
        self.pub_meas  = rospy.Publisher('/debug/meas',  Float64, queue_size=10)

        self.rate_hz = rospy.get_param('~rate_hz', 50.0)
        self.rate = rospy.Rate(self.rate_hz)

        # Example internal state
        self.t0 = rospy.Time.now()

    def compute_some_values(self):
        """
        Replace this with your real variables.
        Return scalars (float) you want to plot.
        """
        t = (rospy.Time.now() - self.t0).to_sec()

        # Example: pretend control loop variables
        meas = 1.0 + 0.5 * rospy.get_time() % 1.0
        cmd  = 1.2
        err  = cmd - meas

        return err, cmd, meas

    def spin(self):
        while not rospy.is_shutdown():
            err, cmd, meas = self.compute_some_values()

            # Publish
            self.pub_err.publish(Float64(err))
            self.pub_cmd.publish(Float64(cmd))
            self.pub_meas.publish(Float64(meas))

            self.rate.sleep()

def main():
    rospy.init_node('debug_publisher', anonymous=False)
    node = DebugPublisher()
    rospy.loginfo("debug_publisher running; publishing /debug/error, /debug/cmd, /debug/meas")
    node.spin()

if __name__ == '__main__':
    main()
