#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
import threading

class PointCloudPoller:
    def __init__(self, topic_name="/point_cloud_topic"):
        self.topic_name = topic_name
        self.latest_msg = None
        self.lock = threading.Lock()

        rospy.Subscriber(self.topic_name, PointCloud2, self._callback)
        rospy.loginfo("Subscribed to point cloud topic: %s" % self.topic_name)

    def _callback(self, msg):
        with self.lock:
            self.latest_msg = msg
            rospy.logdebug("PointCloud2 message received.")

    def poll_pointcloud(self):
        with self.lock:
            if self.latest_msg is None:
                rospy.logwarn("No PointCloud2 message received yet.")
                return None

            # Convert to list of points (x, y, z) - ignore other fields for simplicity
            cloud_points = list(pc2.read_points(self.latest_msg, field_names=("x", "y", "z"), skip_nans=True))
            rospy.loginfo("Returning %d points from PointCloud2." % len(cloud_points))
            return cloud_points


def main():
    rospy.init_node("pointcloud_poller_node")
    poller = PointCloudPoller("/point_cloud_topic")

    rospy.loginfo("Waiting for PointCloud2 messages...")
    rospy.sleep(2.0)  # Give some time to start receiving

    # Example polling usage
    rate = rospy.Rate(1)  # 1 Hz
    while not rospy.is_shutdown():
        points = poller.poll_pointcloud()
        if points:
            rospy.loginfo("First point: %s" % str(points[0]))
        rate.sleep()


if __name__ == "__main__":
    main()
