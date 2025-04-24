#!/usr/bin/env python

# run in .rosply_ext venv
# from ros_ws/
# source .rosply_ext/bin/activate

import rospy
# import rosbag

import numpy as np
import ros_numpy
# import open3d as o3d
import argparse
import os
from datetime import datetime
import pandas as pd
# import pdb.pdb.set_trace as st
# from std_msgs.msg import String
from sensor_msgs.msg import JointState

# from plyfile import PlyData, PlyElement
# import numpy as np


# remove
# from sensor_msgs.msg import PointCloud2
from cv_bridge import CvBridge, CvBridgeError


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
topic = "/robot/joint_states"
# sav_dir = "test01"
frametype = "jointstate"
# sav_pardir = "/home/smerx/bagfiles/out/"
#script_path = __file__
script_name = os.path.basename(__file__)

class baxter_jointstate_Listener:
  def __init__(self, topic, sav_path):
    self.topic = topic
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub = rospy.Subscriber(topic, JointState, self.jointstate_callback)

  def jointstate_callback(self, jointstate_msg):
    try:
      # timeold = datetime.now()

      # rospy.loginfo("%s:pc2callback-try>> successful" % script_name)
      # rospy.loginfo("%s:pc2callback-try>> JointState: %s" % (script_name, str(jointstate_msg)))

      # rospy.loginfo("%s:pc2callback-try>> ros time: %s" % (script_name, str(rospy.Time.now())))
      stamp = str(rospy.Time.now()).zfill(20)
      # state = str(jointstate_msg.state).zfill(3)
      stamp = "seq-"+str(jointstate_msg.header.seq)+ \
              "_sec-"+str(jointstate_msg.header.stamp.secs)+ \
              "_nsec-"+str(jointstate_msg.header.stamp.nsecs)+ \
              "_rostime-"+stamp

      fname = os.path.join(self.sav_path, "%s_%s.txt" % (frametype, stamp))
      # rospy.loginfo("%s:pc2callback-try>> fname: %s" % (script_name, fname))

      with open(fname, "w") as file:
        file.write(str(jointstate_msg))
        # file.write("header: " + str(jointstate_msg.header) + "\n")
        # file.write("name: " + str(jointstate_msg.name) + "\n")
        # file.write("position: " + str(jointstate_msg.position) + "\n")
        # file.write("velocity: " + str(jointstate_msg.velocity) + "\n")
        # file.write("effort: " + str(jointstate_msg.effort) + "\n")
        file.close()

      # proctime = datetime.now() - timeold
      # rospy.loginfo("process time: %s" %  str( proctime ))
    except CvBridgeError as e:
      rospy.loginfo("%s:CVBridge-err01>> %s" % ( script_name, e))
    return




def main():
  epilog = """ Extracts PLY frames from ROS topic and saves it to file. """
  arg_fmt = argparse.RawDescriptionHelpFormatter
  parser = argparse.ArgumentParser(formatter_class=arg_fmt,
                                   description=main.__doc__,
                                   epilog=epilog)
  required = parser.add_argument_group('required arguments')
  required.add_argument('-sp', '--sav_path', dest='sav_path', required=True,
                        help='the file name to record to')
  parser.add_argument('-r', '--record-rate', type=int, default=100, metavar='RECORDRATE',
                      help='rate at which to record (default: 100)'    )
  args = parser.parse_args(rospy.myargv()[1:])

  ## init dirs
  # rospy.loginfo("rs_ply_extractor.py:info_01>> use_time_for_extraction_dir: %s" % str(use_stamp_for_extraction_dir))
  if use_stamp_for_extraction_dir:
    now = datetime.now()
    dttag = now.strftime("_%Y-%m-%d_%H-%M")
    sav_dir = args.sav_path + dttag
  else:
    sav_dir = args.sav_path

  sav_path = os.path.join(sav_dir,frametype)

  if not os.path.exists(sav_path):
    os.makedirs(sav_path)
    rospy.loginfo("info_02>> make dir: %s" % sav_path)

  rospy.init_node("baxter_digio_extractor_node", anonymous=True)

  listener = baxter_jointstate_Listener(topic, sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
