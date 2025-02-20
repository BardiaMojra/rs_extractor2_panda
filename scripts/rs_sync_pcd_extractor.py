#!/usr/bin/env python

import rospy
from sensor_msgs.msg import PointCloud2
from baxter_core_msgs.msg import DigitalIOState
from cv_bridge import CvBridge, CvBridgeError
import pypcd
import argparse
import os
from datetime import datetime


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "pcd"
topic_pcd = "/camera/depth/color/points"
topic_dio = "/robot/digital_io/left_button_show/state"
script_name = os.path.basename(__file__)

class rs_pcd_dio_Listener:
  def __init__(self, sav_path):
    self.topic_dio = topic_dio
    self.topic_pcd = topic_pcd
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub_pcd = rospy.Subscriber(self.topic_pcd, PointCloud2, self.pc2callback)
    self.sub_dio = rospy.Subscriber(self.topic_dio, DigitalIOState, self.dio_callback)
    self.dio_state = 0
    self.dio_prev_state = 0
    self.cntr_keyframe = 0
    # end of __init__

  def dio_callback(self, dio_msg):
    self.dio_state = dio_msg.state
    if self.dio_state == 0:
      self.dio_prev_state = self.dio_state
    # rospy.loginfo("dio_callback-try>> dio_state: %s" % str(dio_msg.state))
    # rospy.loginfo("dio_callback-try>> dio_prev_state: %s" % str(self.dio_prev_state))
    # end of dio_callback

  def pc2callback(self, pc_msg):
    try:
      if self.dio_state == 1 and self.dio_prev_state == 0: # dio pushed rising edge
        self.cntr_keyframe += 1
        self.dio_prev_state = self.dio_state

        timeold = datetime.now()
        pcd = pypcd.PointCloud.from_msg(pc_msg)

        stamp = str(self.cntr_keyframe).zfill(3) + \
                "_seq-"+str(pc_msg.header.seq)+ \
                "_sec-"+str(pc_msg.header.stamp.secs)+ \
                "_nsec-"+str(pc_msg.header.stamp.nsecs)
        fname = os.path.join(self.sav_path, "%s_%s.pcd" % (frametype, stamp))
        # rospy.loginfo("%s:pc2callback-try>> fname: %s" % (script_name, fname))
        pcd.save_pcd(fname, compression='binary_compressed')
        proctime = datetime.now() - timeold
        rospy.loginfo("[process time: %s]fname: %s" % (proctime, fname))
      else:
        pass # skip frames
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
  required.add_argument('-sp', '--sav_path', dest='filename', required=True,
                        help='the file name to record to')
  parser.add_argument('-r', '--record-rate', type=int, default=100, metavar='RECORDRATE',
                      help='rate at which to record (default: 100)'    )
  args = parser.parse_args(rospy.myargv()[1:])

  ## init dirs
  rospy.loginfo("rs_ply_extractor.py:info_01>> use_time_for_extraction_dir: %s" % str(use_stamp_for_extraction_dir))
  if use_stamp_for_extraction_dir:
    now = datetime.now()
    dttag = now.strftime("_%Y-%m-%d_%H-%M")
    sav_dir = args.filename + dttag
  else:
    sav_dir = args.filename

  sav_path = os.path.join(sav_dir,frametype)

  if not os.path.exists(sav_path):
    os.makedirs(sav_path)
    rospy.loginfo("info_02>> make dir: %s" % sav_path)

  rospy.init_node("rs_ply_extractor_node", anonymous=True)

  listener = rs_pcd_dio_Listener(sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
