#!/usr/bin/env python

import rospy
import argparse
import os
from datetime import datetime
from baxter_core_msgs.msg import EndpointState
from baxter_core_msgs.msg import DigitalIOState
from cv_bridge import CvBridge, CvBridgeError


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "lee"
topic_lee = "/robot/limb/left/endpoint_state"
topic_dio = "/robot/digital_io/left_button_show/state"
script_name = os.path.basename(__file__)

class baxter_lee_dio_Listener:
  def __init__(self, sav_path):
    self.topic_lee = topic_lee
    self.topic_dio = topic_dio
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub_lee = rospy.Subscriber(topic_lee, EndpointState, self.lee_callback)
    self.sub_dio = rospy.Subscriber(topic_dio, DigitalIOState, self.dio_callback)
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

  def lee_callback(self, jointstate_msg):
    try:
      if self.dio_state == 1 and self.dio_prev_state == 0: # dio pushed rising edge
        self.cntr_keyframe += 1
        self.dio_prev_state = self.dio_state
        timeold = datetime.now()
        stamp = str(self.cntr_keyframe).zfill(3) + \
                "_seq-"+str(jointstate_msg.header.seq)+"_sec-"+str(jointstate_msg.header.stamp.secs)+ \
                "_nsec-"+str(jointstate_msg.header.stamp.nsecs)
        fname = os.path.join(self.sav_path, "%s_%s.txt" % (frametype, stamp))
        with open(fname, "w") as file:
          file.write(str(jointstate_msg))
          file.close()
        proctime = datetime.now() - timeold
        rospy.loginfo("[process time: %s]fname: %s" % (proctime, fname))
      else:
        pass # skip frames
    except CvBridgeError as e:
      rospy.loginfo("%s:CVBridge-err01>> %s" % ( script_name, e))
    return



def main():
  epilog = """ Extracts left ee state from ROS topic and saves it to file. """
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

  listener = baxter_lee_dio_Listener(sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
