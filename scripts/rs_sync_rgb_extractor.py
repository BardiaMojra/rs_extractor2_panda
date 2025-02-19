#!/usr/bin/env python

import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image as msg_Image
from baxter_core_msgs.msg import DigitalIOState
# import sys
import os
import numpy as np
from datetime import datetime
from PIL import Image
import argparse



## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
# sav_dir = "test01"
frametype = "rgb"
# sav_pardir = "/home/smerx/bagfiles/out/"
topic = "/camera/color/image_raw"
script_name = os.path.basename(__file__)


class rs_rgb_Listener:
  def __init__(self, topic, sav_path):
    self.topic = topic
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub_dio = rospy.Subscriber(self.topic, msg_Image, self.ImgRGBCallback)
    self.sub_rgb = rospy.Subscriber(topic, DigitalIOState, self.dio_callback)
    self.dio_state = 0
    self.dio_prev_state = 0
    self.cntr_keyframe = 0
    # end of __init__

  def dio_callback(self, dio_msg):
    self.dio_prev_state = self.dio_state
    self.dio_state = dio_msg.dio_state
    # end of dio callback

  def ImgRGBCallback(self, data):
    try:
      if self.dio_state == 1 and self.dio_prev_state == 0: # dio pushed rising edge
        self.cntr_keyframe += 1


        rospy.loginfo("%s:ImgRGBCallback>> dio_state: %s" % (script_name, str(self.dio_state)))
        rospy.loginfo("%s:ImgRGBCallback>> dio_prev_state: %s" % (script_name, str(self.dio_prev_state)))
        rospy.loginfo("%s:ImgRGBCallback>> cntr_keyframe: %s" % (script_name, str(self.cntr_keyframe)))

        timeold = datetime.now()

        cv_img = self.bridge.imgmsg_to_cv2(data, data.encoding)

        rospy.loginfo("info_05>> cv_img.header [seq:sec:nsec]: %s : %s : %s - rostime: %s", \
          str(data.header.seq), str(data.header.stamp.secs),str(data.header.stamp.nsecs), str(rospy.Time.now()))
        stamp = str(rospy.Time.now()).zfill(20)
        stamp = str(self.cntr_keyframe).zfill(3) + \
                "_seq-"+str(data.header.seq)+"_sec-"+str(data.header.stamp.secs)+ \
                "_nsec-"+str(data.header.stamp.nsecs)+ \
                "_rostime-"+stamp
        rospy.loginfo("info_06>> stamp: %s", stamp)
        fname = os.path.join(self.sav_path, "%s_%s" % (frametype, stamp))
        rospy.loginfo("info_07>> fname: %s", fname)
        img = Image.fromarray(cv_img)
        if sav_to_file_en:
          img.save(fname+".png")
          # np.savetxt(fname, rgb, delimiter=',', fmt='%s')
        proctime = datetime.now() - timeold
        rospy.loginfo("process time: %s" %  str( proctime ))

      else:
        pass # skip frames





    except CvBridgeError as e:
      rospy.loginfo("err_01>> %s", e)

    return
# end of class rsListener

def main():
  epilog = """ Extracts RGB image from a ROS topic and saves it """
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
  rospy.loginfo("rs_rgb_extractor.py:info_01>> use_time_for_extraction_dir: %s" % str(use_stamp_for_extraction_dir))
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

  rospy.init_node("rgb_img_processor", anonymous=True)
  listener = rs_rgb_Listener(topic, sav_path)
  rospy.spin()

  # end of main()

if __name__ == "__main__":
  main()
# EOF
