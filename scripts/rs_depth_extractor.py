#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image as msg_Image
from cv_bridge import CvBridge, CvBridgeError
import sys
import os
import numpy as np
from datetime import datetime
import numpy as np
from PIL import Image

## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
sav_dir = "test01"
frametype = "depth"
sav_pardir = "/home/smerx/bagfiles/out/"

## init dirs
rospy.loginfo("info_01>> use_time_for_extraction_dir: %s" \
  % str(use_stamp_for_extraction_dir))
if use_stamp_for_extraction_dir:
  now = datetime.now()
  datetime = now.strftime("_%Y-%m-%d_%H-%M")
  sav_dir = sav_dir + datetime

sav_path = os.path.join(sav_pardir,sav_dir,frametype)

if not os.path.exists(sav_path):
  os.makedirs(sav_path)
  rospy.loginfo("info_02>> make dir: %s" % sav_path)


class rs_depth_Listener:
  def __init__(self, topic):
    self.topic = topic
    self.bridge = CvBridge()
    self.sub = rospy.Subscriber(self.topic, msg_Image, self.ImgDepthCallback)

  def ImgDepthCallback(self, data):
    try:
      cv_img = self.bridge.imgmsg_to_cv2(data, data.encoding)
      pix = (data.width/2, data.height/2)
      sys.stdout.write("%s: Depth at center(%d, %d): %f(mm)\n" % \
        (self.topic, pix[0], pix[1], cv_img[pix[1], pix[0]]))
      sys.stdout.flush()
      rospy.loginfo("%s: Depth at center(%d, %d): %f(mm)\n" % \
        (self.topic, pix[0], pix[1], cv_img[pix[1], pix[0]]))
      rospy.loginfo("info_03>> cv_img: %s", str(cv_img))
      rospy.loginfo("info_04>> type(cv_img): %s", str(type(cv_img)))
      depth = np.array(cv_img)
      rospy.loginfo("info_05>> depth: %s", str(depth))
      rospy.loginfo("info_05>> cv_img.header [seq:sec:nsec]: %s : %s : %s", \
        str(data.header.seq), str(data.header.stamp.secs),str(data.header.stamp.nsecs))
      stamp = "seq-"+str(data.header.seq)+"_sec-"+str(data.header.stamp.secs)+ \
        "_nsec-"+str(data.header.stamp.nsecs)
      rospy.loginfo("info_06>> stamp: %s", stamp)
      fname = os.path.join(sav_path, "%s_%s.txt" % (frametype, stamp))
      rospy.loginfo("info_07>> fname: %s", fname)

      # img = Image.fromarray(depth)

      if sav_to_file_en:
        # img.save(fname+".png")
        np.savetxt(fname, depth, delimiter=',')

    except CvBridgeError as e:
      rospy.loginfo("err_01>> %s", e)

    return
# end of class rsListener

if __name__ == "__main__":


  """ RS Depth Image Processor Example

  """
#     epilog = """
# Related examples:
#   joint_position_file_playback.py; joint_trajectory_file_playback.py.
#     """
#     arg_fmt = argparse.RawDescriptionHelpFormatter
#     parser = argparse.ArgumentParser(formatter_class=arg_fmt,
#                                      description=main.__doc__,
#                                      epilog=epilog)
#     required = parser.add_argument_group('required arguments')
#     required.add_argument(
#         '-f', '--file', dest='filename', required=True,
#         help='the file name to record to'
#     )
#     parser.add_argument(
#         '-r', '--record-rate', type=int, default=100, metavar='RECORDRATE',
#         help='rate at which to record (default: 100)'
#     )
#     args = parser.parse_args(rospy.myargv()[1:])






  rospy.init_node("depth_img_processor", anonymous=True)
  topic = "/camera/depth/image_rect_raw"
  listener = rs_depth_Listener(topic)
  rospy.spin()

# EOF
