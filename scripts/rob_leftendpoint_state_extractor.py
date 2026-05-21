#!/usr/bin/env python

import rospy
import argparse
import os
from datetime import datetime
import tf
from cv_bridge import CvBridge, CvBridgeError

## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "ee_pose"
ee_frame = "panda_EE"
base_frame = "panda_link0"
script_name = os.path.basename(__file__)

class panda_ee_Listener:
  def __init__(self, sav_path):
    self.sav_path = sav_path
    self.tf_listener = tf.TransformListener()
    self.timer = rospy.Timer(rospy.Duration(0.1), self.poll_ee)

  def poll_ee(self, event):
    try:
      now = rospy.Time(0)
      self.tf_listener.waitForTransform(base_frame, ee_frame, now, rospy.Duration(0.5))
      (trans, rot) = self.tf_listener.lookupTransform(base_frame, ee_frame, now)
      stamp = "sec-" + str(rospy.Time.now().secs) + \
              "_nsec-" + str(rospy.Time.now().nsecs)
      fname = os.path.join(self.sav_path, "%s_%s.txt" % (frametype, stamp))
      with open(fname, "w") as f:
        f.write("translation: %s\nrotation: %s\n" % (str(trans), str(rot)))
    except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
      rospy.logwarn_throttle(5.0, "%s:TF-err>> %s" % (script_name, e))


def main():
  epilog = """ Extracts Panda EE pose via TF and saves to file at 10 Hz. """
  arg_fmt = argparse.RawDescriptionHelpFormatter
  parser = argparse.ArgumentParser(formatter_class=arg_fmt,
                                   description=main.__doc__,
                                   epilog=epilog)
  required = parser.add_argument_group('required arguments')
  required.add_argument('-sp', '--sav_path', dest='sav_path', required=True,
                        help='the directory to save frames to')
  args = parser.parse_args(rospy.myargv()[1:])

  if use_stamp_for_extraction_dir:
    now = datetime.now()
    dttag = now.strftime("_%Y-%m-%d_%H-%M")
    sav_dir = args.sav_path + dttag
  else:
    sav_dir = args.sav_path

  sav_path = os.path.join(sav_dir, frametype)
  if not os.path.exists(sav_path):
    os.makedirs(sav_path)
    rospy.loginfo("info>> make dir: %s" % sav_path)

  rospy.init_node("panda_ee_extractor_node", anonymous=True)
  listener = panda_ee_Listener(sav_path)
  rospy.spin()


if __name__ == "__main__":
  main()
# EOF
