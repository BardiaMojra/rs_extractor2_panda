#!/usr/bin/env python

import rospy
import argparse
import os
from datetime import datetime
import tf
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool
from cv_bridge import CvBridge, CvBridgeError


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "lee"
topic_trigger = "/panda/trigger"  # publish std_msgs/Bool True to capture a keyframe
ee_frame = "panda_EE"
base_frame = "panda_link0"
script_name = os.path.basename(__file__)

class panda_ee_trigger_Listener:
  def __init__(self, sav_path):
    self.topic_trigger = topic_trigger
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.tf_listener = tf.TransformListener()
    self.sub_trigger = rospy.Subscriber(self.topic_trigger, Bool, self.trigger_callback)
    self.trigger_state = False
    self.trigger_prev_state = False
    self.cntr_keyframe = 0
    # end of __init__

  def trigger_callback(self, msg):
    self.trigger_state = msg.data
    if not self.trigger_state:
      self.trigger_prev_state = self.trigger_state
      return
    if self.trigger_state and not self.trigger_prev_state:  # rising edge
      self.cntr_keyframe += 1
      self.trigger_prev_state = self.trigger_state
      timeold = datetime.now()
      try:
        now = rospy.Time(0)
        self.tf_listener.waitForTransform(base_frame, ee_frame, now, rospy.Duration(1.0))
        (trans, rot) = self.tf_listener.lookupTransform(base_frame, ee_frame, now)
        stamp_str = str(self.cntr_keyframe).zfill(3) + \
                    "_sec-" + str(rospy.Time.now().secs) + \
                    "_nsec-" + str(rospy.Time.now().nsecs)
        fname = os.path.join(self.sav_path, "%s_%s.txt" % (frametype, stamp_str))
        with open(fname, "w") as f:
          f.write("translation: %s\nrotation: %s\n" % (str(trans), str(rot)))
        proctime = datetime.now() - timeold
        rospy.loginfo("[process time: %s]fname: %s" % (proctime, fname))
      except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException) as e:
        rospy.logwarn("%s:TF-err>> %s" % (script_name, e))
    # end of trigger_callback


def main():
  epilog = """ Extracts Panda EE pose (via TF) on trigger and saves to file. """
  arg_fmt = argparse.RawDescriptionHelpFormatter
  parser = argparse.ArgumentParser(formatter_class=arg_fmt,
                                   description=main.__doc__,
                                   epilog=epilog)
  required = parser.add_argument_group('required arguments')
  required.add_argument('-sp', '--sav_path', dest='sav_path', required=True,
                        help='the file name to record to')
  parser.add_argument('-r', '--record-rate', type=int, default=100, metavar='RECORDRATE',
                      help='rate at which to record (default: 100)')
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
    rospy.loginfo("info_02>> make dir: %s" % sav_path)

  rospy.init_node("panda_ee_trigger_extractor_node", anonymous=True)

  listener = panda_ee_trigger_Listener(sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
