#!/usr/bin/env python

import rospy
import argparse
import os
from datetime import datetime
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from cv_bridge import CvBridge, CvBridgeError


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
frametype = "jst"
topic_jst = "/joint_states"
topic_trigger = "/panda/trigger"  # publish std_msgs/Bool True to capture a keyframe
script_name = os.path.basename(__file__)

class panda_jst_trigger_Listener:
  def __init__(self, sav_path):
    self.topic_jst = topic_jst
    self.topic_trigger = topic_trigger
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub_jst = rospy.Subscriber(self.topic_jst, JointState, self.jst_callback)
    self.sub_trigger = rospy.Subscriber(self.topic_trigger, Bool, self.trigger_callback)
    self.trigger_state = False
    self.trigger_prev_state = False
    self.cntr_keyframe = 0
    # end of __init__

  def trigger_callback(self, msg):
    self.trigger_state = msg.data
    if not self.trigger_state:
      self.trigger_prev_state = self.trigger_state
    # end of trigger_callback

  def jst_callback(self, jst_msg):
    try:
      if self.trigger_state and not self.trigger_prev_state:  # rising edge
        self.cntr_keyframe += 1
        self.trigger_prev_state = self.trigger_state
        timeold = datetime.now()
        stamp = str(self.cntr_keyframe).zfill(3) + \
                "_seq-"+str(jst_msg.header.seq)+ \
                "_sec-"+str(jst_msg.header.stamp.secs)+ \
                "_nsec-"+str(jst_msg.header.stamp.nsecs)
        fname = os.path.join(self.sav_path, "%s_%s.txt" % (frametype, stamp))
        with open(fname, "w") as f:
          f.write(str(jst_msg))
        proctime = datetime.now() - timeold
        rospy.loginfo("[process time: %s]fname: %s" % (proctime, fname))
      else:
        pass
    except CvBridgeError as e:
      rospy.loginfo("%s:CVBridge-err01>> %s" % (script_name, e))
    return


def main():
  epilog = """ Extracts Panda joint states on trigger and saves to file. """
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

  rospy.init_node("panda_jst_trigger_extractor_node", anonymous=True)

  listener = panda_jst_trigger_Listener(sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
