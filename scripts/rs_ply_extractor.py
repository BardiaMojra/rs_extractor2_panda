#!/usr/bin/env python

# run in .rosply_ext venv
# from ros_ws/
# source .rosply_ext/bin/activate

import rospy
# import rosbag
from sensor_msgs.msg import PointCloud2
import numpy as np
import ros_numpy
# import open3d as o3d
import argparse
import os
from datetime import datetime
import pandas as pd

# from plyfile import PlyData, PlyElement
# import numpy as np


# remove
# from sensor_msgs.msg import PointCloud2
from cv_bridge import CvBridge, CvBridgeError


## config
sav_to_file_en = True
use_stamp_for_extraction_dir = True
topic = "/camera/depth/color/points"
# sav_dir = "test01"
frametype = "pointcloud2"
# sav_pardir = "/home/smerx/bagfiles/out/"
#script_path = __file__
script_name = os.path.basename(__file__)

class rs_ply_Listener:
  def __init__(self, topic, sav_path):
    self.topic = topic
    self.sav_path = sav_path
    self.bridge = CvBridge()
    self.sub = rospy.Subscriber(topic, PointCloud2, self.pc2callback)

  def df_to_ply(self, df, filename):
      """
      Converts a pandas DataFrame containing RGB XYZ point cloud data to PLY format and saves it to a file.

      Args:
          df (pd.DataFrame): DataFrame with columns 'x', 'y', 'z', 'red', 'green', 'blue'.
          filename (str): Path to save the PLY file.
      """
      num_points = len(df)

      header = """ply
  format ascii 1.0
  element vertex {}
  property float x
  property float y
  property float z
  property uchar red
  property uchar green
  property uchar blue
  end_header
  """.format(num_points)

      with open(filename, 'w') as f:
        f.write(header)
        for _, row in df.iterrows():
          f.write("{} {} {} {} {} {}\n".format(
              row['x'], row['y'], row['z'],
              int(row['red']), int(row['green']), int(row['blue'])
          ))
      f.close()



  def pc2callback(self, pc2_msg):
    try:
      rospy.loginfo("%s:pc2callback-try>> successful" % script_name)


      pc = ros_numpy.numpify(pc2_msg)

      # plyfile
      # vertices = np.core.records.fromarrays(pc.T, names='x, y, z, red, green, blue', formats='f4, f4, f4, u1, u1, u1')
      # vertex_element = PlyElement.describe(vertices, 'vertex')
      # ply_data = PlyData([vertex_element])

      # open3d
      # points = np.array([pc['x'], pc['y'], pc['z']]).T
      # rgb = np.array([pc['r'], pc['g'], pc['b']]).T
      # pcd = o3d.geometry.PointCloud()
      # pcd.points = o3d.utility.Vector3dVector(points)
      # pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)

      # csv
      df = pd.DataFrame(pc, columns=['x', 'y', 'z', 'red', 'green', 'blue'])
      df = df.dropna()
      rospy.loginfo("%s:pc2callback-try>> ros time: %s" % (script_name, str(rospy.Time.now())))
      stamp = str(rospy.Time.now()).zfill(25)
      # stamp = "seq-"+str(pc2_msg.header.seq)+ \
      #         "_sec-"+str(pc2_msg.header.stamp.secs)+ \
      #         "_nsec-"+str(pc2_msg.header.stamp.nsecs)
      # # rospy.loginfo("%s:pc2callback-try>> stamp: %s" % (script_name, stamp))
      fname = os.path.join(self.sav_path, "%s_%s.ply" % (frametype, stamp))
      rospy.loginfo("%s:pc2callback-try>> fname: %s" % (script_name, fname))

      self.df_to_ply(df, fname)
      rospy.loginfo("%s:pc2callback-try>> Saved point cloud to %s" % (script_name,fname))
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

  listener = rs_ply_Listener(topic, sav_path)
  rospy.spin()

  # end of main()


if __name__ == "__main__":
  main()
# EOF
