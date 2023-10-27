#!/usr/bin/env python

# import ros
import rospy
from sensor_msgs.msg import Image as msg_Image
from cv_bridge import CvBridge, CvBridgeError
import sys
import os
import ctypes
import struct
import numpy as np
from roslib import message
import sensor_msgs.point_cloud2 as pc2
# from image import *
# import ros_numpy
import time
from datetime import datetime
import numpy as np



## config
use_unix_time_for_extraction_dir = True
sav_dir = "test01"
sav_pardir = "/home/smerx/bagfiles/out/"

## init dirs
rospy.loginfo("info_01>> use_time_for_extraction_dir: %s" % str(use_unix_time_for_extraction_dir))
if use_unix_time_for_extraction_dir:
  now = datetime.now()
  datetime = now.strftime("_%Y-%m-%d_%H-%M-%S")
  sav_dir = os.path.join(sav_dir,datetime)

sav_path = os.path.join(sav_pardir,sav_dir)

if not os.path.exists(sav_path):
  os.makedirs(sav_path)
  rospy.loginfo("info_02>> make dir: %s" % sav_path)



# from numpy.lib.stride_tricks import as_strided

# name_to_dtypes = {
# 	"rgb8":    (np.uint8,  3),
# 	"rgba8":   (np.uint8,  4),
# 	"rgb16":   (np.uint16, 3),
# 	"rgba16":  (np.uint16, 4),
# 	"bgr8":    (np.uint8,  3),
# 	"bgra8":   (np.uint8,  4),
# 	"bgr16":   (np.uint16, 3),
# 	"bgra16":  (np.uint16, 4),
# 	"mono8":   (np.uint8,  1),
# 	"mono16":  (np.uint16, 1),

#     # for bayer image (based on cv_bridge.cpp)
# 	"bayer_rggb8":	(np.uint8,  1),
# 	"bayer_bggr8":	(np.uint8,  1),
# 	"bayer_gbrg8":	(np.uint8,  1),
# 	"bayer_grbg8":	(np.uint8,  1),
# 	"bayer_rggb16":	(np.uint16, 1),
# 	"bayer_bggr16":	(np.uint16, 1),
# 	"bayer_gbrg16":	(np.uint16, 1),
# 	"bayer_grbg16":	(np.uint16, 1),

#     # OpenCV CvMat types
# 	"8UC1":    (np.uint8,   1),
# 	"8UC2":    (np.uint8,   2),
# 	"8UC3":    (np.uint8,   3),
# 	"8UC4":    (np.uint8,   4),
# 	"8SC1":    (np.int8,    1),
# 	"8SC2":    (np.int8,    2),
# 	"8SC3":    (np.int8,    3),
# 	"8SC4":    (np.int8,    4),
# 	"16UC1":   (np.uint16,   1),
# 	"16UC2":   (np.uint16,   2),
# 	"16UC3":   (np.uint16,   3),
# 	"16UC4":   (np.uint16,   4),
# 	"16SC1":   (np.int16,  1),
# 	"16SC2":   (np.int16,  2),
# 	"16SC3":   (np.int16,  3),
# 	"16SC4":   (np.int16,  4),
# 	"32SC1":   (np.int32,   1),
# 	"32SC2":   (np.int32,   2),
# 	"32SC3":   (np.int32,   3),
# 	"32SC4":   (np.int32,   4),
# 	"32FC1":   (np.float32, 1),
# 	"32FC2":   (np.float32, 2),
# 	"32FC3":   (np.float32, 3),
# 	"32FC4":   (np.float32, 4),
# 	"64FC1":   (np.float64, 1),
# 	"64FC2":   (np.float64, 2),
# 	"64FC3":   (np.float64, 3),
# 	"64FC4":   (np.float64, 4)
# }

# # @converts_to_numpy(msg_Image)
# def image_to_numpy(msg):
# 	if not msg.encoding in name_to_dtypes:
# 		raise TypeError('Unrecognized encoding {}'.format(msg.encoding))

# 	dtype_class, channels = name_to_dtypes[msg.encoding]
# 	dtype = np.dtype(dtype_class)
# 	dtype = dtype.newbyteorder('>' if msg.is_bigendian else '<')
# 	shape = (msg.height, msg.width, channels)

# 	data = np.fromstring(msg.data, dtype=dtype).reshape(shape)
# 	data.strides = (
# 		msg.step,
# 		dtype.itemsize * channels,
# 		dtype.itemsize
# 	)

# 	if channels == 1:
# 		data = data[...,0]
# 	return data


# # @converts_from_numpy(msg_Image)
# def numpy_to_image(arr, encoding):
# 	if not encoding in name_to_dtypes:
# 		raise TypeError('Unrecognized encoding {}'.format(encoding))

# 	im = msg_Image(encoding=encoding)

# 	# extract width, height, and channels
# 	dtype_class, exp_channels = name_to_dtypes[encoding]
# 	dtype = np.dtype(dtype_class)
# 	if len(arr.shape) == 2:
# 		im.height, im.width, channels = arr.shape + (1,)
# 	elif len(arr.shape) == 3:
# 		im.height, im.width, channels = arr.shape
# 	else:
# 		raise TypeError("Array must be two or three dimensional")

# 	# check type and channels
# 	if exp_channels != channels:
# 		raise TypeError("Array has {} channels, {} requires {}".format(
# 			channels, encoding, exp_channels
# 		))
# 	if dtype_class != arr.dtype.type:
# 		raise TypeError("Array is {}, {} requires {}".format(
# 			arr.dtype.type, encoding, dtype_class
# 		))

# 	# make the array contiguous in memory, as mostly required by the format
# 	contig = np.ascontiguousarray(arr)
# 	im.data = contig.tostring()
# 	im.step = contig.strides[0]
# 	im.is_bigendian = (
# 		arr.dtype.byteorder == '>' or
# 		arr.dtype.byteorder == '=' and sys.byteorder == 'big'
# 	)

# 	return im



# def pc2_to_xyzrgb(point):
# 	# Thanks to Panos for his code used in this function.
#   x, y, z = point[:3]
#   rgb = point[3]

#   # cast float32 to int so that bitwise operations are possible
#   s = struct.pack('>f', rgb)
#   i = struct.unpack('>l', s)[0]
#   # you can get back the float value by the inverse operations
#   pack = ctypes.c_uint32(i).value
#   r = (pack & 0x00FF0000) >> 16
#   g = (pack & 0x0000FF00) >> 8
#   b = (pack & 0x000000FF)
#   return x, y, z, r, g, b

class rsListener:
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
      depth = np.array(cv_img, dtype=np.uint16)
      rospy.loginfo("info_05>> depth: %s", str(depth))

      # img_np = image_to_numpy(data)
      # print("depth image: %s", str(img_np[:]))
      rospy.loginfo("info_05>> cv_img.header [seq:sec:nsec]: %s : %s : %s", \
        str(data.header.seq), str(data.header.stamp.secs),str(data.header.stamp.nsecs))
      stamp = "seq-"+str(data.header.seq)+"_sec-"+str(data.header.stamp.secs)+ \
        "_nsec-"+str(data.header.stamp.nsecs)
      rospy.loginfo("info_06>> stamp: %s", stamp)

      fname = os.path.join(sav_path, "depth_%s.txt" % stamp)
      np.savetxt(fname, depth, delimiter=',') #, header='x, y, z, r, g, b')


      # arr = ros_numpy.numpify(cv_img)

      # try:
      #   points = np.array([pc2_to_xyzrgb(pp) for pp in pc2.read_points(data, \
      #     skip_nans=True, field_names=("x", "y", "z", "rgb"),  uvs=[[data.width, data.height]]) if pp[0] > 0])
      #   fname = os.path.join(sav_path, "%d_%d.txt" % data.header.stamp.secs, data.header.stamp.nsecs)
      #   np.savetxt(fname, points, delimiter=',', header='x, y, z, r, g, b')
      # except Exception as e:
      #   print(e)
      #   sys.stdout.flush()
      #   rospy.loginfo("err02: %s", e)
      #   rospy.logerr("err02: %s", e)

      # int x = 0
      # for x in xrange(0, data.width, 20):

        # ft32 = class(float32)data.data[x: x+20]
    except CvBridgeError as e:
      rospy.loginfo("err_01>> %s", e)





    # rospy.init_node("rs_listener", anonymous=True)
    # self.sub = rospy.Subscriber("/camera/realsense2_camera_manager", "sensor_msgs/PointCloud2", self.callback)

# def dat_extractor():
#   node = rospy.init_node("rs_extract_data", anonymous=True)
#   sub = rospy.Subscriber("/camera/realsense2_camera_manager", "sensor_msgs/PointCloud2", callback)

#   # while not rospy.is_shutdown():
#   rospy.spin()


# def callback(msg):
#   data = msg.data
#   rospy.loginfo("the data is %s", str(data.points))
  # print(data)

if __name__ == "__main__":
  rospy.init_node("depth_img_processor", anonymous=True)
  # topic = "/camera/depth/color/points" # replace if needed, check available topics
  # topic = "/camera/depth/image_raw"
  # topic = "/camera/depth/color/points" # replace if needed, check available topics
  # topic = "/camera/depth/color/points" # replace if needed, check available topics
  topic = "/camera/depth/image_rect_raw"
  listener = rsListener(topic)
  rospy.spin()

# EOF
