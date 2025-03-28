

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import struct

import os
import pypcd
import pdb



rot_angles_xyz = [ 252, 0, 0]

# xyz_crop = [-0.25, 0.0, -0.23, -0.07,  0.6, 0.9]  # x_min, x_max, y_min, ...

# ----------------------------------------------------------------
inDir = '/home/smerx/ros_ws/src/rs_extractor2/scripts'
file = 'kwps_001.txt'



# ---------------------------------------------------------------- routines



def get_rgb_int(rgb_set):
  rbg_list = list()
  for rgb in rgb_set:
    rgb_int = struct.unpack('I', struct.pack('f', rgb))[0]
    r_int = (rgb_int >> 16) & 0xff
    g_int = (rgb_int >>  8) & 0xff
    b_int =  rgb_int & 0xff
    r = r_int / 255.0
    g = g_int / 255.0
    b = b_int / 255.0
    rbg_list.append([r,g,b])
  return np.array(rbg_list)
  # end of get_rgb()


def slice_xyz(xyz_rot):
  x = xyz_rot[:,0]
  y = xyz_rot[:,1]
  z = xyz_rot[:,2]
  return x,y,z
  # end of slice_xyz()

def stack_xyz(x, y, z):
  nx = x.reshape(-1,1)
  ny = y.reshape(-1,1)
  nz = z.reshape(-1,1)
  return np.concatenate((nx, ny, nz), axis=1)
  # end of stack_xyz()

def rot_xyz(xn, yn, zn, angles_deg, rot_order='xyz'):
  xyz = stack_xyz(xn, yn, zn)
  angles_rad = np.radians(angles_deg)
  rot = R.from_euler(rot_order, angles_rad)
  new_xyz = rot.apply(xyz)
  xn, yn, zn = slice_xyz(new_xyz)
  return xn, yn, zn
  # end of rot_xyz()

def main():
  filepath = os.path.join(inDir, file)
  pcd = pypcd.PointCloud.from_path(filepath)
  # Extract x, y, and z coordinates
  x = pcd.pc_data['x']
  y = pcd.pc_data['y']
  z = pcd.pc_data['z']
  rgb = pcd.pc_data['rgb']
  x, y, z, rgb = crop_pointcloud(x, y, z, rgb)
  # x, y, z  = rot_xyz(x, y, z, rot_angles_xyz)
  # pdb.pdb.set_trace()
  rgb = get_rgb_int(rgb)
  # pdb.pdb.set_trace()
  fig = plt.figure()  # ------------------------------------ Create a 3D plot
  ax = fig.add_subplot(111, projection='3d')
  ax.scatter(x, y, z, c=rgb, marker='.')
  ax.set_xlabel('X')
  ax.set_ylabel('Y')
  ax.set_zlabel('Z')
  ax.set_aspect('equal', 'box')
  ax.set_title(file)
  plt.show()
  # pdb.pdb.set_trace()

  # end of main()




if __name__ == '__main__':
  main()

# end of file
