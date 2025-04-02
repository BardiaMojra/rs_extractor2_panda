





import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# interpolation
from scipy.interpolate import RegularGridInterpolator



import pdb







# ----------------------- test waypoints
# test 05 - center right - center left
# bags/test_005_cr-cl_r001.bag
test_loop = 5
test_waypoints = np.array([
[0.803924448319,  1.03632715358, 0.562434023692], # - center right
[0.467657276182,  1.03632715358, 0.562434023692], # - center center
[0.2304877330377, 1.03632715358, 0.562434023692], # - center left
[0.467657276182,  1.03632715358, 0.562434023692] # - center center
])

# key waypoints interpolation config
xGrid_min = 0
xGrid_max = 1
xGrid_lattices = 200
yGrid_min = .5
yGrid_max = 1.5
yGrid_lattices = 200
zGrid_min = 0
zGrid_max = 1
zGrid_lattices = 200

lattice_pts = 10
rot_x =-0.583028843698
rot_y = 0.407520456862
rot_z = 0.269104916197
rot_w = 0.649297303809



def plot_scatter_3d(x, y, z, rgb=None):



  # x = kwps[:, 0]
  # y = kwps[:, 1]
  # z = kwps[:, 2]

  # pdb.pdb.set_trace()

  # x, y, z, rgb = crop_pointcloud(x, y, z, rgb)
  # x, y, z  = rot_xyz(x, y, z, rot_angles_xyz)
  # pdb.pdb.set_trace()
  # rgb = get_rgb_int(rgb)
  # pdb.pdb.set_trace()
  fig = plt.figure()  # ------------------------------------ Create a 3D plot
  ax = fig.add_subplot(111, projection='3d')
  ax.scatter(x, y, z, c=rgb ,marker='.')
  ax.set_xlabel('X')
  ax.set_ylabel('Y')
  ax.set_zlabel('Z')
  ax.set_aspect('equal', 'box')
  # ax.set_title(file)
  plt.show()
  # pdb.pdb.set_trace()



def linspace_waypoints(xyz):

  # pdb.set_trace()

  x1 = np.linspace(0.2304877330377, 0.803924448319, lattice_pts)
  y1 = np.linspace(1.03632715358, 1.03632715358, lattice_pts)
  z1 = np.linspace(0.562434023692, 0.562434023692, lattice_pts)

  plot_scatter_3d(x1, y1, z1, rgb='red')
  pdb.set_trace()


  x2 = np.linspace(0.803924448319, 0.2304877330377, lattice_pts)
  y2 = np.linspace(1.03632715358, 1.03632715358, lattice_pts)
  z2 = np.linspace(0.562434023692, 0.562434023692, lattice_pts)

  pdb.set_trace()




  return xyz_interp

def load_test_waypoints():
  xyz = np.array(test_waypoints)
  xyz = linspace_waypoints(xyz)

  xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  xyzxyzw = np.hstack((xyz, xyzw))
  new_xyzxyzw = xyzxyzw
  for i in range(test_loop-1):
    new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
  waypoints = new_xyzxyzw
  # pdb.set_trace()
  return waypoints

# def linspace_waypoints(xyz):

#   pdb.set_trace()

#   x = np.linspace(xGrid_min, xGrid_max, xGrid_lattices)
#   y = np.linspace(yGrid_min, yGrid_max, yGrid_lattices)
#   z = np.linspace(zGrid_min, zGrid_max, zGrid_lattices)
#   xGrid, yGrid, zGrid = np.meshgrid(x, y, z, indexing='ij', sparse=True)
#   xyz_interp = RegularGridInterpolator((x, y, z), xyz)

#   pdb.set_trace()
#   return xyz_interp

# def load_test_waypoints():
#   xyz = np.array(test_waypoints)
#   xyz = linspace_waypoints(xyz)

#   xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
#   xyzxyzw = np.hstack((xyz, xyzw))
#   new_xyzxyzw = xyzxyzw
#   for i in range(test_loop-1):
#     new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
#   waypoints = new_xyzxyzw
#   # pdb.set_trace()
#   return waypoints


if __name__ == '__main__':
  load_test_waypoints()
