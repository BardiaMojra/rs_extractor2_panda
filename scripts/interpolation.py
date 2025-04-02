





import numpy as np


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


rot_x =-0.583028843698
rot_y = 0.407520456862
rot_z = 0.269104916197
rot_w = 0.649297303809


def interpolate_waypoints(xyz):


  x = np.linspace(xGrid_min, xGrid_max, xGrid_lattices)
  y = np.linspace(yGrid_min, yGrid_max, yGrid_lattices)
  z = np.linspace(zGrid_min, zGrid_max, zGrid_lattices)
  xGrid, yGrid, zGrid = np.meshgrid(x, y, z, indexing='ij', sparse=True)
  xyz_interp = RegularGridInterpolator((x, y, z), xyz)

  pdb.set_trace()
  return xyz_interp

def load_test_waypoints():
  xyz = np.array(test_waypoints)
  xyz = interpolate_waypoints(xyz)

  xyzw = np.tile([rot_x, rot_y, rot_z, rot_w], (xyz.shape[0],1))
  xyzxyzw = np.hstack((xyz, xyzw))
  new_xyzxyzw = xyzxyzw
  for i in range(test_loop-1):
    new_xyzxyzw = np.vstack((new_xyzxyzw, xyzxyzw))
  waypoints = new_xyzxyzw
  # pdb.set_trace()
  return waypoints


if __name__ == '__main__':
  load_test_waypoints()
