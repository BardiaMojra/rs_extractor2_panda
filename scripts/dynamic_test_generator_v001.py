#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate random waypoint-pair tests for Baxter experiments.

Python 2.7

Functionality:
  1. Define 27 XYZ waypoints and a default orientation.
  2. Generate all unordered pairs of waypoints.
  3. Uniformly sample NUM_TESTS pairs from all combinations.
  4. For each sampled pair:
       - Create a directory under ~/home/dynamic_tests/<SESSION_NAME>/test_XXX
       - Create test_XXX_config.json with:
           {
             "test_name": "test_XXX",
             "waypoints": [
               {"position": {"x": ..., "y": ..., "z": ...},
                "orientation": {"x": rot_x, "y": rot_y, "z": rot_z, "w": rot_w}},
               {"position": {...}, "orientation": {...}}
             ]
           }
"""

from __future__ import print_function

import os
import json
import random
import itertools
import pypcd
import datetime
import numpy as np
import pdb
import test
try:
    import matplotlib
    # Use interactive backend when a display is available; otherwise fall back to Agg.
    if not (os.environ.get("DISPLAY") or os.name == "nt"):
      matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

try:
    import numpy as np
except ImportError:
    np = None
# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

NUM_TESTS = 5 # Number of tests (pairs) to sample
RANDOM_SEED = 42 # Optional fixed seed for reproducibility (set to None for non-deterministic)
SESSION_NAME = "dataset_session_001" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M") # Session name and base directory (under user home)
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions

WAYPOINT_LOOP = 5
TESTRUN_LOOP = 3
# Default orientation (same for all waypoints)
rot_x, rot_y, rot_z, rot_w = -0.58, 0.41, 0.27, 0.65

# Home/init pose waypoint
INIT_POSE_XYZ = [0.467657276182, 1.03632715358, 0.562434023692]


# Workspace bounds (approximate reachable box for Baxter left arm in sim)
X_MIN, X_MAX = 0.2, 0.9
Y_MIN, Y_MAX = -0.8, 0.8
Z_MIN, Z_MAX = 0.0, 1.0

BOUNDBOX_NPOINTS = 20
# ARM_BASE_XYZ = [0.0, 0.7, 0.0]  # approximate left arm base position in world frame
# ARM_BASE_XYZ = [0.0, 0.0, 0.0]  # approximate left arm base position in world frame
# ARM_REACH_RADIUS = 0.9  # meters

ARM_BASE_XYZ = [0.024645, 0.219645, 0.118588]  # approximate left arm base position in world frame
ARM_REACH_RADIUS = 1.32  # meters
# (0.024645, 0.219645, 0.118588) with rpy = (0, 0, 0.7854) rad

REFERENCE_PCD_PATH = "pcd_crop/dlo_crop_box.pcd"

b1 = [0.16414 , 0.25408, 0.12935]
b2 = [0.059559, 0.302181, 0.108142]
b3 = [0.004151, 0.245974, 0.146156]
ARM_BASE_XYZ = [b1[0]-b2[0], b1[1]-b2[1], b1[2]-b2[2]]

# ---------------------------------------------------------------------------
# WAYPOINT DEFINITIONS (27 XYZ points)
# ---------------------------------------------------------------------------
# # all left have x = 0.35
# l1 = [0.35, 1.00, 0.65]
# l2 = [0.35, 1.15, 0.65]
# l3 = [0.35, 1.30, 0.65]
# l4 = [0.35, 1.00, 0.50]
# l5 = [0.35, 1.15, 0.50]
# l6 = [0.35, 1.30, 0.50]
# l7 = [0.35, 1.00, 0.30]
# l8 = [0.35, 1.15, 0.30]
# l9 = [0.35, 1.30, 0.30]
# c1 = [0.50, 1.00, 0.65]
# c2 = [0.50, 1.15, 0.65]
# c3 = [0.50, 1.30, 0.65]
# c4 = [0.50, 1.00, 0.50]
# c5 = [0.50, 1.15, 0.50]
# c6 = [0.50, 1.30, 0.50]
# c7 = [0.50, 1.00, 0.30]
# c8 = [0.50, 1.15, 0.30]
# c9 = [0.50, 1.30, 0.30]
# r1 = [0.65, 1.00, 0.65]
# r2 = [0.65, 1.15, 0.65]
# r3 = [0.65, 1.30, 0.65]
# r4 = [0.65, 1.00, 0.50]
# r5 = [0.65, 1.15, 0.50]
# r6 = [0.65, 1.30, 0.50]
# r7 = [0.65, 1.00, 0.30]
# r8 = [0.65, 1.15, 0.30]
# r9 = [0.65, 1.30, 0.30]

l1=[0.290560, 1.366453, 0.516789]
l2=[0.315034, 1.146965, 0.567392]
l3=[0.353499, 0.946897, 0.592015]
l4=[0.404632, 1.382839, 0.483329]
l5=[0.302850, 1.261027, 0.400387]
l6=[0.196939, 1.052579, 0.500261]
l7=[0.278989, 1.402958, 0.226684]
l8=[0.224919, 1.236673, 0.252189]
l9=[0.222952, 1.115171, 0.262770]
c1=[0.471203, 1.329554, 0.616611]
c2=[0.445509, 1.161250, 0.605116]
c3=[0.363156, 0.965861, 0.588572]
c4=[0.513552, 1.320211, 0.506787]
c5=[0.473434, 1.147849, 0.515840]
c6=[0.407304, 0.926258, 0.507701]
c7=[0.527163, 1.351736, 0.294569]
c8=[0.529186, 1.141731, 0.241844]
c9=[0.520153, 1.003946, 0.199125]
r1=[0.676339, 1.221743, 0.658843]
r2=[0.700124, 1.035409, 0.625299]
r3=[0.641043, 0.925350, 0.626877]
r4=[0.694849, 1.245123, 0.553874]
r5=[0.775117, 1.073463, 0.506922]
r6=[0.763780, 0.936668, 0.476401]
r7=[0.793732, 1.186533, 0.343696]
r8=[0.638581, 1.076137, 0.433897]
r9=[0.649395, 0.925262, 0.389231]






wpoints = [
    l1, l2, l3, l4, l5, l6, l7, l8, l9,
    c1, c2, c3, c4, c5, c6, c7, c8, c9,
    r1, r2, r3, r4, r5, r6, r7, r8, r9
]
wp_names = [
    'l1', 'l2', 'l3', 'l4', 'l5', 'l6', 'l7', 'l8', 'l9',
    'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9',
    'r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7', 'r8', 'r9'
]


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def ensure_dir(path):
  """Create directory if it does not exist (Python 2.7-compatible)."""
  if not os.path.isdir(path):
    try:
      os.makedirs(path)
    except OSError:
      # Path may have been created between check and makedirs
      if not os.path.isdir(path):
        raise


def waypoint_to_dict(point):
  """Convert [x, y, z] waypoint list into dict with position + default orientation."""
  return {
          "position":
            {
              "x": float(point[0]),
              "y": float(point[1]),
              "z": float(point[2])
            },
          "orientation":
            {
              "x": float(rot_x),
              "y": float(rot_y),
              "z": float(rot_z),
              "w": float(rot_w)
            }
         }


def clamp_point(point):
  """Clamp a waypoint to the reachable workspace box."""
  x = min(max(point[0], X_MIN), X_MAX)
  y = min(max(point[1], Y_MIN), Y_MAX)
  z = min(max(point[2], Z_MIN), Z_MAX)
  return [x, y, z]


def write_clamped_summary(config_dir, clamped_dict):
  ensure_dir(config_dir)
  clamped_path = os.path.join(config_dir, "clamped_waypoints.json")
  with open(clamped_path, "w") as f:
      json.dump(clamped_dict, f, indent=2, sort_keys=True)
  print("Wrote clamped waypoint summary to %s" % clamped_path)
  return clamped_path


def save_pointcloud_txt(config_dir, clamped_list, names):
    path = os.path.join(config_dir, "waypoints_pointcloud.txt")
    with open(path, "w") as f:
        f.write("# name x y z\n")
        for name, pt in zip(names, clamped_list):
            f.write("%s %.6f %.6f %.6f\n" % (name, pt[0], pt[1], pt[2]))
    print("Saved waypoint pointcloud TXT to %s" % path)
    return path


def save_pointcloud_pcd(config_dir, points, filename):
    """
    Save a list of 3D points to an ASCII PCD (no compression).
    """
    path = os.path.join(config_dir, filename)
    count = len(points)
    with open(path, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z\n")
        f.write("SIZE 4 4 4\n")
        f.write("TYPE F F F\n")
        f.write("COUNT 1 1 1\n")
        f.write("WIDTH %d\n" % count)
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write("POINTS %d\n" % count)
        f.write("DATA ascii\n")
        for pt in points:
            f.write("%.6f %.6f %.6f\n" % (pt[0], pt[1], pt[2]))
    print("Saved PCD to %s" % path)
    return path


def save_scatter_plot(config_dir, clamped_list, names):
    if not HAVE_MPL or np is None:
        print("matplotlib or numpy not available; skipping scatter plot.")
        return None
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    xs = [p[0] for p in clamped_list]
    ys = [p[1] for p in clamped_list]
    zs = [p[2] for p in clamped_list]
    ax.scatter(xs, ys, zs, c='blue', s=40, depthshade=True)
    for n, x, y, z in zip(names, xs, ys, zs):
        ax.text(x, y, z, n, fontsize=8)

    # Workspace box as scatter of its 8 corners
    reach_corners = [
        [X_MIN, Y_MIN, Z_MIN],
        [X_MAX, Y_MIN, Z_MIN],
        [X_MAX, Y_MAX, Z_MIN],
        [X_MIN, Y_MAX, Z_MIN],
        [X_MIN, Y_MIN, Z_MAX],
        [X_MAX, Y_MIN, Z_MAX],
        [X_MAX, Y_MAX, Z_MAX],
        [X_MIN, Y_MAX, Z_MAX],
    ]
    rcx = [p[0] for p in reach_corners]
    rcy = [p[1] for p in reach_corners]
    rcz = [p[2] for p in reach_corners]
    ax.scatter(rcx, rcy, rcz, c='red', s=30, alpha=0.6, label='reach bounds')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Waypoints and Baxter Left Arm Reach Bounds')
    ax.set_xlim([X_MIN - 0.05, X_MAX + 0.05])
    ax.set_ylim([Y_MIN - 0.05, Y_MAX + 0.05])
    ax.set_zlim([Z_MIN - 0.05, Z_MAX + 0.05])

    ensure_dir(config_dir)
    img_path = os.path.join(config_dir, "waypoints_scatter.png")
    plt.tight_layout()
    plt.savefig(img_path, dpi=150)
    plt.close(fig)
    print("Saved waypoint scatter plot to %s" % img_path)
    return img_path

def load_pcd_to_np(path):
  pc = pypcd.PointCloud.from_path(path)
  x = pc.pc_data['x']
  y = pc.pc_data['y']
  z = pc.pc_data['z']
  xyz = np.vstack((x, y, z)).T

  # Try to extract color if present
  if 'rgb' in pc.pc_data.dtype.names:
    # Decode PCL-style packed float32 RGB
    rgb_float = pc.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))
  # join xyz and rgb
  xyzrgb = np.hstack((xyz, rgb))
  return xyzrgb

def load_pcd(path):
  pc = pypcd.PointCloud.from_path(path)
  return pc

def create_bound_box_np(npoints, x_min, x_max, y_min, y_max, z_min, z_max):
  """
  Create points along the 12 edges of an axis-aligned bounding box.
  Returns an array of shape (npoints*12, 6) suitable for scatter/PCD output,
  with XYZ plus RGB (0-1) giving each edge a unique color.
  """
  if np is None:
    raise ImportError("numpy is required to generate bounding-box points")
  npoints = max(int(npoints), 2)

  def _edge(p0, p1):
    return np.linspace(p0, p1, npoints)

  corners = [
    np.array([x_min, y_min, z_min]),
    np.array([x_max, y_min, z_min]),
    np.array([x_max, y_max, z_min]),
    np.array([x_min, y_max, z_min]),
    np.array([x_min, y_min, z_max]),
    np.array([x_max, y_min, z_max]),
    np.array([x_max, y_max, z_max]),
    np.array([x_min, y_max, z_max]),
  ]

  edges = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
    (4, 5), (5, 6), (6, 7), (7, 4),  # top face
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
  ]

  edge_colors = [
    (1.0, 0.0, 0.0),   # red
    (0.0, 1.0, 0.0),   # green
    (0.0, 0.0, 1.0),   # blue
    (1.0, 1.0, 0.0),   # yellow
    (1.0, 0.0, 1.0),   # magenta
    (0.0, 1.0, 1.0),   # cyan
    (0.5, 0.5, 0.0),   # olive
    (0.5, 0.0, 0.5),   # purple
    (0.0, 0.5, 0.5),   # teal
    (0.8, 0.3, 0.3),   # soft red
    (0.3, 0.8, 0.3),   # soft green
    (0.3, 0.3, 0.8),   # soft blue
  ]

  pts_with_colors = []
  for (i, j), color in zip(edges, edge_colors):
    line_pts = _edge(corners[i], corners[j])
    color_block = np.tile(np.array(color), (line_pts.shape[0], 1))
    pts_with_colors.append(np.hstack((line_pts, color_block)))

  return np.vstack(pts_with_colors)


def join_np_to_pcd(ref_pcd, points_np):
  """
  Convert ref_pcd to xyzrgb, append points_np (3- or 6-col), and return a new PointCloud.
  """
  # Extract xyz from ref
  x = ref_pcd.pc_data['x']
  y = ref_pcd.pc_data['y']
  z = ref_pcd.pc_data['z']
  xyz = np.vstack((x, y, z)).T

  # Extract or default RGB
  if 'rgb' in ref_pcd.pc_data.dtype.names:
    rgb_float = ref_pcd.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  elif all(ch in ref_pcd.pc_data.dtype.names for ch in ('r', 'g', 'b')):
    r = ref_pcd.pc_data['r']
    g = ref_pcd.pc_data['g']
    b = ref_pcd.pc_data['b']
    rgb = np.vstack((r, g, b)).T
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))

  base_xyzrgb = np.hstack((xyz, rgb))

  # Normalize incoming points to xyzrgb
  pts = np.asarray(points_np, dtype=float)
  if pts.ndim == 1:
    pts = pts.reshape(1, -1)
  if pts.size == 0:
    new_pts = np.zeros((0, 6))
  elif pts.shape[1] >= 6:
    new_pts = pts[:, :6]
  elif pts.shape[1] == 3:
    default_color = np.array([[0.6, 0.6, 0.6]])
    colors = np.tile(default_color, (pts.shape[0], 1))
    new_pts = np.hstack((pts, colors))
  else:
    raise ValueError("points_np must have 3 or 6 columns")

  comb_xyzrgb_np = np.vstack((base_xyzrgb, new_pts)).astype(np.float32)

  # Build structured array
  dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
           ('r', 'f4'), ('g', 'f4'), ('b', 'f4')]
  pc_data = np.zeros(comb_xyzrgb_np.shape[0], dtype=dtype)
  pc_data['x'] = comb_xyzrgb_np[:, 0]
  pc_data['y'] = comb_xyzrgb_np[:, 1]
  pc_data['z'] = comb_xyzrgb_np[:, 2]
  pc_data['r'] = comb_xyzrgb_np[:, 3]
  pc_data['g'] = comb_xyzrgb_np[:, 4]
  pc_data['b'] = comb_xyzrgb_np[:, 5]

  metadata = {
    'version': '0.7',
    'fields': ['x', 'y', 'z', 'r', 'g', 'b'],
    'size': [4, 4, 4, 4, 4, 4],
    'type': ['F', 'F', 'F', 'F', 'F', 'F'],
    'count': [1, 1, 1, 1, 1, 1],
    'width': pc_data.shape[0],
    'height': 1,
    'points': pc_data.shape[0],
    'viewpoint': ref_pcd.metadata.get('viewpoint', [0, 0, 0, 1, 0, 0, 0]) if hasattr(ref_pcd, 'metadata') else [0, 0, 0, 1, 0, 0, 0],
    'data': 'ascii',
  }

  comb_xyzrgb_pcd = pypcd.PointCloud(metadata, pc_data)
  return comb_xyzrgb_pcd


def create_sphere_mesh( radius,
                          center,
                          n_theta=50,
                          n_phi=50):
    """
    Generate a spherical surface mesh as a point cloud.
    Parameters
    ----------
    radius : float
        Sphere radius.
    n_theta : int
        Number of polar samples.
    n_phi : int
        Number of azimuthal samples.
    center : tuple of float
        Sphere center (x, y, z).

    Returns
    -------
    points : ndarray of shape (N, 3)
        3D Cartesian coordinates of the sphere surface.
    """
    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    theta, phi = np.meshgrid(theta, phi)

    x = radius * np.sin(theta) * np.cos(phi) + center[0]
    y = radius * np.sin(theta) * np.sin(phi) + center[1]
    z = radius * np.cos(theta) + center[2]

    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    return points


def plot_scene_pcd_with_mesh_sphere(scene_pcd, sphere_np, save_dir, filename):
  """
  Plot scene point cloud + sphere overlay and save combined PCD (x,y,z,r,g,b).
  scene_pcd: pypcd.PointCloud
  sphere_np: Nx3 (xyz) or Nx6 (xyzrgb)
  save_dir: directory (or file path; directory will be derived)
  filename: output PCD filename
  """
  # Derive output directory
  out_dir = save_dir
  if save_dir.endswith('.pcd'):
    out_dir = os.path.dirname(save_dir)
  out_dir = out_dir if out_dir else "."
  ensure_dir(out_dir)
  pcd_path = os.path.join(out_dir, filename)

  # 2. scatter plot 3D
  # Convert scene PCD to xyzrgb np
  x = scene_pcd.pc_data['x']
  y = scene_pcd.pc_data['y']
  z = scene_pcd.pc_data['z']
  xyz = np.vstack((x, y, z)).T
  if 'rgb' in scene_pcd.pc_data.dtype.names:
    rgb_float = scene_pcd.pc_data['rgb'].view(np.float32)
    rgb_uint32 = rgb_float.view(np.uint32)
    r = np.asarray((rgb_uint32 >> 16) & 255, dtype=np.uint8)
    g = np.asarray((rgb_uint32 >> 8) & 255, dtype=np.uint8)
    b = np.asarray(rgb_uint32 & 255, dtype=np.uint8)
    rgb = np.vstack((r, g, b)).T / 255.0
  elif all(ch in scene_pcd.pc_data.dtype.names for ch in ('r', 'g', 'b')):
    r = scene_pcd.pc_data['r']
    g = scene_pcd.pc_data['g']
    b = scene_pcd.pc_data['b']
    rgb = np.vstack((r, g, b)).T
  else:
    rgb = np.tile(np.array([[0.5, 0.5, 0.5]]), (xyz.shape[0], 1))
  scene_xyzrgb = np.hstack((xyz, rgb))

  # 3. wire mesh sphere
  # 4. save combined as PCD
  # Normalize sphere input to xyzrgb
  sphere_np = np.asarray(sphere_np)
  if sphere_np.size == 0:
    sphere_xyzrgb = np.zeros((0, 6))
  elif sphere_np.shape[1] >= 6:
    sphere_xyzrgb = sphere_np[:, :6]
  else:
    default_color = np.array([1.0, 0.4, 0.0])  # orange
    colors = np.tile(default_color, (sphere_np.shape[0], 1))
    sphere_xyzrgb = np.hstack((sphere_np[:, :3], colors))

  combined = np.vstack((scene_xyzrgb, sphere_xyzrgb))

  # Save combined PCD (ASCII) with explicit r/g/b fields
  with open(pcd_path, "w") as f:
    f.write("# .PCD v0.7 - Point Cloud Data file format\n")
    f.write("VERSION 0.7\n")
    f.write("FIELDS x y z r g b\n")
    f.write("SIZE 4 4 4 4 4 4\n")
    f.write("TYPE F F F F F F\n")
    f.write("COUNT 1 1 1 1 1 1\n")
    f.write("WIDTH %d\n" % combined.shape[0])
    f.write("HEIGHT 1\n")
    f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
    f.write("POINTS %d\n" % combined.shape[0])
    f.write("DATA ascii\n")
    for row in combined:
      f.write("%.6f %.6f %.6f %.6f %.6f %.6f\n" %
              (row[0], row[1], row[2], row[3], row[4], row[5]))

  # Optional visualization
  if HAVE_MPL and np is not None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(scene_xyzrgb[:, 0], scene_xyzrgb[:, 1], scene_xyzrgb[:, 2],
               c=scene_xyzrgb[:, 3:6], s=4, alpha=0.6, label='scene')
    if sphere_xyzrgb.size:
      ax.scatter(sphere_xyzrgb[:, 0], sphere_xyzrgb[:, 1], sphere_xyzrgb[:, 2],
                 c=sphere_xyzrgb[:, 3:6], s=4, alpha=0.4, label='sphere')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend(loc='best')
    plt.tight_layout()
    png_path = os.path.join(out_dir, os.path.splitext(filename)[0] + ".png")
    plt.savefig(png_path, dpi=150)
    print("Saved scatter plot to %s" % png_path)
    backend = matplotlib.get_backend().lower()
    if backend.startswith('agg'):
      print("Matplotlib backend '%s' is non-interactive; PNG saved only." % backend)
    else:
      plt.show(block=True)
    plt.close(fig)

  print("Saved combined scene + sphere PCD to %s" % pcd_path)
  return pcd_path




def main():
    # Set random seed if configured
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)



    # Build clamped base waypoints and write summary files
    clamped_wpoints = [clamp_point(pt) for pt in wpoints]
    clamped_records = {name: {"x": pt[0], "y": pt[1], "z": pt[2]} for name, pt in zip(wp_names, clamped_wpoints)}

    # 1. Generate all unordered combinations (pairs) of clamped waypoints
    all_pairs = list(itertools.combinations(clamped_wpoints, 2))
    num_pairs = len(all_pairs)

    print("Total unordered waypoint pairs available: %d" % num_pairs)

    if NUM_TESTS > num_pairs:
        raise ValueError("NUM_TESTS (%d) cannot exceed total pairs (%d)"
                         % (NUM_TESTS, num_pairs))

    # 2. Uniformly sample NUM_TESTS pairs without replacement
    sampled_pairs = random.sample(all_pairs, NUM_TESTS)
    print("Sampled %d pairs." % NUM_TESTS)

    # 3. Base session directory (e.g., ~/home/dynamic_tests/session_001)
    session_dir = os.path.join(BASE_ROOT, SESSION_NAME)
    ensure_dir(session_dir)
    config_dir = os.path.join(session_dir, "config")
    ensure_dir(config_dir)
    print("Session directory: %s" % session_dir)


    # plot clamped waypoints, waypoint bound box, reference pcd, and arm reach bound sphere
    test_scene_pcd_dir = os.path.join(config_dir, "test_scene_reference.pcd")
    wps_clamped_boundbox_np = create_bound_box_np(BOUNDBOX_NPOINTS, X_MIN, X_MAX, Y_MIN, Y_MAX, Z_MIN, Z_MAX)
    org_xmin, org_xmax = min([pt[0] for pt in wpoints]), max([pt[0] for pt in wpoints])
    org_ymin, org_ymax = min([pt[1] for pt in wpoints]), max([pt[1] for pt in wpoints])
    org_zmin, org_zmax = min([pt[2] for pt in wpoints]), max([pt[2] for pt in wpoints])
    wps_boundbox_np = create_bound_box_np(BOUNDBOX_NPOINTS, org_xmin, org_xmax, org_ymin, org_ymax, org_zmin, org_zmax)



    ref_pcd = load_pcd(REFERENCE_PCD_PATH)
    # test_scene_pcd = join_np_to_pcd(ref_pcd, wps_clamped_boundbox_np)
    # test_scene_pcd = join_np_to_pcd(test_scene_pcd, clamped_wpoints)

    test_scene_pcd = join_np_to_pcd(ref_pcd, wps_boundbox_np)
    test_scene_pcd = join_np_to_pcd(test_scene_pcd, wpoints)

    arm_reach_bound_sphere_np = create_sphere_mesh(radius=ARM_REACH_RADIUS, center=ARM_BASE_XYZ)

    plot_scene_pcd_with_mesh_sphere(test_scene_pcd, arm_reach_bound_sphere_np, test_scene_pcd_dir, "test_scene_with_bounds.pcd")


    pdb.set_trace()
    write_clamped_summary(config_dir, clamped_records)
    save_pointcloud_txt(config_dir, clamped_wpoints, wp_names)
    save_pointcloud_pcd(config_dir, clamped_wpoints, "waypoints_pointcloud.pcd")
    # Save reach boundary corners as a PCD
    reach_corners = [
        [X_MIN, Y_MIN, Z_MIN],
        [X_MAX, Y_MIN, Z_MIN],
        [X_MAX, Y_MAX, Z_MIN],
        [X_MIN, Y_MAX, Z_MIN],
        [X_MIN, Y_MIN, Z_MAX],
        [X_MAX, Y_MIN, Z_MAX],
        [X_MAX, Y_MAX, Z_MAX],
        [X_MIN, Y_MAX, Z_MAX],
    ]
    save_pointcloud_pcd(config_dir, reach_corners, "reach_bounds.pcd")
    save_scatter_plot(config_dir, clamped_wpoints, wp_names)

    init_pose_dict = waypoint_to_dict(INIT_POSE_XYZ)
    clamped_records = {}
    # Clamp and record all base waypoints (named) up front
    for name, pt in zip(wp_names, wpoints):
        safe = clamp_point(pt)
        clamped_records[name] = {"x": safe[0], "y": safe[1], "z": safe[2]}
    # # Write clamped waypoint summary
    # clamped_path = os.path.join(session_dir, "clamped_waypoints.json")
    # with open(clamped_path, "w") as f:
    #     json.dump(clamped_records, f, indent=2, sort_keys=True)
    # print("Wrote clamped waypoint summary to %s" % clamped_path)

    # 4. For each sampled pair, create directory + JSON config
    for idx, pair in enumerate(sampled_pairs, start=1):
        test_name = "test_%03d" % idx
        test_dir = os.path.join(session_dir, test_name)
        ensure_dir(test_dir)

        config_path = os.path.join(test_dir, "%s_config.json" % test_name)

        wp1, wp2 = pair
        safe_wp1 = clamp_point(wp1)
        safe_wp2 = clamp_point(wp2)
        if safe_wp1 != wp1:
            print("Waypoint 1 clamped from %s to %s for %s" % (wp1, safe_wp1, test_name))
        if safe_wp2 != wp2:
            print("Waypoint 2 clamped from %s to %s for %s" % (wp2, safe_wp2, test_name))

        config_data = {
            "test_name": test_name,
            "waypoints": [
                waypoint_to_dict(safe_wp1),
                waypoint_to_dict(safe_wp2)
            ],
            "init_pose": init_pose_dict,
            "waypoint_loop": WAYPOINT_LOOP,
            "testrun_loop": TESTRUN_LOOP
        }

        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2, sort_keys=True)

        print("Created %s" % config_path)

    print("Done. Generated %d test configurations." % NUM_TESTS)


if __name__ == "__main__":
    main()
