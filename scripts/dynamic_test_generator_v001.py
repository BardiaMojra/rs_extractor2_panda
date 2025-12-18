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
try:
    import matplotlib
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
SESSION_NAME = "dataset_session_001" # Session name and base directory (under user home)
BASE_ROOT = "/home/smerx/bags" # Base root directory for all sessions
WAYPOINT_LOOP = 5
TESTRUN_LOOP = 3
# Default orientation (same for all waypoints)
rot_x, rot_y, rot_z, rot_w = -0.58, 0.41, 0.27, 0.65

# Home/init pose waypoint
INIT_POSE_XYZ = [0.467657276182, 1.03632715358, 0.562434023692]

# ---------------------------------------------------------------------------
# WAYPOINT DEFINITIONS (27 XYZ points)
# ---------------------------------------------------------------------------
# all left have x = 0.35
l1 = [0.35, 1.00, 0.65]
l2 = [0.35, 1.15, 0.65]
l3 = [0.35, 1.30, 0.65]
l4 = [0.35, 1.00, 0.50]
l5 = [0.35, 1.15, 0.50]
l6 = [0.35, 1.30, 0.50]
l7 = [0.35, 1.00, 0.30]
l8 = [0.35, 1.15, 0.30]
l9 = [0.35, 1.30, 0.30]

# all center have x = 0.50
c1 = [0.50, 1.00, 0.65]
c2 = [0.50, 1.15, 0.65]
c3 = [0.50, 1.30, 0.65]
c4 = [0.50, 1.00, 0.50]
c5 = [0.50, 1.15, 0.50]
c6 = [0.50, 1.30, 0.50]
c7 = [0.50, 1.00, 0.30]
c8 = [0.50, 1.15, 0.30]
c9 = [0.50, 1.30, 0.30]

# all right have x = 0.65
r1 = [0.65, 1.00, 0.65]
r2 = [0.65, 1.15, 0.65]
r3 = [0.65, 1.30, 0.65]
r4 = [0.65, 1.00, 0.50]
r5 = [0.65, 1.15, 0.50]
r6 = [0.65, 1.30, 0.50]
r7 = [0.65, 1.00, 0.30]
r8 = [0.65, 1.15, 0.30]
r9 = [0.65, 1.30, 0.30]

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

# Workspace bounds (approximate reachable box for Baxter left arm in sim)
X_MIN, X_MAX = 0.2, 0.9
Y_MIN, Y_MAX = -0.8, 0.8
Z_MIN, Z_MAX = 0.0, 1.0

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
        "position": {
            "x": float(point[0]),
            "y": float(point[1]),
            "z": float(point[2])
        },
        "orientation": {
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
