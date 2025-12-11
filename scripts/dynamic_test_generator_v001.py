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


def main():
    # Set random seed if configured
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    # 1. Generate all unordered combinations (pairs) of waypoints
    all_pairs = list(itertools.combinations(wpoints, 2))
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
    print("Session directory: %s" % session_dir)

    init_pose_dict = waypoint_to_dict(INIT_POSE_XYZ)

    # 4. For each sampled pair, create directory + JSON config
    for idx, pair in enumerate(sampled_pairs, start=1):
        test_name = "test_%03d" % idx
        test_dir = os.path.join(session_dir, test_name)
        ensure_dir(test_dir)

        config_path = os.path.join(test_dir, "%s_config.json" % test_name)

        wp1, wp2 = pair
        config_data = {
            "test_name": test_name,
            "waypoints": [
                waypoint_to_dict(wp1),
                waypoint_to_dict(wp2)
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
