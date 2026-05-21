#!/usr/bin/env python
import sys, rospy, json, tempfile, os
sys.path.append('/home/smerx/ros_ws/src/rs_extractor2/scripts')
import mov_ee_wps_v009 as planner
from baxter_core_msgs.srv import SolvePositionIK
import baxter_interface

# Optional overrides instead of editing the script
planner.EXECUTE_TRAJECTORY = False
planner.SAVE_TO_FILE = True
planner.BASE_ROOT = '/home/smerx/bags'
planner.SESSION_NAME = 'dataset_session_001'
output_dir = os.path.join(planner.BASE_ROOT, planner.SESSION_NAME, 'trajectories')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

rospy.init_node('traj_plan_playground')
limb = baxter_interface.Limb(planner.ARM)
ik = rospy.ServiceProxy(
    "/ExternalTools/%s/PositionKinematicsNode/IKService" % planner.ARM,
    SolvePositionIK)
joint_names = limb.joint_names()

# Build a config in code (same schema the script expects)
cfg = {
  "init_pose": {
    "position": {"x": 0.6, "y": 0.2, "z": 0.0},
    "orientation": {"x": 0, "y": 1, "z": 0, "w": 0}
  },
  "test_name": "test_custom",
  "testrun_loop": 1,
  "waypoint_loop": 1,
  "waypoints": [
    {"position": {"x": 0.6, "y": 0.2, "z": 0.1},
     "orientation": {"x": 0, "y": 1, "z": 0, "w": 0}},
    {"position": {"x": 0.7, "y": 0.1, "z": 0.1},
     "orientation": {"x": 0, "y": 1, "z": 0, "w": 0}}
  ]
}
with tempfile.NamedTemporaryFile('w', delete=False) as f:
    json.dump(cfg, f); config_path = f.name
test_cfg = planner.TestConfig(config_path)

# Plan: IK -> joint trajectory -> save
init_seed = planner.compute_init_joint_solution(limb, ik, test_cfg)
joint_wps = planner.prepare_joint_waypoints_with_recovery(
    limb, ik, joint_names, test_cfg, test_cfg.waypoints, initial_seed=init_seed)
traj = planner.build_timed_joint_space_trajectory(
    joint_wps, joint_names, planner.TIME_PER_SEGMENT, planner.TRAJ_RATE_HZ)
planner.save_trajectory_to_yaml(joint_names, traj, planner.OUTPUT_DIR + "/custom_traj.yaml")
planner.save_trajectory_to_yaml(joint_names, traj, output_dir + "/custom_traj.yaml")
print("Saved:", output_dir + "/custom_traj.yaml")
