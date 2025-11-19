#!/usr/bin/env python3

"""
Added examples/baxter_waypoint_planner.py, a configurable Baxter waypoint
planner that loads default or YAML poses, calls MoveIt’s IK service for each
waypoint, and stitches the resulting joint-space plans into a single trajectory
that can be repeated as needed.

Implemented joint-limit margin checks, Jacobian condition-number filtering for
singularity avoidance, and optional execution plus velocity/acceleration scaling
controls exposed through the command-line interface.

Waypoint-based MoveIt planning script for the Baxter arm.

run via:
python3 -m py_compile examples/baxter_waypoint_planner.py
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import rospy
import yaml
from geometry_msgs.msg import Pose
from moveit_commander import (
    MoveGroupCommander,
    PlanningSceneInterface,
    RobotCommander,
    roscpp_initialize,
    roscpp_shutdown,
)
from moveit_msgs.msg import RobotTrajectory
from moveit_msgs.srv import GetPositionIK, GetPositionIKRequest


@dataclass
class Waypoint:
    """Container for a pose waypoint."""

    position: Sequence[float]
    orientation: Sequence[float]

    def to_pose_msg(self) -> Pose:
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = self.position
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = self.orientation
        return pose


DEFAULT_WAYPOINTS = [
    Waypoint(position=(0.6, -0.2, 0.2), orientation=(0.0, 1.0, 0.0, 0.0)),
    Waypoint(position=(0.7, 0.0, 0.25), orientation=(0.0, 1.0, 0.0, 0.0)),
    Waypoint(position=(0.6, 0.2, 0.2), orientation=(0.0, 1.0, 0.0, 0.0)),
]


def _load_waypoints(path: str | None) -> List[Waypoint]:
    if not path:
        return DEFAULT_WAYPOINTS

    with open(path, "r", encoding="utf-8") as stream:
        raw_data = yaml.safe_load(stream)

    waypoints: List[Waypoint] = []
    for idx, entry in enumerate(raw_data):
        try:
            position = entry["position"]
            orientation = entry["orientation"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Waypoint #{idx} is missing required fields") from exc
        if len(position) != 3 or len(orientation) != 4:
            raise ValueError(f"Waypoint #{idx} has invalid dimensions")
        waypoints.append(Waypoint(tuple(position), tuple(orientation)))
    return waypoints


def _fetch_joint_limits(robot: RobotCommander, group: MoveGroupCommander) -> dict[str, tuple[float, float]]:
    limits = {}
    for name in group.get_active_joints():
        joint = robot.get_joint(name)
        lower, upper = joint.bounds()
        limits[name] = (lower, upper)
    return limits


def _near_joint_limit(joint_limits: dict[str, tuple[float, float]], joint_values: dict[str, float], margin: float) -> bool:
    for name, value in joint_values.items():
        lower, upper = joint_limits[name]
        if math.isinf(lower) or math.isinf(upper):
            continue
        if (value - lower) < margin or (upper - value) < margin:
            return True
    return False


def _jacobian_is_singular(group: MoveGroupCommander, joint_positions: Sequence[float], threshold: float) -> bool:
    try:
        jacobian = np.array(group.get_jacobian_matrix(list(joint_positions)))
    except RuntimeError:
        return True
    if jacobian.size == 0:
        return True
    condition_number = np.linalg.cond(jacobian)
    rospy.logdebug("Jacobian condition number: %.2f", condition_number)
    return condition_number > threshold


def _seed_from_state(group: MoveGroupCommander) -> dict[str, float]:
    joint_state = group.get_current_joint_values()
    return dict(zip(group.get_active_joints(), joint_state))


def _call_ik(
    ik_service: rospy.ServiceProxy,
    group: MoveGroupCommander,
    waypoint: Waypoint,
    seed_state: Dict[str, float],
    timeout: float,
) -> Dict[str, float]:
    joint_order = group.get_active_joints()
    request = GetPositionIKRequest()
    request.ik_request.group_name = group.get_name()
    request.ik_request.pose_stamped.header.frame_id = group.get_pose_reference_frame()
    request.ik_request.pose_stamped.pose = waypoint.to_pose_msg()
    request.ik_request.timeout = rospy.Duration(timeout)
    request.ik_request.attempts = 1
    request.ik_request.robot_state.joint_state.name = joint_order
    request.ik_request.robot_state.joint_state.position = [seed_state[name] for name in joint_order]
    response = ik_service(request)
    if response.error_code.val < 0:
        raise RuntimeError(f"IK solver failed with error code {response.error_code.val}")

    joint_state = response.solution.joint_state
    solution = {}
    for name in group.get_active_joints():
        if name in joint_state.name:
            idx = joint_state.name.index(name)
            solution[name] = joint_state.position[idx]
    if len(solution) != len(group.get_active_joints()):
        raise RuntimeError("IK solution missing joints")
    return solution


def _resolve_waypoint_joints(
    waypoint: Waypoint,
    group: MoveGroupCommander,
    ik_service: rospy.ServiceProxy,
    joint_limits: dict[str, tuple[float, float]],
    joint_margin: float,
    singularity_threshold: float,
    ik_timeout: float,
    ik_attempts: int,
    previous_solution: dict[str, float] | None,
) -> dict[str, float]:
    seed_state = previous_solution or _seed_from_state(group)
    for attempt in range(ik_attempts):
        try:
            joint_solution = _call_ik(ik_service, group, waypoint, seed_state, ik_timeout)
        except RuntimeError as exc:
            rospy.logwarn("IK attempt %d failed: %s", attempt + 1, exc)
            seed_state = {name: value + random.uniform(-0.05, 0.05) for name, value in seed_state.items()}
            continue

        if _near_joint_limit(joint_limits, joint_solution, joint_margin):
            rospy.logwarn("IK solution near joint limits (attempt %d)", attempt + 1)
            seed_state = {name: value + random.uniform(-0.05, 0.05) for name, value in seed_state.items()}
            continue

        joint_vector = [joint_solution[name] for name in group.get_active_joints()]
        if _jacobian_is_singular(group, joint_vector, singularity_threshold):
            rospy.logwarn("IK solution near singularity (attempt %d)", attempt + 1)
            seed_state = {name: value + random.uniform(-0.05, 0.05) for name, value in seed_state.items()}
            continue

        return joint_solution

    raise RuntimeError(f"Unable to find a valid IK solution for waypoint after {ik_attempts} attempts")


def _append_trajectory(base: RobotTrajectory | None, addition: RobotTrajectory) -> RobotTrajectory:
    new_traj = RobotTrajectory()
    new_traj.joint_trajectory.joint_names = addition.joint_trajectory.joint_names
    new_traj.joint_trajectory.points = []

    if base is not None and base.joint_trajectory.points:
        nory.joint_names
        new_traj.joint_trajectory.points = copy.deepcopy(base.joint_trajectory.points)
        offset = new_traj.joint_trajectory.points[-1].time_from_start
    else:
        offset = None

    for point in addition.joint_trajectory.points:
        new_point = copy.deepcopy(point)
        if offset is not None:
            new_point.time_from_start += offset
        new_traj.joint_trajectory.points.append(new_point)
    return new_traj


def _plan_to_joint_state(group: MoveGroupCommander, joint_solution: dict[str, float]) -> RobotTrajectory:
    group.set_joint_value_target(joint_solution)
    plan = group.plan()
    if isinstance(plan, tuple):
        success, trajectory, _, _ = plan
        if not success:
            raise RuntimeError("Planning failed")
        return trajectory
    if isinstance(plan, RobotTrajectory):
        if not plan.joint_trajectory.points:
            raise RuntimeError("Planner returned empty        success, trajectory, _, _ = plan
        if not success:
            raise RuntimeError("Planning failed")
        return trajectory
    if isinstance(plan, RobotTrajectory):
        if not plan.joint_trajectory.points:
            raise RuntimeError("Planner returned empty trajectory")
        return plan
    raise RuntimeError("Unexpected plan return type")


def plan_waypoints(
    group: MoveGroupCommander,
t_state(group, joint_solution)
            trajectory = _append_trajectory(trajectory, plan)
    assert trajectory is not None
    return trajectory


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Waypoint-based planner for Baxter using MoveIt")
    parser.add_argument("--waypoints", type=str, default=None, help="Path to a YAML file describing pose waypoints")
    parser.add_argument("--group", type=str, default="right_arm", help="MoveIt planning group name")
    parser.add_argument("--planner", type=str, default="RRTConnectkConfigDefault", help="Planner ID to use")
    parser.add_argument("--repeat", type=int, default=1, help="Number of times to repeat the full trajectory")
    parser.add_argument("--velocity-scale", type=float, default=0.3, help="Scaling factor for velocity (0-1)")
    parser.add_argument("--accel-scale", type=float, default=0.3, help="Scaling factor for acceleration (0-1)")
    parser.add_argument("--joint-margin", type=float, default=0.05, help="Margin (radians) to keep from joint limits")
    parser.add_argument("--singularity-threshold", type=float, default=150.0, help="Maximum Jacobian condition number")
    parser.add_argument("--ik-attempts", type=int, default=5, help="Number of IK attempts per waypoint")
    parser.add_argument("--ik-timeout", type=float, default=0.05, help="Timeout per IK call (seconds)")
    parser.add_argument("--execute", action="store_true", help="Execute the planned trajectory after planning")
    parser.add_argument("--ik-service", type=str, default="/compute_ik", help="Name of the MoveIt IK service")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = _parse_args(argv)

    roscpp_initialize(sys.argv)
    rospy.init_node("baxter_waypoint_planner", anonymous=True)

    robot = RobotCommander()
    PlanningSceneInterface()
    group = MoveGroupCommander(args.group)
    group.set_planner_id(args.planner)
    group.set_max_velocity_scaling_factor(args.velocity_scale)
    group.set_max_acceleration_scaling_factor(args.accel_scale)
    group.allow_replanning(True)

    joint_limits = _fetch_joint_limits(robot, group)
    waypoints = _load_waypoints(args.waypoints)
    ik_service = rospy.ServiceProxy(args.ik_service, GetPositionIK)
    ik_service.wait_for_service()

    joint_targets: List[dict[str, float]] = []
    prev_solution = None
    for waypoint in waypoints:
        solution = _resolve_waypoint_joints(
            waypoint,
            group,
            ik_service,
            joint_limits,
            args.joint_margin,
            args.singularity_threshold,
            args.ik_timeout,
            args.ik_attempts,
            prev_solution,
        )
        joint_targets.append(solution)
        prev_solution = solution

    trajectory = plan_waypoints(group, joint_targets, args.repeat)
    rospy.loginfo("Planned trajectory with %d points", len(trajectory.joint_trajectory.points))

    if args.execute:
        rospy.loginfo("Executing planned trajectory")
        group.execute(trajectory, wait=True)
        group.stop()
        group.clear_pose_targets()

    roscpp_shutdown()
    return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
