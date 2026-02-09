#!/usr/bin/env python3
"""Quick Baxter left arm joint limit checker.

Given a set of joint angles for the left arm, loads limits from
src/baxter_pykdl/scripts/baxter_urdf.xml and reports any violations.

Self-collision checking is left as a stub: a MoveIt/FCL collision
pipeline is needed to compute real collisions; the script just tells the
user that part is not implemented.

python3 baxter_joint_limit_check_v01.py left_s0=0.5 left_s1=0.1 left_e0=0 left_e1=1 left_w0=2 left_w1=0.5 left_w2=0









python3 baxter_joint_limit_check_v01.py  left_e0=1.787854608 left_e1=1.72726236 left_s0=-0.826048654 left_s1=-0.4360340389 left_w0=-2.297519725 left_w1=0.505063174 left_w2=0.663830185


"""

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional


LEFT_JOINT_ORDER = (
    "left_s0",
    "left_s1",
    "left_e0",
    "left_e1",
    "left_w0",
    "left_w1",
    "left_w2",
)





class Limits:
    def __init__(self, lower: float, upper: float, velocity: Optional[float], effort: Optional[float]):
        self.lower = lower
        self.upper = upper
        self.velocity = velocity
        self.effort = effort


def load_limits(urdf_path: Path) -> Dict[str, Limits]:
    """Parse the URDF once and collect joint limits for all left_* joints."""

    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    root = ET.parse(urdf_path).getroot()
    limits: Dict[str, Limits] = {}
    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        if not name.startswith("left_"):
            continue
        # Robustly find the <limit> child regardless of namespaces.
        limit_tag = None
        for child in joint:
            if child.tag.split("}")[-1] == "limit":
                limit_tag = child
                break
        if limit_tag is None:
            continue
        lower = float(limit_tag.attrib.get("lower", "nan"))
        upper = float(limit_tag.attrib.get("upper", "nan"))
        vel = limit_tag.attrib.get("velocity")
        eff = limit_tag.attrib.get("effort")
        limits[name] = Limits(
            lower=lower,
            upper=upper,
            velocity=float(vel) if vel is not None else None,
            effort=float(eff) if eff is not None else None,
        )
    return limits


def parse_joint_values(pairs: Iterable[str], use_degrees: bool) -> Dict[str, float]:
    joints: Dict[str, float] = {}
    for token in pairs:
        if "=" not in token:
            raise ValueError(f"Joint spec must be name=value, got: {token}")
        name, value = token.split("=", 1)
        try:
            val = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid value for {name}: {value}") from exc
        if use_degrees:
            val = math.radians(val)
        joints[name] = val
    return joints


def check_limits(joints: Dict[str, float], limits: Dict[str, Limits]) -> Dict[str, str]:
    violations: Dict[str, str] = {}
    for name, val in joints.items():
        if name not in limits:
            violations[name] = "limit not found in URDF"
            continue
        lim = limits[name]
        if val < lim.lower:
            violations[name] = f"{val:.4f} < lower {lim.lower:.4f}"
        elif val > lim.upper:
            violations[name] = f"{val:.4f} > upper {lim.upper:.4f}"
    return violations


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Check Baxter left arm joint angles against URDF limits.")
    parser.add_argument(
        "joints",
        nargs="*",
        help="Joint values as name=value. Default units radians unless --deg",
    )
    parser.add_argument(
        "--deg",
        action="store_true",
        help="Interpret provided joint values in degrees instead of radians.",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "baxter_pykdl/scripts/baxter_urdf.xml",
        help="Path to baxter URDF (defaults to repository copy).",
    )
    parser.add_argument(
        "--check-self-collision",
        action="store_true",
        help="Reserved flag; only reports that collision checking is not implemented in this standalone script.",
    )

    args = parser.parse_args(argv)

    try:
        limits = load_limits(args.urdf)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if not args.joints:
        parser.error("provide joint values, e.g. left_s0=0.5 left_s1=0.1 ...")

    try:
        joints = parse_joint_values(args.joints, use_degrees=args.deg)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    violations = check_limits(joints, limits)

    print("Checked joints:")
    for name in LEFT_JOINT_ORDER:
        if name in joints:
            val = joints[name]
            print(f"  {name}: {val:.4f} rad ({math.degrees(val):.2f} deg)")
    for name in sorted(set(joints) - set(LEFT_JOINT_ORDER)):
        print(f"  {name}: {joints[name]:.4f} rad")

    if violations:
        print("\nJoint limit violations:")
        for name, msg in violations.items():
            print(f"  {name}: {msg}")
    else:
        print("\nNo joint limit violations detected.")

    if args.check_self_collision:
        print(
            "\nSelf-collision check: not implemented. "
            "Use MoveIt/FCL or a collision library with the URDF+SRDF to compute collisions."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
