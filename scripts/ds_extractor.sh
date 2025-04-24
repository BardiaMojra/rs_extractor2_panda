#!/usr/bin/env bash
###############################################################################
# extract_and_play.sh
# Walk through every *.bag file in a directory, launch extractor, then play bag.
#
# Usage:
#   ./extract_and_play.sh              # uses current directory
#   ./extract_and_play.sh -d /path/to/bags
#
# Requirements:
#   * roscore running (or use `roslaunch`/`rosrun` that starts it)
#   * ROS environment sourced (`source /opt/ros/<distro>/setup.bash` etc.)
###############################################################################

set -euo pipefail

BAG_DIR="."   # default directory

# --- Parse optional -d <directory> argument ----------------------------------
while getopts ":d:" opt; do
  case "${opt}" in
    d) BAG_DIR="${OPTARG}" ;;
    *) echo "Usage: $0 [-d /path/to/bags]"; exit 1 ;;
  esac
done
shift $((OPTIND-1))

# --- Sanity checks -----------------------------------------------------------
if [[ ! -d "${BAG_DIR}" ]]; then
  echo "Directory '${BAG_DIR}' does not exist." >&2
  exit 1
fi

shopt -s nullglob   # avoid literal *.bag if none exist
bag_files=("${BAG_DIR}"/*.bag)

if (( ${#bag_files[@]} == 0 )); then
  echo "No .bag files found in ${BAG_DIR}." >&2
  exit 0
fi

# --- Main loop ---------------------------------------------------------------
for bag_path in "${bag_files[@]}"; do
  bag_file=$(basename "${bag_path}")            # e.g. test_001_fc-bc_r001.bag
  base_name="${bag_file%.bag}"                  # strip extension

  echo "==============================================="
  echo "Processing ${bag_file}"
  echo "  → Launching extractor with test_ID=${base_name}"
  echo "  → Will play bag at 0.1× real‑time afterwards"
  echo "-----------------------------------------------"

  # 1. Launch extractor (blocking)
  roslaunch rs_extractor2 ds_episode_extractor.launch test_ID:="${base_name}"

  # 2. Play the bag (blocking)
  rosbag play -r 0.1 "${bag_path}"

  echo "Finished ${bag_file}"
done

echo "All bag files processed."
