#!/usr/bin/env python
from __future__ import print_function

# ---------------------------------------------------------------------------
# DESCRIPTION
# ---------------------------------------------------------------------------
DESCRIPTION = """
batch_run_tests_v001.py

Sequentially runs mov_ee_wps_v034_oscillation_nbug.py for a range of tests
in a dataset session directory. Each test is invoked via:

  rosrun rs_extractor2 mov_ee_wps_v034_oscillation_nbug.py --test_name test_NNN

When RUN_ALL_TESTS_IN_SESSION_ENABLED = True the script discovers every
test_* directory in the session folder automatically, ignoring TEST_RANGE_START
and TEST_RANGE_END.

All batch output (log file, per-test stdout captures) is written to a
batch_log/ subdirectory inside the session directory.

Prerequisites:
  - ROS environment must be sourced before running this script.
  - roscore must already be running.
  - The Baxter robot / simulation must be connected and enabled.
  - BYPASS_PROMPT_ENABLED must be True in v034 for unattended runs.

Usage examples:
  python batch_run_tests_v001.py
  python batch_run_tests_v001.py --session_dir /home/smerx/bags/dataset_session_002
  python batch_run_tests_v001.py --test_start 10 --test_end 50
  python batch_run_tests_v001.py --no_skip   # re-run already-completed tests
"""

import os
import sys
import subprocess
import datetime
import time
import argparse

# In Python2 `input()` evals the input; alias to raw_input to stay safe.
try:
    input = raw_input  # type: ignore
except NameError:
    pass

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
SESSION_NAME = "dataset_session_001"
SESSION_DIR  = "/home/smerx/bags/" + SESSION_NAME + "/"

# When True, every test_* directory found inside SESSION_DIR is queued
# automatically.  TEST_RANGE_START and TEST_RANGE_END are ignored.
# When False, only the numeric range [TEST_RANGE_START, TEST_RANGE_END] is run.
RUN_ALL_TESTS_IN_SESSION_ENABLED = True

TEST_PREFIX      = "test_"
TEST_RANGE_START = 1     # inclusive  (used only when RUN_ALL_TESTS_IN_SESSION_ENABLED = False)
TEST_RANGE_END   = 150   # inclusive  (used only when RUN_ALL_TESTS_IN_SESSION_ENABLED = False)

ROS_PKG    = "rs_extractor2"
ROS_SCRIPT = "mov_ee_wps_v034_oscillation_nbug.py"

# Seconds to wait between consecutive test runs.  Gives ROS time to fully
# shut down the previous node before the next one initialises.
INTER_TEST_SLEEP_SECS = 5.0

# If True, skip any test whose run directory already contains output files
# from a previous run.  Set False (or use --no_skip) to re-run everything.
SKIP_COMPLETED = True

# A test is considered completed when at least one rXXX subdirectory inside
# the test directory contains a file whose name ends with this suffix.
SKIP_COMPLETED_MARKER = "_joint_angles.csv"

# Maximum wall-clock seconds to allow for a single test before killing it.
# 0 = wait indefinitely.
SINGLE_TEST_TIMEOUT_SECS = 600  # 10 minutes

# All batch output is written inside this subdirectory of SESSION_DIR.
BATCH_LOG_DIR_NAME = "batch_log"

# Main batch log filename (written inside BATCH_LOG_DIR_NAME).
BATCH_LOG_FILENAME = "batch_run_log.txt"

# Per-test stdout is captured to a separate file inside BATCH_LOG_DIR_NAME.
# The filename is: <test_name>_stdout.txt
PER_TEST_STDOUT_ENABLED = True

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def make_test_name(idx):
    """Return zero-padded test name, e.g. 'test_042'."""
    return "%s%s" % (TEST_PREFIX, str(idx).zfill(3))


def discover_all_tests(session_dir, prefix):
    """Return a sorted list of test names by scanning session_dir for
    directories whose name starts with *prefix*."""
    entries = []
    try:
        for name in os.listdir(session_dir):
            if name.startswith(prefix) and os.path.isdir(os.path.join(session_dir, name)):
                entries.append(name)
    except OSError as exc:
        print("Error scanning session_dir: %s" % exc)
        sys.exit(1)
    return sorted(entries)


def test_dir_exists(session_dir, test_name):
    """Return True if the test directory exists inside session_dir."""
    return os.path.isdir(os.path.join(session_dir, test_name))


def test_is_completed(session_dir, test_name, marker=SKIP_COMPLETED_MARKER):
    """Return True when at least one run subdirectory in the test directory
    contains a file ending with *marker*."""
    test_dir = os.path.join(session_dir, test_name)
    if not os.path.isdir(test_dir):
        return False
    for entry in os.listdir(test_dir):
        run_dir = os.path.join(test_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        for fname in os.listdir(run_dir):
            if fname.endswith(marker):
                return True
    return False


def ensure_batch_log_dir(session_dir):
    """Create and return the batch_log directory path, creating it if needed."""
    batch_log_dir = os.path.join(session_dir, BATCH_LOG_DIR_NAME)
    if not os.path.isdir(batch_log_dir):
        os.makedirs(batch_log_dir)
    return batch_log_dir


def build_rosrun_cmd(pkg, script, session_dir, test_name):
    """Return the rosrun command list for subprocess."""
    return [
        "rosrun", pkg, script,
        "--testsession_dir", session_dir,
        "--test_name", test_name,
    ]


class Logger(object):
    """Tee output to both the console and a log file."""

    def __init__(self, log_path):
        self.log_path = log_path
        self._fh = open(log_path, "a")
        self._write_header()

    def _write_header(self):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._fh.write("\n" + "=" * 72 + "\n")
        self._fh.write("Batch run started: %s\n" % ts)
        self._fh.write("=" * 72 + "\n")
        self._fh.flush()

    def log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = "[%s] %s" % (ts, msg)
        print(line)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self):
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._fh.write("Batch run ended: %s\n" % ts)
        self._fh.close()


# ---------------------------------------------------------------------------
# CORE
# ---------------------------------------------------------------------------

def run_batch(session_dir, test_names, skip_completed, timeout_secs):
    batch_log_dir = ensure_batch_log_dir(session_dir)
    log_path = os.path.join(batch_log_dir, BATCH_LOG_FILENAME)
    logger = Logger(log_path)

    total = len(test_names)

    logger.log("Session dir       : %s" % session_dir)
    logger.log("Batch log dir     : %s" % batch_log_dir)
    logger.log("Tests queued      : %d" % total)
    logger.log("Skip completed    : %s  (marker='%s')" % (skip_completed, SKIP_COMPLETED_MARKER))
    logger.log("Timeout/test      : %s" % ("unlimited" if timeout_secs == 0 else "%ds" % timeout_secs))
    logger.log("Inter-test sleep  : %.1fs" % INTER_TEST_SLEEP_SECS)
    logger.log("Per-test stdout   : %s" % ("enabled" if PER_TEST_STDOUT_ENABLED else "disabled"))
    logger.log("Log file          : %s" % log_path)

    skipped = 0
    missing = 0
    failed  = 0
    passed  = 0

    for pos, test_name in enumerate(test_names):
        seq_label = "%d/%d" % (pos + 1, total)

        # --- directory existence check ---
        if not test_dir_exists(session_dir, test_name):
            logger.log("[%s] MISSING   %s  (directory not found, skipping)" % (seq_label, test_name))
            missing += 1
            continue

        # --- already-completed check ---
        if skip_completed and test_is_completed(session_dir, test_name):
            logger.log("[%s] SKIP      %s  (output files already present)" % (seq_label, test_name))
            skipped += 1
            continue

        # --- per-test stdout capture file ---
        if PER_TEST_STDOUT_ENABLED:
            stdout_path = os.path.join(batch_log_dir, "%s_stdout.txt" % test_name)
            stdout_fh = open(stdout_path, "w")
        else:
            stdout_path = None
            stdout_fh = None

        # --- build and log command ---
        cmd = build_rosrun_cmd(ROS_PKG, ROS_SCRIPT, session_dir, test_name)
        logger.log("[%s] START     %s  -> %s" % (seq_label, test_name, " ".join(cmd)))
        if stdout_path:
            logger.log("[%s]           stdout -> %s" % (seq_label, stdout_path))

        t_start = time.time()
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )

            timeout = timeout_secs if timeout_secs > 0 else None

            # Stream output line-by-line: console + batch log + per-test file.
            timed_out = False
            for raw_line in iter(proc.stdout.readline, b""):
                line = raw_line.rstrip(b"\n").decode("utf-8", errors="replace")
                elapsed = time.time() - t_start
                logger.log("  [%s] %s" % (test_name, line))
                if stdout_fh is not None:
                    stdout_fh.write(line + "\n")
                    stdout_fh.flush()
                if timeout is not None and elapsed > timeout:
                    logger.log("[%s] TIMEOUT   %s  (%.0fs elapsed, killing)" % (
                        seq_label, test_name, elapsed))
                    proc.kill()
                    timed_out = True
                    break

            proc.stdout.close()
            ret = proc.wait()
            elapsed = time.time() - t_start

            if timed_out:
                failed += 1
                logger.log("[%s] DONE      %s  returncode=killed  elapsed=%.1fs" % (
                    seq_label, test_name, elapsed))
            elif ret == 0:
                passed += 1
                logger.log("[%s] DONE      %s  returncode=0  elapsed=%.1fs" % (
                    seq_label, test_name, elapsed))
            else:
                failed += 1
                logger.log("[%s] FAILED    %s  returncode=%s  elapsed=%.1fs" % (
                    seq_label, test_name, ret, elapsed))

        except KeyboardInterrupt:
            logger.log("[%s] ABORTED   %s  (Ctrl+C)" % (seq_label, test_name))
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            if stdout_fh is not None:
                stdout_fh.close()
            break

        except Exception as exc:
            elapsed = time.time() - t_start
            failed += 1
            logger.log("[%s] ERROR     %s  exception=%s  elapsed=%.1fs" % (
                seq_label, test_name, exc, elapsed))

        finally:
            if stdout_fh is not None:
                try:
                    stdout_fh.close()
                except Exception:
                    pass

        # --- inter-test cooldown ---
        if INTER_TEST_SLEEP_SECS > 0 and pos < total - 1:
            logger.log("[%s] SLEEPING  %.1fs before next test..." % (seq_label, INTER_TEST_SLEEP_SECS))
            time.sleep(INTER_TEST_SLEEP_SECS)

    # --- summary ---
    logger.log("=" * 60)
    logger.log("BATCH SUMMARY")
    logger.log("  Total   : %d" % total)
    logger.log("  Passed  : %d" % passed)
    logger.log("  Failed  : %d" % failed)
    logger.log("  Skipped : %d" % skipped)
    logger.log("  Missing : %d" % missing)
    logger.log("=" * 60)
    logger.close()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--session_dir",
        default=SESSION_DIR,
        help="Path to the session directory containing test_NNN folders. "
             "Default: %s" % SESSION_DIR,
    )
    parser.add_argument(
        "--test_start",
        type=int,
        default=TEST_RANGE_START,
        help="First test index (inclusive). Used only when "
             "RUN_ALL_TESTS_IN_SESSION_ENABLED = False. Default: %d" % TEST_RANGE_START,
    )
    parser.add_argument(
        "--test_end",
        type=int,
        default=TEST_RANGE_END,
        help="Last test index (inclusive). Used only when "
             "RUN_ALL_TESTS_IN_SESSION_ENABLED = False. Default: %d" % TEST_RANGE_END,
    )
    parser.add_argument(
        "--no_skip",
        action="store_true",
        default=False,
        help="Re-run tests that already have output files (disables SKIP_COMPLETED).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=SINGLE_TEST_TIMEOUT_SECS,
        help="Max seconds per test before killing it. 0 = unlimited. "
             "Default: %d" % SINGLE_TEST_TIMEOUT_SECS,
    )
    args = parser.parse_args()

    if not os.path.isdir(args.session_dir):
        print("Error: session_dir not found: %s" % args.session_dir)
        sys.exit(1)

    # Build the ordered list of test names to run.
    if RUN_ALL_TESTS_IN_SESSION_ENABLED:
        test_names = discover_all_tests(args.session_dir, TEST_PREFIX)
        if not test_names:
            print("Error: no '%s*' directories found in %s" % (TEST_PREFIX, args.session_dir))
            sys.exit(1)
        print("RUN_ALL_TESTS_IN_SESSION_ENABLED: discovered %d tests (%s ... %s)" % (
            len(test_names), test_names[0], test_names[-1]))
    else:
        if args.test_start > args.test_end:
            print("Error: --test_start (%d) must be <= --test_end (%d)" % (
                args.test_start, args.test_end))
            sys.exit(1)
        test_names = [make_test_name(i) for i in range(args.test_start, args.test_end + 1)]
        print("Range mode: %s to %s (%d tests)" % (
            test_names[0], test_names[-1], len(test_names)))

    skip = SKIP_COMPLETED and not args.no_skip

    run_batch(
        session_dir=args.session_dir,
        test_names=test_names,
        skip_completed=skip,
        timeout_secs=args.timeout,
    )


if __name__ == "__main__":
    main()
