#!/usr/bin/env python

import cv2 as cv
import argparse
import os.path
import time

## NBUG
from pdb import set_trace as st

## config
FREQ = 30 # Hz
PERIOD = 1/FREQ

## argin parsing
parser = argparse.ArgumentParser(description="Read recorded depth stream and \
  display it.")
# Add argument taking input dir
parser.add_argument("-i", "--input", type=str, help="Path to depth directory")
# Parse the command line arguments to an object
args = parser.parse_args()
# Safety if no parameter have been given
if not args.input:
  print("No input paramater have been given.")
  print("For help type --help")
  exit()

indir = "/home/smerx/bagfiles/out/test01_2023-11-02_15-22/depth"
# indir = args.input
# indir = os.path.join(indir,)




# init cv window
cv.namedWindow("Depth Stream", cv.WINDOW_AUTOSIZE)
files = os.listdir(indir)
print("nbug001>>> file names: " + str(indir))
for f in files:
  time.sleep(PERIOD)
  # read frames
  fname = os.path.join(indir, f)
  print("nbug00XX2>>> file names: " + fname)

  st()
  dep = cv.imread(fname, cv.IMREAD_ANYDEPTH)
  cv.imshow("f", dep)
  k = cv.waitKey(0)
  if k == 27 or k == ord("c"):
    cv.destroyAllWindows()
    break
