#!/usr/bin/env bash
# One command: file the graded lines, study, then score. The script exits when the last step is done.
# usage: bash run_all.sh [steps]     (default 20000)
set -e
STEPS=${1:-20000}
python3 attend.py grades
python3 attend.py study "$STEPS"
python3 attend.py score
echo "run_all finished"
