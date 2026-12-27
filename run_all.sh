#!/usr/bin/env bash
# One command: file the graded lines, study, score, then self-grade the ungraded lines. The script exits when the last step is done.
# usage: bash run_all.sh [steps] [learning rate]     (defaults 20000 and the saved rate)
set -e
STEPS=${1:-20000}
RATE=${2:-}
python3 attend.py grades
if [ -n "$RATE" ]; then
  python3 attend.py study "$STEPS" "$RATE"
else
  python3 attend.py study "$STEPS"
fi
python3 attend.py score
python3 attend.py selfgrade
echo "run_all finished"
