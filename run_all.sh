#!/usr/bin/env bash
# One command: file the graded lines, study, score, then think up new lines and self-grade them. The script exits when the last step is done.
# usage: bash run_all.sh [steps] [learning rate] [new lines to think up]     (defaults 20000, the saved rate, 200)
set -e
STEPS=${1:-20000}
RATE=${2:-}
THINK=${3:-200}
python3 attend.py grades
if [ -n "$RATE" ]; then
  python3 attend.py study "$STEPS" "$RATE"
else
  python3 attend.py study "$STEPS"
fi
python3 attend.py score
python3 attend.py think "$THINK"
python3 attend.py selfgrade
echo "run_all finished"
