# One command: file the graded lines, study, then score. The script exits when the last step is done.
# usage: .\run_all.ps1 -Steps 20000     (default 20000)
param([int]$Steps = 20000)
python attend.py grades
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python attend.py study $Steps
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python attend.py score
Write-Host "run_all finished"
