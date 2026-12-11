# start.ps1 - morning warm-up for the brain project

Write-Host "`n=== Pulling latest ===" -ForegroundColor Cyan
git pull

Write-Host "`n=== Leftover changes ===" -ForegroundColor Cyan
git status --short

Write-Host "`n=== Last 5 commits ===" -ForegroundColor Cyan
git --no-pager log --oneline -5

Write-Host "`n=== Today's goal ===" -ForegroundColor Cyan
$goal = Read-Host "What's the one thing the brain learns today?"
Add-Content -Path "goals.txt" -Value "$(Get-Date -Format 'yyyy-MM-dd'): $goal"

Write-Host "`n=== Starting the brain ===" -ForegroundColor Cyan
python mind.py
