# start.ps1 - morning warm-up for the brain project

Write-Host "`n=== Pulling latest ===" -ForegroundColor Cyan
git pull

# 13b: file the g/b grades you made on your phone in rate.txt
Write-Host "`n=== Your grades ===" -ForegroundColor Cyan
python attend.py grades

Write-Host "`n=== Leftover changes ===" -ForegroundColor Cyan
git status --short

Write-Host "`n=== Last 5 commits ===" -ForegroundColor Cyan
git --no-pager log --oneline -5

Write-Host "`n=== Today's goal ===" -ForegroundColor Cyan
$today = Get-Date -Format 'yyyy-MM-dd'
$goal  = Get-Content goals.txt -ErrorAction SilentlyContinue |
         Where-Object { $_ -match "^${today}:\s*\S" } |
         Select-Object -Last 1

if ($goal) {
    Write-Host "Still on it: $($goal.Substring(12))"      # drop the 'yyyy-MM-dd: ' part
} else {
    do {
        $goal = (Read-Host "What's the one thing the brain learns today?").Trim()
    } while (-not $goal)                                  # Enter alone asks again
    Add-Content -Path "goals.txt" -Value "${today}: $goal"
}

Write-Host "`n=== Starting the brain ===" -ForegroundColor Cyan
python mind.py
