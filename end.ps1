# end.ps1 - save everything the brain did and push it to GitHub in one go

Set-Location $PSScriptRoot

# The brain rewrites its files while it runs, so it has to be stopped first
$running = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" |
           Where-Object { $_.CommandLine -match 'mind\.py' }
if ($running) {
    Write-Host "The brain is still running. Type 'quit' in its window, then run end.ps1 again." -ForegroundColor Yellow
    exit 1
}

# 13a: fresh thoughts for you to grade on your phone (rate.txt), pushed with everything else
Write-Host "`n=== New thoughts to grade ===" -ForegroundColor Cyan
python attend.py think 0300

Write-Host "`n=== What changed ===" -ForegroundColor Cyan
git status --short
if (-not (git status --porcelain)) {
    Write-Host "Nothing new to save." -ForegroundColor Green
    exit 0
}

# Name the commit by date and time of day: "2026-12-12 evening dump"
$hour = (Get-Date).Hour
$part = if ($hour -lt 12) { "morning" } elseif ($hour -lt 17) { "afternoon" } else { "evening" }
$message = "$(Get-Date -Format 'yyyy-MM-dd') $part dump"

Write-Host "`n=== Saving: $message ===" -ForegroundColor Cyan
git add -A
git commit -q -m $message

# Pick up anything committed from the phone (like answers.txt) before pushing
Write-Host "`n=== Syncing with GitHub ===" -ForegroundColor Cyan
git pull --no-rebase --no-edit
if ($LASTEXITCODE -ne 0) {
    Write-Host "GitHub has changes that clash with yours. Nothing was pushed - ask Claude to help merge." -ForegroundColor Red
    exit 1
}
git push
if ($LASTEXITCODE -ne 0) {
    Write-Host "Push failed - nothing lost, your commit is saved locally. Try end.ps1 again." -ForegroundColor Red
    exit 1
}

Write-Host "`n=== Questions waiting for you ===" -ForegroundColor Cyan
Get-Content answers.txt | Select-Object -Skip 1
Write-Host "`nPushed. Answer them on GitHub any time; start.ps1 brings the answers home." -ForegroundColor Green
