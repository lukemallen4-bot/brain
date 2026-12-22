<#
  install-python-vscode.ps1
  Installs Python, VS Code (if missing), and the VS Code Python extension.

  Usage (in PowerShell):
    powershell -ExecutionPolicy Bypass -File .\install-python-vscode.ps1
    powershell -ExecutionPolicy Bypass -File .\install-python-vscode.ps1 -PythonVersion 3.13
#>
param(
    [string]$PythonVersion = "3.14"
)

$ErrorActionPreference = "Stop"

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user    = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

# 1. Check for winget
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Write-Error "winget not found. Install 'App Installer' from the Microsoft Store, then re-run this script."
    exit 1
}

# 2. Install Python
Write-Host "`n==> Installing Python $PythonVersion..." -ForegroundColor Cyan
winget install --id "Python.Python.$PythonVersion" -e --scope user `
    --accept-package-agreements --accept-source-agreements
Update-SessionPath

# 3. Install VS Code if it isn't already there
if (-not (Get-Command code -ErrorAction SilentlyContinue)) {
    Write-Host "`n==> VS Code not found. Installing VS Code..." -ForegroundColor Cyan
    winget install --id Microsoft.VisualStudioCode -e --scope user `
        --accept-package-agreements --accept-source-agreements
    Update-SessionPath
} else {
    Write-Host "`n==> VS Code already installed." -ForegroundColor Green
}

# Fallback location for the 'code' command if PATH hasn't picked it up yet
$codeCmd = (Get-Command code -ErrorAction SilentlyContinue).Source
if (-not $codeCmd) {
    $candidate = Join-Path $env:LOCALAPPDATA "Programs\Microsoft VS Code\bin\code.cmd"
    if (Test-Path $candidate) { $codeCmd = $candidate }
}
if (-not $codeCmd) {
    Write-Error "Could not find the 'code' command. Open a new terminal and re-run the script."
    exit 1
}

# 4. Install the VS Code Python extensions
Write-Host "`n==> Installing VS Code Python extensions..." -ForegroundColor Cyan
& $codeCmd --install-extension ms-python.python --force          # Python (includes debugger)
& $codeCmd --install-extension ms-python.vscode-pylance --force  # IntelliSense / type checking

# 5. Upgrade pip
Write-Host "`n==> Upgrading pip..." -ForegroundColor Cyan
py -$PythonVersion -m pip install --upgrade pip

# 6. Verify
Write-Host "`n==> Done. Installed versions:" -ForegroundColor Green
py -$PythonVersion --version
py -$PythonVersion -m pip --version
& $codeCmd --list-extensions | Select-String "ms-python"

Write-Host "`nOpen VS Code, press Ctrl+Shift+P, run 'Python: Select Interpreter', and pick Python $PythonVersion." -ForegroundColor Yellow
Write-Host "If 'python' isn't recognised in an already-open terminal, close and reopen it." -ForegroundColor Yellow
