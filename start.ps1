# Clean launcher for Project 7 Web UI (prevents stale processes on port 8000)
$ErrorActionPreference = "SilentlyContinue"
$Port = 8000

$Existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique

foreach ($ProcId in $Existing) {
    if ($ProcId -and $ProcId -gt 0) {
        Write-Host "Stopping existing listener PID $ProcId on port $Port..." -ForegroundColor Yellow
        Stop-Process -Id $ProcId -Force -ErrorAction SilentlyContinue
        Start-Sleep -Milliseconds 400
    }
}

$PythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "Launching Project 7 Web Server at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $PythonExe (Join-Path $PSScriptRoot "server.py")
