$ErrorActionPreference = "Stop"

$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Python virtual environment not found at $Python. Create .venv and run pip install -e . first."
}

$User = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -MultipleInstances IgnoreNew
$Principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Highest

$PredictAction = New-ScheduledTaskAction -Execute $Python -Argument "-m crypto_quant.cli predict --symbols BTC/USDT ETH/USDT SOL/USDT --db results/predictions.sqlite" -WorkingDirectory $ProjectDir
$PredictTrigger = New-ScheduledTaskTrigger -AtLogOn -User $User
Register-ScheduledTask -TaskName "CryptoQuantLab-Predict" -Action $PredictAction -Trigger $PredictTrigger -Settings $Settings -Principal $Principal -Force | Out-Null
Start-ScheduledTask -TaskName "CryptoQuantLab-Predict"

$ReportAction = New-ScheduledTaskAction -Execute $Python -Argument "-m crypto_quant.cli report --db results/predictions.sqlite --output results/forward_report.json" -WorkingDirectory $ProjectDir
$ReportTrigger = New-ScheduledTaskTrigger -Daily -At "00:10"
$ReportSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "CryptoQuantLab-Daily-Report" -Action $ReportAction -Trigger $ReportTrigger -Settings $ReportSettings -Principal $Principal -Force | Out-Null

Write-Host "Installed and started CryptoQuantLab-Predict."
Write-Host "Installed daily report task: CryptoQuantLab-Daily-Report."
Write-Host "SQLite ledger: $ProjectDir\results\predictions.sqlite"
