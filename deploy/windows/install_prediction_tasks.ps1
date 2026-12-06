$ErrorActionPreference = "Stop"

$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Python virtual environment not found at $Python. Create .venv and run pip install -e . first."
}

$Symbols = @("BTCUSDT", "ETHUSDT", "SOLUSDT")
$ModelVersions = @()
foreach ($Symbol in $Symbols) {
    $Pointer = Join-Path $ProjectDir "models\$($Symbol)__latest.json"
    if (-not (Test-Path $Pointer)) {
        throw "Frozen model pointer not found: $Pointer. Run crypto-quant research first."
    }
    $ManifestPointer = Get-Content $Pointer -Raw | ConvertFrom-Json
    if (-not $ManifestPointer.model_version) {
        throw "Model version missing in $Pointer."
    }
    $ModelVersions += [string]$ManifestPointer.model_version
}
$UniqueVersions = @($ModelVersions | Select-Object -Unique)
if ($UniqueVersions.Count -ne 1) {
    throw "BTC, ETH and SOL do not point to the same model_version. Retrain all three symbols together before installing the task."
}
$ModelVersion = $UniqueVersions[0]

$User = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$Settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -MultipleInstances IgnoreNew
$Principal = New-ScheduledTaskPrincipal -UserId $User -LogonType Interactive -RunLevel Highest

$PredictAction = New-ScheduledTaskAction -Execute $Python -Argument "-m crypto_quant.cli predict --symbols BTC/USDT ETH/USDT SOL/USDT --model-version $ModelVersion --db results/predictions.sqlite" -WorkingDirectory $ProjectDir
$PredictTrigger = New-ScheduledTaskTrigger -AtLogOn -User $User
Register-ScheduledTask -TaskName "CryptoQuantLab-Predict" -Action $PredictAction -Trigger $PredictTrigger -Settings $Settings -Principal $Principal -Force | Out-Null
Start-ScheduledTask -TaskName "CryptoQuantLab-Predict"

$ReportAction = New-ScheduledTaskAction -Execute $Python -Argument "-m crypto_quant.cli report --db results/predictions.sqlite --output results/forward_report.json" -WorkingDirectory $ProjectDir
$ReportTrigger = New-ScheduledTaskTrigger -Daily -At "00:10"
$ReportSettings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
Register-ScheduledTask -TaskName "CryptoQuantLab-Daily-Report" -Action $ReportAction -Trigger $ReportTrigger -Settings $ReportSettings -Principal $Principal -Force | Out-Null

Write-Host "Installed and started CryptoQuantLab-Predict using frozen model version: $ModelVersion"
Write-Host "Installed daily report task: CryptoQuantLab-Daily-Report."
Write-Host "SQLite ledger: $ProjectDir\results\predictions.sqlite"
