# QuantServe-8G | Training Watcher
# Run this script on your Windows host to watch for a training trigger
# from the Streamlit dashboard UI.
#
# Usage: .\watch_training.ps1
#
# When the dashboard's "Write Training Trigger File" button is clicked,
# it writes a .start_training flag to the project folder. This script
# detects it and launches the training Docker container automatically.

$ProjectDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$TriggerFile = Join-Path $ProjectDir ".start_training"

Write-Host "============================================" -ForegroundColor Cyan
Write-Host " QuantServe-8G | Training Watcher Active  " -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Watching for: $TriggerFile" -ForegroundColor Gray
Write-Host "Press Ctrl+C to stop.`n" -ForegroundColor Gray

while ($true) {
    if (Test-Path $TriggerFile) {
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Trigger detected! Removing flag..." -ForegroundColor Yellow
        Remove-Item $TriggerFile -Force

        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Launching training container..." -ForegroundColor Yellow
        Push-Location $ProjectDir

        # Run training - outputs go to runs/ and models/fine_tuned_lora/
        docker compose --profile train run --rm train

        Pop-Location
        Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Training complete! Adapter saved to models/fine_tuned_lora/" -ForegroundColor Green
        Write-Host "Refresh the Training tab in the dashboard to see the loss curve.`n" -ForegroundColor Cyan
    }
    Start-Sleep -Seconds 5
}
