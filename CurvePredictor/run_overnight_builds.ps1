# Builds the four historical tables one after another (about 5 hours in total).
# Every table has Mode 1, Mode 2, Mode 1+ and Mode 2+ (the builder's default --modes).
# Cutoff dates every 10 trading days (weekly: every 4 weeks); one random group per size N.
# Run from the CurvePredictor folder:   .\run_overnight_builds.ps1
# Each build writes artifacts/history/<name>.csv, a .json summary and a .log file.
# An existing table is skipped, so the script can be started again after a stop.
# Uses 5 of the 8 CPU cores, so the app and other work stay usable meanwhile.

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$python = ".\.venv\Scripts\python.exe"
$workers = 5

$builds = @(
    @{ Name = "history_industries12_daily";  Args = "--source industries --intervals 1d --stride 10 --portfolio-sizes 4,6,8,all --portfolios 1 --barriers -5:-25:5" },
    @{ Name = "history_industries12_weekly"; Args = "--source industries --intervals 1wk --stride 20 --portfolio-sizes 4,6,8,all --portfolios 1 --barriers -10:-50:10" },
    @{ Name = "history_industries47_daily";  Args = "--source industries49 --intervals 1d --stride 10 --portfolio-sizes 5,10,25,all --portfolios 1 --barriers -5:-25:5" },
    @{ Name = "history_sizebm95_daily";      Args = "--source size-bm100 --intervals 1d --stride 10 --portfolio-sizes 10,25,50,all --portfolios 1 --barriers -5:-25:5" }
)

foreach ($build in $builds) {
    $csv = "artifacts\history\$($build.Name).csv"
    $log = "artifacts\history\$($build.Name).log"
    if (Test-Path $csv) {
        Write-Host "Skipping $($build.Name): $csv already exists."
        continue
    }
    Write-Host "$(Get-Date -Format 'HH:mm') Starting $($build.Name) (progress in $log)"
    $arguments = "build_history_dataset.py $($build.Args) --workers $workers --output $csv"
    $process = Start-Process -FilePath $python -ArgumentList $arguments -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError "$log.progress"
    if ($process.ExitCode -eq 0) {
        Write-Host "$(Get-Date -Format 'HH:mm') Finished $($build.Name)"
    } else {
        Write-Host "$(Get-Date -Format 'HH:mm') $($build.Name) FAILED (exit code $($process.ExitCode)); see $log and $log.progress"
    }
}
Write-Host "$(Get-Date -Format 'HH:mm') All builds done."
