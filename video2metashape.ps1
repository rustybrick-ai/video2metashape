# video2metashape.ps1 -- Windows (PowerShell) wrapper. UNTESTED on Windows (developed on Linux).
# Needs Docker Desktop with the WSL2 backend and NVIDIA GPU support (see README, "Windows").
#
#   .\video2metashape.ps1 -Video C:\videos\walk.mp4 [-Out C:\videos\walk_metashape] [-Frontend droid|sfm]
#                         [-Device auto|cuda|cpu] [-- other video2metashape options, e.g. --overlap 0.8]
#
# Same pipeline as the Linux bash wrapper: frontend "droid" = our SfM (self-calibration) ->
# DROID-SLAM poses -> hybrid back-end -> Metashape folder; "sfm" = our SfM only.
param(
    [Parameter(Mandatory = $true)][string]$Video,
    [string]$Out = "",
    [ValidateSet("droid", "sfm")][string]$Frontend = "droid",
    [ValidateSet("auto", "cuda", "cpu")][string]$Device = "auto",
    [string]$Image = "video2metashape:latest",
    [string]$DroidImage = "video2metashape-droid:latest",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"

$inFile = (Resolve-Path -LiteralPath $Video).Path
$inDir = Split-Path -Parent $inFile
$name = Split-Path -Leaf $inFile
if (-not $Out) { $Out = Join-Path (Get-Location) ([IO.Path]::GetFileNameWithoutExtension($name) + "_metashape") }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$outDir = (Resolve-Path -LiteralPath $Out).Path
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

# Docker Desktop accepts Windows paths (drive letters, spaces) in -v when each -v value is one argument.
$base = @("run", "--rm", "--shm-size", "8g", "-v", "${inDir}:/in:ro", "-v", "${outDir}:/out",
          "-v", "$(Join-Path $here 'v2m'):/opt/v2m/v2m:ro")
if ($Device -ne "cpu") { $base += @("--gpus", "all") }
$extra = @(); if ($Rest) { $extra = $Rest | Where-Object { $_ -ne "--" } }

function Invoke-Docker([string[]]$a) {
    Write-Host "docker $($a -join ' ')"
    & docker @a
    if ($LASTEXITCODE -ne 0) { throw "docker failed with exit code $LASTEXITCODE" }
}

if ($Frontend -eq "sfm") {
    Invoke-Docker ($base + @($Image, "/in/$name", "--out", "/out", "--device", $Device) + $extra)
    exit 0
}
Invoke-Docker ($base + @($Image, "/in/$name", "--out", "/out/sfm", "--device", $Device) + $extra)
Invoke-Docker ($base + @("--entrypoint", "python3", $Image, "-m", "v2m.droidprep", "/in/$name", "/out"))
Invoke-Docker ($base + @("-e", "DROID_MAP=0", $DroidImage, "mono", "/out/droid/seq", "/out/droid/run"))
Invoke-Docker ($base + @("--entrypoint", "python3", $Image, "-m", "v2m.hybrid", "/out", "--device", $Device))
Write-Host "output: $outDir"
