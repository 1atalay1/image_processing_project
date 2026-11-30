<#
.SYNOPSIS
  Builds, analyzes or tests the Android app.

.DESCRIPTION
  On Windows the Dart analyzer and compiler (and parts of the Android build) fail when the project path contains
  non-ASCII characters, for example Turkish letters. This script mirrors the app sources into an ASCII-only work folder,
  runs Flutter there and copies the APK back into mobile\dist\.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1                      # release APK
  powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command test        # unit and widget tests
  powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command integration -Device emulator-5554

  # The same device tests with little free memory: build the test APK with the emulator closed, then start it and run
  powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command itest-apk
  powershell -ExecutionPolicy Bypass -File .\mobile\build_apk.ps1 -Command itest-run -Device emulator-5554
#>
param(
    [ValidateSet("apk", "analyze", "test", "integration", "itest-apk", "itest-run")]
    [string]$Command = "apk",
    [switch]$SplitPerAbi,
    [string]$Device = "",
    [string]$WorkDir = "$env:LOCALAPPDATA\skin_lesion_app_build",
    [string]$Flutter = "flutter"
)
$ErrorActionPreference = "Stop"
$source = $PSScriptRoot

if (-not (Get-Command $Flutter -ErrorAction SilentlyContinue)) {
    throw "Flutter was not found. Pass -Flutter C:\path\to\flutter\bin\flutter.bat"
}
if ($WorkDir -match '[^\x00-\x7F]') { throw "Choose a -WorkDir without non-ASCII characters." }

# Only ever mirror into our own work folder (mirroring deletes files that are not in the sources).
$marker = Join-Path $WorkDir ".skin_lesion_build"
if ((Test-Path $WorkDir) -and -not (Test-Path $marker) -and (Get-ChildItem -Force $WorkDir | Select-Object -First 1)) {
    throw "$WorkDir exists and was not created by this script; choose another -WorkDir."
}
New-Item -ItemType Directory -Force $WorkDir | Out-Null
if (-not (Test-Path $marker)) { New-Item -ItemType File $marker | Out-Null }
robocopy $source $WorkDir /MIR /XD build .dart_tool .gradle .idea dist /XF local.properties .skin_lesion_build /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "Copying the sources failed (robocopy exit code $LASTEXITCODE)." }

function Invoke-Flutter {
    # Windows PowerShell 5.1 would turn Flutter's messages on stderr into errors; the exit code decides instead.
    $ErrorActionPreference = "Continue"
    & $Flutter @args
    if ($LASTEXITCODE -ne 0) { throw "flutter $($args -join ' ') failed with exit code $LASTEXITCODE" }
}

$hasModel = Test-Path (Join-Path $source "assets\model\skin_lesion.onnx")
Push-Location $WorkDir
try {
    Invoke-Flutter pub get
    switch ($Command) {
        "analyze" { Invoke-Flutter analyze }
        "test" { Invoke-Flutter test }
        "integration" {
            if (-not $hasModel) { throw "No model in assets\model; see README.md." }
            if ($Device) { Invoke-Flutter test integration_test -d $Device } else { Invoke-Flutter test integration_test }
        }
        "itest-apk" {
            if (-not $hasModel) { throw "No model in assets\model; see README.md." }
            Invoke-Flutter build apk --debug --target=integration_test/app_test.dart
        }
        "itest-run" {
            $testApk = "build\app\outputs\flutter-apk\app-debug.apk"
            if (-not (Test-Path $testApk)) { throw "Run -Command itest-apk first." }
            $driveArgs = @("drive", "--driver=test_driver/integration_test.dart", "--target=integration_test/app_test.dart",
                "--use-application-binary=$testApk")
            if ($Device) { $driveArgs += @("-d", $Device) }
            Invoke-Flutter @driveArgs
        }
        "apk" {
            if (-not $hasModel) {
                Write-Warning "No model in assets\model: the app will only explain how to add one (see README.md)."
            }
            if ($SplitPerAbi) { Invoke-Flutter build apk --release --split-per-abi } else { Invoke-Flutter build apk --release }
            $dist = Join-Path $source "dist"
            New-Item -ItemType Directory -Force $dist | Out-Null
            Get-ChildItem "build\app\outputs\flutter-apk\*release.apk" | ForEach-Object {
                $name = $_.Name -replace '^app-', 'skin-lesion-classifier-'
                Copy-Item $_.FullName (Join-Path $dist $name) -Force
                Write-Host ("APK: {0} ({1:N1} MB)" -f (Join-Path $dist $name), ($_.Length / 1MB))
            }
        }
    }
}
finally {
    Pop-Location
}
