# Vet, test and build dist/infer-hub.exe. Works in Windows PowerShell 5.1 and PowerShell 7.
# Usage: scripts/build.ps1 [-SkipTests] [-Version X]
param([switch]$SkipTests, [string]$Version)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$go = Get-Command go -ErrorAction SilentlyContinue
if ($go) { $go = $go.Source } else { $go = "C:\Program Files\Go\bin\go.exe" }
if (-not (Test-Path $go)) { throw "go not found (install with: winget install GoLang.Go)" }

if (-not $Version) {
  $Version = (& git describe --tags --always --dirty 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $Version) { $Version = "dev" }
}
$Version = $Version -replace '^v(?=\d)', ''  # tag v1.2.3 -> 1.2.3 (the UI and logs add their own "v")

function Invoke-Go {
  & $go @args
  if ($LASTEXITCODE -ne 0) { throw "go $($args -join ' ') failed ($LASTEXITCODE)" }
}

Invoke-Go vet ./...
if (-not $SkipTests) { Invoke-Go test ./... }
New-Item -ItemType Directory -Force dist | Out-Null
Invoke-Go build -trimpath -ldflags "-s -w -H=windowsgui -X main.version=$Version" -o dist/infer-hub.exe ./cmd/infer-hub
Write-Host "built dist/infer-hub.exe ($Version)"
