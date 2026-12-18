$ErrorActionPreference = 'Stop'

if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    throw 'Windows Package Manager (winget) is not installed or is not available on PATH.'
}

winget install --id OpenSCAD.OpenSCAD --exact --source winget `
    --accept-source-agreements --accept-package-agreements

if ($LASTEXITCODE -ne 0) {
    throw "OpenSCAD installation failed with exit code $LASTEXITCODE."
}

Write-Host 'OpenSCAD installed successfully.'
