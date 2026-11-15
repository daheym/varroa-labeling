$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$frontend = Join-Path $PSScriptRoot 'frontend'

if (-not (Test-Path -LiteralPath $python)) {
    throw 'Python environment missing. Run the one-time setup in README.md first.'
}
if (-not (Test-Path -LiteralPath (Join-Path $frontend 'node_modules'))) {
    throw 'Frontend dependencies missing. Run npm install in frontend first.'
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    throw 'npm is not available. Install Node.js and reopen PowerShell first.'
}

# Encode commands so repository paths with spaces or apostrophes work correctly.
$rootLiteral = $PSScriptRoot.Replace("'", "''")
$commands = @(
    "Set-Location -LiteralPath '$rootLiteral'; & '.\.venv\Scripts\python.exe' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000",
    "Set-Location -LiteralPath '$rootLiteral\frontend'; npm.cmd run dev"
)

foreach ($command in $commands) {
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
    Start-Process powershell.exe -ArgumentList '-NoProfile', '-NoExit', '-EncodedCommand', $encoded
}

Write-Host 'Servers launched in separate terminals. Open http://127.0.0.1:5173 once Vite is ready.'
Write-Host 'Press Ctrl+C in each server terminal to stop it.'
