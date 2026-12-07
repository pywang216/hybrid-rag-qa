param([string]$Python = "python", [int]$Port = 8000)
$ErrorActionPreference = "Stop"
foreach ($name in "OPENAI_API_KEY", "RAG_TOKEN", "RAG_DB", "RAG_VERSION", "RAG_WEIGHTS") {
    if ([string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))) {
        throw "Missing environment variable $name"
    }
}
$env:RAG_DB = (Resolve-Path -LiteralPath $env:RAG_DB).Path
$env:RAG_WEIGHTS = (Resolve-Path -LiteralPath $env:RAG_WEIGHTS).Path
Push-Location $PSScriptRoot
try {
    & $Python -B -m uvicorn service_api:app --host 127.0.0.1 --port $Port --workers 1 --no-access-log
    if ($LASTEXITCODE -ne 0) { throw "Service exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
