param(
    [switch]$Docker
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

Write-Host "=== AgroVision AI Full Verification ===" -ForegroundColor Green

if ($Docker) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Error "Docker CLI is not installed on this host. Run without -Docker for local verification, or install Docker Desktop first."
        exit 1
    }
    Write-Host "[1/5] Building and starting PostgreSQL 16 + Backend + Frontend..."
    docker compose up --build -d
    Write-Host "[2/5] Waiting for backend health endpoint..."
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $h = Invoke-RestMethod -Uri "http://localhost:8000/api/health" -TimeoutSec 3
            if ($h.database -eq "ok") { break }
        } catch {}
        Start-Sleep -Seconds 2
    }
    Write-Host "[3/5] Running Alembic migrations & Pytest inside backend container against PostgreSQL 16..."
    docker compose exec -T backend alembic -c backend/alembic.ini upgrade head
    docker compose exec -T backend pytest -v
    Write-Host "[4/5] Verifying container restart persistence..."
    docker compose restart backend
    Start-Sleep -Seconds 4
    $h2 = Invoke-RestMethod -Uri "http://localhost:8000/api/health" -TimeoutSec 5
    Write-Host "Health after restart: $($h2 | ConvertTo-Json -Compress)"
    Write-Host "[5/5] Running Playwright E2E suite against http://localhost ..."
    Set-Location "$RootDir\frontend"
    $env:PLAYWRIGHT_BASE_URL = "http://localhost"
    npx playwright test
    exit $LASTEXITCODE
}

Write-Host "[1/4] Verifying Alembic migration on temporary SQLite DB..."
$tempDb = Join-Path $RootDir "verify_alembic_tmp.db"
if (Test-Path $tempDb) { Remove-Item $tempDb -Force }
$env:DATABASE_URL = "sqlite:///$($tempDb -replace '\\','/')"
.\.venv\Scripts\alembic.exe -c backend/alembic.ini upgrade head
$alembicExit = $LASTEXITCODE
if (Test-Path $tempDb) { Remove-Item $tempDb -Force }
Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue
if ($alembicExit -ne 0) { exit $alembicExit }

Write-Host "[2/4] Running Pytest suite..."
.\.venv\Scripts\python.exe -m pytest -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Running Frontend Vitest & Production Build..."
Set-Location "$RootDir\frontend"
npm test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/4] Running Playwright E2E suite..."
npx playwright test
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
