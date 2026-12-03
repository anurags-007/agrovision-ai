param(
    [switch]$KeepUp
)

$ErrorActionPreference = "Stop"

Write-Host "=== [1/4] Checking Docker CLI & Daemon ===" -ForegroundColor Cyan
docker info | Out-Null

Write-Host "=== [2/4] Building and starting Postgres 16, Redis 7, MinIO, Backend, and HTTPS Frontend ===" -ForegroundColor Cyan
docker compose config --quiet
docker compose up --build -d

try {
    Write-Host "=== [3/4] Waiting for backend healthcheck over TLS Nginx (https://localhost/api/health) ===" -ForegroundColor Cyan
    $healthy = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "https://localhost/api/health" -SkipCertificateCheck -UseBasicParsing -TimeoutSec 5
            if ($resp.StatusCode -eq 200) {
                $json = $resp.Content | ConvertFrom-Json
                Write-Host ($resp.Content)
                if ($json.database -eq "ok" -and $json.redis -eq "ok" -and $json.storage -eq "ok" -and $json.storage_backend -eq "minio") {
                    $healthy = $true
                    break
                }
            }
        } catch {
            Start-Sleep -Seconds 3
        }
    }
    if (-not $healthy) {
        throw "Timed out waiting for healthy Docker stack at https://localhost/api/health"
    }

    Write-Host "=== [4/4] Running Pytest inside live Docker backend container ===" -ForegroundColor Cyan
    docker compose exec -T backend pytest -v
    Write-Host "Docker E2E Verification PASSED!" -ForegroundColor Green
}
finally {
    if (-not $KeepUp) {
        docker compose down
    }
}
