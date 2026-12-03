.PHONY: verify verify-docker test-backend test-frontend load-test

verify:
	powershell -ExecutionPolicy Bypass -File scripts/verify_all.ps1

verify-docker:
	powershell -ExecutionPolicy Bypass -File scripts/verify_all.ps1 -Docker

test-backend:
	pytest -v

test-frontend:
	cd frontend && npm test && npm run build

load-test:
	python scripts/load_test.py
