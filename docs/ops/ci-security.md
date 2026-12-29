# CI security checks (NFR-SEC-06)

These jobs are merged into `.github/workflows/ci.yml` (jobs `security` and `container`).
It adds a dependency audit, a license scan, an OpenAPI drift check and a container build plus image scan.
All of them run in CI, never on a developer machine.

```yaml
  security:
    runs-on: ubuntu-latest
    permissions: {contents: read}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with: {python-version: "3.12"}
      - name: Sync backend env
        working-directory: backend
        run: uv sync --frozen --extra dev
      - name: Python dependency audit (pip-audit, CI-only tool)
        working-directory: backend
        run: |
          uv export --frozen --no-dev --no-hashes -o /tmp/req.txt
          uvx pip-audit --strict -r /tmp/req.txt
      - name: Vulnerability scan wrapper (same result locally, advisory if pip-audit is absent)
        run: .venv/bin/python scripts/vuln_scan.py
      - name: License scan
        run: .venv/bin/python scripts/license_scan.py
      - name: OpenAPI document is up to date
        run: .venv/bin/python scripts/export_openapi.py --check
      - uses: actions/setup-node@v4
        with: {node-version: "22", cache: npm, cache-dependency-path: frontend/package-lock.json}
      - name: npm audit (production deps)
        working-directory: frontend
        run: npm ci --no-audit && npm audit --omit=dev --audit-level=high

  container:
    runs-on: ubuntu-latest
    needs: security
    permissions: {contents: read}
    steps:
      - uses: actions/checkout@v4
      - name: Build image
        run: docker build -f deploy/Dockerfile -t director-engine:ci .
      - name: Image scan (Trivy)
        uses: aquasecurity/trivy-action@0.28.0
        with:
          image-ref: director-engine:ci
          severity: CRITICAL,HIGH
          exit-code: "1"
          ignore-unfixed: true
```

## Policy

- Fail the build on HIGH or CRITICAL vulnerabilities that have a fix available. Record accepted
  exceptions, with a review date, in `licenses/register.csv` notes or a `.trivyignore` file.
- Every new dependency needs a `licenses/register.csv` row, which `test_license_scan` enforces.
- Secrets never go in the repo. Use GitHub environment secrets. Add a secret scanner such as
  gitleaks if the repository becomes public.
- `scripts/vuln_scan.py --strict` fails when pip-audit is missing. Use it in CI. Plain runs are
  advisory so that local machines never download anything.
