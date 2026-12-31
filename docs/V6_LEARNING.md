# V6 learning guide — deployment and MLOps

## Build-time vs serving-time
Training and inference have different requirements. A build step reconstructs the verified V4 development fit, checks its calibration and snapshot, and serializes a release plus manifest. Serving only reads this validated release. The runtime container does not contain the raw dataset, notebook or archived model artifact.

A SHA-256 checksum detects accidental corruption; it is not a cryptographic signature or protection against a malicious party who can replace both the artifact and manifest. The release ID is content-derived, and identical builds in the tested environment have identical IDs. Platform differences may require a fresh reproducibility check.

## Local serving workflow
```powershell
python -m gpa_predictor.release --output artifacts/release
python -m gpa_predictor.service --release artifacts/release
```
Visit http://127.0.0.1:8765. The development WSGI server requires no external packages. For the optional threaded Waitress server, install requirements-serve.txt and use --server waitress. The V5 dashboard retains its existing routes.

## Versioned API
- GET /healthz and /readyz: startup integrity verified and service running.
- GET /api/v1/model: release ID, dataset fingerprint and artifact checksum.
- GET /api/v1/research: aggregate, previously verified research summaries.
- POST /api/v1/predict: exactly nine fictional-profile inputs; point prediction, interval, contributions, release ID.
- GET /metrics: Prometheus-format aggregate request counts by fixed route and status, total processing duration, readiness.

No raw records, profiles or per-user telemetry are exported or stored. Logs omit request bodies. Health/readiness indicate artifact integrity and server availability, not model fairness or external validity.

## Container workflow
```powershell
docker compose config
docker compose up --build
```
Open http://127.0.0.1:8765. The multi-stage Dockerfile builds the release and uses a non-root runtime with Waitress; Compose binds the host port to loopback and uses a read-only filesystem. Stop with docker compose down.

The image requires access to the Python base image and PyPI. The local server and release tests do not require these external dependencies. The container is deliberately local-only. Do not publish it to the internet: authentication, TLS, authorization, operational review and an independently validated model are not included.

## Operational concepts
Build once, validate artifact integrity, serve the versioned artifact, and expose bounded metrics. V7 will extend these aggregate operational signals into data drift and quality monitoring. This is a portfolio research deployment, not a student decision aid.
