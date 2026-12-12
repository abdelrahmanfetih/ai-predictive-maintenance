# AI Predictive Maintenance Platform

An end-to-end AI and MLOps platform for aircraft
engine Remaining Useful Life (RUL) prediction,
explainable machine learning, automated deployment,
and application monitoring.

## Project Overview

This project extends a bachelor thesis in time-series
analysis and explainable artificial intelligence into
a cloud-deployed MLOps application.

## Key Features

- LSTM and Transformer models using PyTorch
- Remaining Useful Life prediction
- SHAP and Integrated Gradients explanations
- Automated sensor data preprocessing
- MLflow experiment tracking and model registry
- FastAPI REST API with Swagger documentation
- Docker and Docker Compose
- Versioned model and dataset artifacts
- SHA-256 integrity verification
- Automated CI/CD with GitHub Actions
- GitHub Container Registry (GHCR)
- Microsoft Azure virtual machine deployment
- Passwordless Azure authentication using OIDC
- Deployment health checks and image rollback
- Prometheus metrics collection
- Grafana monitoring dashboards

## System Architecture

```mermaid
flowchart TD
    A[GitHub Repository] --> B[GitHub Actions CI]
    B --> C[Automated Tests]
    C --> D[GitHub Container Registry]
    D --> E[Azure VM Deployment]
    B -->|OIDC Authentication| E
    F[GitHub Releases] --> G[Versioned Artifacts]
    G --> H[MLflow Model Registry]
    E --> H
    E --> I[FastAPI]
    H --> I
    I --> J[Prometheus]
    J --> K[Grafana]
    L[SSH Tunnel] --> I
    L --> K
```

## Machine Learning

| Component | Configuration |
|---|---|
| Dataset | NASA C-MAPSS FD001 |
| Models | LSTM and Transformer |
| Framework | PyTorch |
| Input features | 16 |
| Sequence length | 30 cycles |
| RUL cap | 125 cycles |
| Explainability | SHAP and Integrated Gradients |

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Service information |
| GET | /health | Health check |
| GET | /models | Available models |
| POST | /predict | RUL prediction |
| POST | /predict/raw | Raw sensor prediction |
| POST | /explain | Model explanation |
| POST | /explain/raw | Raw sensor explanation |
| GET | /metrics | Prometheus metrics |

## Local Deployment

Prerequisites:

- Docker Engine
- Docker Compose
- Python 3
- Versioned FD001 artifact bundle

Download the artifact bundle from GitHub Releases.
Authentication is required while the repository is private.

```bash
./scripts/start.sh /path/to/fd001-artifacts-v1.0.0.tar.gz
```

Swagger: http://localhost:8001/docs

MLflow: http://localhost:5001

## Automated Testing

- 43 automated core and API integration tests
- Successful testing in local and cloud environments
- Dataset and model integrity verification
- Controlled image rollback test

## CI/CD Pipeline

1. Validate source code and configuration
2. Build the Docker image
3. Download and verify versioned artifacts
4. Initialize the model registry
5. Execute automated tests
6. Publish the tested image to GHCR
7. Authenticate to Azure using OIDC
8. Deploy by immutable image digest
9. Run health checks and integration tests
10. Restore the previous image if validation fails

Deployment is skipped when the Azure VM is not running.

## Monitoring

Prometheus collects application metrics.
Grafana visualizes:

- API availability
- Request throughput
- P95 response latency
- Server error rate
- API process memory usage
- API process CPU usage

## Cloud Infrastructure

| Resource | Configuration |
|---|---|
| Provider | Microsoft Azure |
| Region | Poland Central |
| VM | Standard B2as_v2 |
| CPU | 2 vCPUs |
| Memory | 8 GiB |
| Storage | 64 GiB Standard SSD |
| OS | Ubuntu 24.04 LTS |
| Deployment | Docker Compose |

## Security

- SSH public-key authentication
- Restricted SSH network access
- Loopback-only application ports
- SSH tunneling for dashboard access
- Azure RBAC with VM-scoped permissions
- OIDC federated authentication
- Temporary registry credentials
- Restricted environment-file permissions
- Secret files excluded from Git

## Project Limitations

This platform is a research and portfolio project,
not a certified production aviation system.

Deployment automation currently updates application
images. Infrastructure and monitoring configuration
changes require separate synchronization.

Rollback restores application images, not database
state. The security measures represent a basic
deployment hardening baseline, not a complete audit.

## Dataset Attribution

See [Dataset Attribution](docs/DATASET.md).

## Author

Abdelrahman Fetih

Computer Engineering - Software Engineering

University of Duisburg-Essen

Focus: Artificial Intelligence, Machine Learning,
MLOps, DevOps and Cloud Engineering.
