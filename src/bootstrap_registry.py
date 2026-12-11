import hashlib
import os
import subprocess
import sys

from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient

from src.predict import PROJECT_ROOT, DATA_PATH, MODEL_PATHS


EXPERIMENT_NAME = "AI Predictive Maintenance - FD001"


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def execute_module(module, *args):

    subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=PROJECT_ROOT,
        check=True
    )


def verify_registered_model(
    client, versions, model_name, model_hash, experiment_id
):

    if len(versions) != 1 or str(versions[0].version) != "1":
        raise RuntimeError(
            f"Unexpected registry versions: {model_name}"
        )

    version = versions[0]

    if version.status != "READY" or not version.run_id:
        raise RuntimeError(
            f"Registered model is not ready: {model_name}"
        )

    run = client.get_run(version.run_id)

    if run.info.experiment_id != experiment_id:
        raise RuntimeError("Experiment lineage mismatch")

    if run.data.params.get("model_sha256") != model_hash:
        raise RuntimeError("Registered model hash mismatch")

    artifact_uri = (
        f"runs:/{version.run_id}/checkpoints/"
        f"{MODEL_PATHS[model_name].name}"
    )

    with TemporaryDirectory() as folder:

        checkpoint = mlflow.artifacts.download_artifacts(
            artifact_uri=artifact_uri,
            dst_path=folder
        )

        if sha256(checkpoint) != model_hash:
            raise RuntimeError("Checkpoint integrity mismatch")

    print("Registered model:", version.name)
    print("Version:", version.version)
    print("Run ID:", version.run_id)
    print("Integrity: PASSED")


def bootstrap_model(client, experiment, model_name):

    registered_name = f"FD001-{model_name.upper()}"

    model_hash = sha256(MODEL_PATHS[model_name])

    print(f"\n--- {registered_name} ---")

    versions = client.search_model_versions(
        filter_string=f"name = '{registered_name}'"
    )

    if versions:

        verify_registered_model(
            client,
            versions,
            model_name,
            model_hash,
            experiment.experiment_id
        )

        print("Already registered — skipping")
        return

    run_filter = (
        f"params.model = '{model_name.upper()}' AND "
        f"params.model_sha256 = '{model_hash}' AND "
        "attributes.status = 'FINISHED'"
    )

    def find_runs():

        return client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=run_filter,
            order_by=["attributes.start_time DESC"],
            max_results=1
        )

    runs = find_runs()

    if not runs:

        print("Creating evaluation run")

        execute_module(
            "src.track_experiment",
            "--model",
            model_name
        )

        runs = find_runs()

    if not runs:
        raise RuntimeError("Evaluation run not found")

    run_id = runs[0].info.run_id

    print("Evaluation run:", run_id)

    execute_module(
        "src.register_model",
        "--model",
        model_name,
        "--run-id",
        run_id
    )

    versions = client.search_model_versions(
        filter_string=f"name = '{registered_name}'"
    )

    verify_registered_model(
        client,
        versions,
        model_name,
        model_hash,
        experiment.experiment_id
    )


def main():

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required")

    mlflow.set_tracking_uri(tracking_uri)

    required_files = [
        DATA_PATH,
        PROJECT_ROOT / "results/experiment_manifest.json",
        *MODEL_PATHS.values()
    ]

    for path in required_files:

        if not path.is_file():
            raise FileNotFoundError(path)

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    if not experiment.artifact_location.startswith(
        "mlflow-artifacts:/"
    ):
        raise RuntimeError("Portable artifact storage required")

    client = MlflowClient()

    print("--- MODEL REGISTRY BOOTSTRAP ---")
    print("Tracking URI:", tracking_uri)
    print("Artifact location:", experiment.artifact_location)

    for model_name in MODEL_PATHS:

        bootstrap_model(
            client,
            experiment,
            model_name
        )

    print("\nMODEL REGISTRY BOOTSTRAP: SUCCESS")


if __name__ == "__main__":
    main()
