import os
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec

from src.predict import DATA_PATH, MODEL_PATHS, load_model


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["lstm", "transformer"],
        required=True
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="MLflow evaluation run ID"
    )

    args = parser.parse_args()
    model_name = args.model

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )

    mlflow.set_experiment(
        "AI Predictive Maintenance - FD001"
    )

    run = mlflow.get_run(args.run_id)

    experiment = mlflow.get_experiment_by_name(
        "AI Predictive Maintenance - FD001"
    )

    if run.info.experiment_id != experiment.experiment_id:
        raise ValueError("Unexpected MLflow experiment")

    model_path = MODEL_PATHS[model_name]

    with TemporaryDirectory() as folder:

        checkpoint_path = mlflow.artifacts.download_artifacts(
            artifact_uri=(
                f"runs:/{args.run_id}/checkpoints/"
                f"{model_path.name}"
            ),
            dst_path=folder
        )

        local_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        artifact_hash = hashlib.sha256(
            Path(checkpoint_path).read_bytes()
        ).hexdigest()

        if local_hash != artifact_hash:
            raise RuntimeError("Checkpoint lineage mismatch")

    model = load_model(model_name=model_name)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        sample = data["X_test"][:1].astype(np.float32)

    input_tensor = torch.from_numpy(sample)

    with torch.inference_mode():
        original_prediction = model(input_tensor)

    signature = ModelSignature(
        inputs=Schema([
            TensorSpec(np.dtype("float32"), (1, 30, 16))
        ]),
        outputs=Schema([
            TensorSpec(np.dtype("float32"), (1, 1))
        ])
    )

    with mlflow.start_run(run_id=args.run_id):

        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name=f"{model_name}_rul_model",
            signature=signature,
            input_example=sample,
            serialization_format="pt2"
        )

        loaded_model = mlflow.pytorch.load_model(
            model_info.model_uri
        )

        with torch.inference_mode():
            loaded_prediction = loaded_model(input_tensor)

        torch.testing.assert_close(
            original_prediction,
            loaded_prediction,
            rtol=1e-4,
            atol=1e-4
        )

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=f"FD001-{model_name.upper()}"
        )

        print("\nModel registration successful")
        print("Name:", registered_model.name)
        print("Version:", registered_model.version)
        print("Model URI:", model_info.model_uri)
        print("Prediction:", loaded_prediction.item())
        print("Prediction consistency: PASSED")


if __name__ == "__main__":
    main()
