import os
import argparse
import hashlib
import platform

import mlflow
import numpy as np
import torch

from src.evaluate import evaluate_model
from src.predict import PROJECT_ROOT, MODEL_PATHS


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["lstm", "transformer"],
        default="lstm"
    )

    args = parser.parse_args()

    model_name = args.model
    model_path = MODEL_PATHS[model_name]

    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )

    mlflow.set_experiment(
        "AI Predictive Maintenance - FD001"
    )

    with mlflow.start_run(
        run_name=f"{model_name.upper()}-Baseline-Evaluation"
    ) as run:

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        config = {
            key: value
            for key, value in checkpoint.items()
            if key != "model_state_dict"
        }

        results = evaluate_model(model_name)

        mlflow.log_params(config)

        mlflow.log_params({
            "model": model_name.upper(),
            "dataset": "FD001",
            "device": "cpu",
            "rul_cap": 125,
            "test_engines": results["test_engines"],
            "model_parameters": results["parameters"],
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "model_sha256": hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()
        })

        for target in ["capped", "uncapped"]:

            metrics = {
                f"{target}_{name}": value
                for name, value in results[target].items()
            }

            mlflow.log_metrics(metrics)

            print(f"\n--- {target.upper()} ---")

            for name, value in metrics.items():
                print(f"{name}: {value:.4f}")

        mlflow.log_artifact(
            str(model_path),
            artifact_path="checkpoints"
        )

        mlflow.log_artifact(
            str(PROJECT_ROOT / "results/experiment_manifest.json"),
            artifact_path="metadata"
        )

        mlflow.set_tags({
            "project_type": "Predictive Maintenance",
            "run_type": "evaluation",
            "model_source": "Bachelor Thesis"
        })

        print("\nMLflow tracking successful")
        print("Model:", model_name.upper())
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
