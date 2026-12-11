import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import mlflow
import numpy as np
import shap
import torch

from captum.attr import IntegratedGradients
from mlflow import MlflowClient

from src.predict import (
    DATA_PATH,
    MODEL_PATHS,
    load_model,
    predict_rul
)

from src.preprocessing import METADATA_PATH


class ExplainabilityService:
    """Generate local explanations for registered RUL models."""

    def __init__(self, registered_models):

        self.registered_models = registered_models
        self.models = {}
        self.source_run_ids = {}
        self.ig_explainers = {}
        self.shap_explainers = {}
        self.lock = Lock()

        with open(METADATA_PATH, encoding="utf-8") as file:
            metadata = json.load(file)

        self.feature_names = metadata["feature_columns"]

        with np.load(DATA_PATH, allow_pickle=False) as data:

            X_train = torch.from_numpy(
                data["X_train"]
            ).float()

            test_sample = data["X_test"][0]

        generator = torch.Generator().manual_seed(42)

        indices = torch.randperm(
            len(X_train),
            generator=generator
        )[:100]

        self.background = X_train[indices]

        client = MlflowClient()

        for name in registered_models:

            version = client.get_model_version(
                name=f"FD001-{name.upper()}",
                version="1"
            )

            if not version.run_id:
                raise RuntimeError(
                    f"Missing model lineage: {name}"
                )

            self.source_run_ids[name] = version.run_id

            artifact_uri = (
                f"runs:/{version.run_id}/checkpoints/"
                f"{MODEL_PATHS[name].name}"
            )

            with TemporaryDirectory() as folder:

                checkpoint_path = mlflow.artifacts.download_artifacts(
                    artifact_uri=artifact_uri,
                    dst_path=folder
                )

                model = load_model(
                    model_path=Path(checkpoint_path),
                    model_name=name
                )

            self.models[name] = model

            self.ig_explainers[name] = IntegratedGradients(
                model
            )

            self.shap_explainers[name] = shap.GradientExplainer(
                model,
                self.background
            )

            self.verify_prediction(name, test_sample)

            print(f"XAI model ready: {name} | Version 1")

    def verify_prediction(self, model_name, sample):

        eager_prediction = predict_rul(
            self.models[model_name],
            sample
        )

        registered_prediction = predict_rul(
            self.registered_models[model_name],
            sample
        )

        if not (
            np.isfinite(eager_prediction)
            and np.isfinite(registered_prediction)
            and np.isclose(
                eager_prediction,
                registered_prediction,
                rtol=0,
                atol=0.001
            )
        ):
            raise RuntimeError(
                f"Prediction mismatch: {model_name}"
            )

        return registered_prediction

    def explain(self, model_name, sample, method="ig"):

        sample = np.asarray(sample, dtype=np.float32)

        if sample.shape != (30, 16):
            raise ValueError("Expected shape (30, 16)")

        if not np.isfinite(sample).all():
            raise ValueError("Invalid input values")

        tensor = torch.from_numpy(sample).unsqueeze(0)

        delta = None

        with self.lock, torch.enable_grad():

            prediction = self.verify_prediction(
                model_name,
                sample
            )

            if method == "ig":

                attribution, convergence_delta = (
                    self.ig_explainers[model_name].attribute(
                        tensor,
                        baselines=torch.zeros_like(tensor),
                        n_steps=50,
                        return_convergence_delta=True
                    )
                )

                values = attribution.detach().numpy()[0]

                delta = float(convergence_delta.item())

            elif method == "shap":

                random_state = np.random.get_state()

                try:
                    shap_values = (
                        self.shap_explainers[model_name]
                        .shap_values(
                            tensor,
                            nsamples=200,
                            rseed=42
                        )
                    )
                finally:
                    np.random.set_state(random_state)

                values = np.asarray(shap_values)[0, :, :, 0]

            else:
                raise ValueError(f"Unknown method: {method}")

        if values.shape != (30, 16):
            raise RuntimeError("Unexpected attribution shape")

        if not np.isfinite(values).all():
            raise RuntimeError("Invalid attribution values")

        if delta is not None and not np.isfinite(delta):
            raise RuntimeError("Invalid convergence delta")

        importance = np.abs(values).mean(axis=0)

        total = importance.sum()

        percentages = (
            importance / total * 100
            if total > 0
            else np.zeros_like(importance)
        )

        signed_contribution = values.sum(axis=0)

        order = np.argsort(-importance)

        features = [
            {
                "feature": self.feature_names[i],
                "mean_absolute_attribution": float(importance[i]),
                "importance_percent": float(percentages[i]),
                "signed_contribution": float(signed_contribution[i])
            }
            for i in order
        ]

        return {
            "model": model_name,
            "model_version": "1",
            "source_run_id": self.source_run_ids[model_name],
            "method": method,
            "predicted_rul": round(prediction, 4),
            "unit": "cycles",
            "convergence_delta": delta,
            "feature_importance": features
        }
