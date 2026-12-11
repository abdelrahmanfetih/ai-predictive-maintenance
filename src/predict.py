from pathlib import Path

import numpy as np
import torch

from src.models import LSTMModel, TransformerRULModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "results/models/lstm_fd001_window30.pth"
)

TRANSFORMER_MODEL_PATH = (
    PROJECT_ROOT
    / "results/models/transformer_fd001_window30.pth"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data/processed/fd001_window30.npz"
)

MODEL_PATHS = {
    "lstm": MODEL_PATH,
    "transformer": TRANSFORMER_MODEL_PATH
}


def load_model(
    model_path: Path | None = None,
    *,
    model_name: str = "lstm"
) -> LSTMModel | TransformerRULModel:
    """Load a trained RUL model."""

    if model_name not in MODEL_PATHS:
        raise ValueError(f"Unknown model: {model_name}")

    if model_path is None:
        model_path = MODEL_PATHS[model_name]

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    if model_name == "lstm":

        model = LSTMModel(
            input_size=checkpoint["input_size"],
            hidden_size=checkpoint["hidden_size"],
            num_layers=checkpoint["num_layers"]
        )

    else:

        model = TransformerRULModel(
            input_size=checkpoint["input_size"],
            window_length=checkpoint["window_length"],
            d_model=checkpoint["d_model"],
            nhead=checkpoint["nhead"],
            num_layers=checkpoint["num_layers"],
            dim_feedforward=checkpoint["dim_feedforward"],
            dropout=checkpoint["dropout"]
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model


def predict_rul(
    model: LSTMModel | TransformerRULModel,
    sample: np.ndarray
) -> float:
    """Predict RUL from one preprocessed sensor window."""

    sample = np.asarray(sample, dtype=np.float32)

    if sample.shape != (30, 16):
        raise ValueError(
            f"Expected shape (30, 16), got {sample.shape}"
        )

    if not np.isfinite(sample).all():
        raise ValueError("Input contains NaN or infinity")

    input_tensor = torch.from_numpy(sample).unsqueeze(0)

    with torch.inference_mode():
        prediction = model(input_tensor).item()

    return float(prediction)


def main() -> None:

    with np.load(DATA_PATH, allow_pickle=False) as data:
        sample = data["X_test"][0]
        true_rul = data["y_test_capped"][0].item()

    print(f"Actual RUL: {true_rul:.2f} cycles")

    for model_name in MODEL_PATHS:

        model = load_model(model_name=model_name)

        prediction = predict_rul(model, sample)

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"\n--- {model_name.upper()} ---")
        print(f"Parameters: {parameters:,}")
        print(f"Predicted RUL: {prediction:.2f} cycles")
        print(f"Absolute error: {abs(prediction - true_rul):.2f}")


if __name__ == "__main__":
    main()
