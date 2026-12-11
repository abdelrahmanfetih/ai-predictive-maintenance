import argparse

import numpy as np

from src.predict import DATA_PATH, load_model, predict_rul


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> dict[str, float]:
    """Calculate RUL evaluation metrics."""

    errors = y_pred - y_true

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "nasa_score": float(np.sum(
            np.expm1(
                np.where(
                    errors < 0,
                    -errors / 13,
                    errors / 10
                )
            )
        ))
    }


def evaluate_model(model_name: str = "lstm") -> dict:
    """Evaluate a trained RUL model."""

    model = load_model(model_name=model_name)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_raw = data["y_test_raw"]
        y_capped = data["y_test_capped"]

    predictions = np.array([
        predict_rul(model, sample)
        for sample in X_test
    ])

    return {
        "model": model_name.upper(),
        "dataset": "FD001",
        "test_engines": len(X_test),
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "capped": calculate_metrics(
            y_capped, predictions
        ),
        "uncapped": calculate_metrics(
            y_raw, predictions
        )
    }


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["lstm", "transformer"],
        default="lstm"
    )

    args = parser.parse_args()

    results = evaluate_model(args.model)

    print("Model:", results["model"])
    print("Dataset:", results["dataset"])
    print("Parameters:", results["parameters"])
    print("Test engines:", results["test_engines"])

    for target in ["capped", "uncapped"]:
        print(f"\n--- {target.upper()} ---")

        for metric, value in results[target].items():
            print(f"{metric.upper()}: {value:.4f}")


if __name__ == "__main__":
    main()
