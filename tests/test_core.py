import numpy as np
import pandas as pd
import pytest

from src.predict import (
    PROJECT_ROOT,
    DATA_PATH,
    load_model,
    predict_rul
)

from src.evaluate import calculate_metrics

from src.preprocessing import (
    RULPreprocessor,
    RAW_COLUMNS
)


@pytest.fixture(scope="module")
def test_data():

    with np.load(DATA_PATH, allow_pickle=False) as data:
        return {
            "windows": data["X_test"],
            "engine_ids": data["test_engine_ids"]
        }


@pytest.fixture(scope="module")
def preprocessor():
    return RULPreprocessor()


@pytest.fixture(scope="module")
def raw_data():

    return pd.read_csv(
        PROJECT_ROOT / "data/raw/CMAPSSData/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS
    )


@pytest.fixture(scope="module")
def lstm_model():
    return load_model(model_name="lstm")


@pytest.mark.parametrize(
    "model_name, expected_prediction",
    [
        ("lstm", 112.3126),
        ("transformer", 108.8834)
    ]
)
def test_model_prediction(
    model_name,
    expected_prediction,
    test_data
):

    model = load_model(model_name=model_name)

    prediction = predict_rul(
        model,
        test_data["windows"][0]
    )

    assert np.isfinite(prediction)

    assert prediction == pytest.approx(
        expected_prediction,
        abs=0.001
    )


@pytest.mark.parametrize(
    "shape",
    [(20, 16), (30, 10), (1, 30, 16)]
)
def test_invalid_input_shape(lstm_model, shape):

    sample = np.zeros(shape, dtype=np.float32)

    with pytest.raises(ValueError):
        predict_rul(lstm_model, sample)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_invalid_input_values(
    lstm_model,
    invalid_value
):

    sample = np.zeros((30, 16), dtype=np.float32)
    sample[0, 0] = invalid_value

    with pytest.raises(ValueError):
        predict_rul(lstm_model, sample)


def test_unknown_model():

    with pytest.raises(ValueError):
        load_model(model_name="unknown")


def test_perfect_prediction_metrics():

    values = np.array([10.0, 20.0, 30.0])

    metrics = calculate_metrics(values, values)

    assert metrics["mae"] == 0
    assert metrics["rmse"] == 0
    assert metrics["nasa_score"] == 0


def test_known_prediction_errors():

    actual = np.array([100.0, 100.0])
    predicted = np.array([90.0, 110.0])

    metrics = calculate_metrics(actual, predicted)

    expected_score = (
        np.expm1(10 / 13) + np.expm1(10 / 10)
    )

    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["rmse"] == pytest.approx(10.0)

    assert metrics["nasa_score"] == pytest.approx(
        expected_score
    )


def test_preprocessing_consistency(
    preprocessor,
    raw_data,
    test_data
):

    windows = []

    for engine_id in test_data["engine_ids"]:

        engine = raw_data[
            raw_data["engine_id"] == engine_id
        ]

        windows.append(
            preprocessor.transform(engine)
        )

    windows = np.stack(windows)

    assert windows.shape == (100, 30, 16)
    assert windows.dtype == np.float32

    np.testing.assert_allclose(
        windows,
        test_data["windows"],
        rtol=1e-6,
        atol=1e-6
    )


def test_preprocessing_unsorted_cycles(
    preprocessor,
    raw_data
):

    engine = raw_data[raw_data["engine_id"] == 1]

    original = preprocessor.transform(engine)

    shuffled = preprocessor.transform(
        engine.sample(frac=1, random_state=42)
    )

    np.testing.assert_allclose(
        original,
        shuffled
    )


def test_insufficient_cycles(
    preprocessor,
    raw_data
):

    engine = raw_data[
        raw_data["engine_id"] == 1
    ].head(20)

    with pytest.raises(ValueError):
        preprocessor.transform(engine)


def test_missing_columns(
    preprocessor,
    raw_data
):

    engine = raw_data[
        raw_data["engine_id"] == 1
    ].drop(columns=["sensor_2"])

    with pytest.raises(ValueError):
        preprocessor.transform(engine)


def test_duplicate_cycles(
    preprocessor,
    raw_data
):

    engine = raw_data[
        raw_data["engine_id"] == 1
    ].copy()

    engine.iloc[
        1, engine.columns.get_loc("cycle")
    ] = engine.iloc[0]["cycle"]

    with pytest.raises(ValueError):
        preprocessor.transform(engine)


def test_multiple_engines(
    preprocessor,
    raw_data
):

    engine = raw_data[
        raw_data["engine_id"] == 1
    ].copy()

    engine.iloc[
        0, engine.columns.get_loc("engine_id")
    ] = 2

    with pytest.raises(ValueError):
        preprocessor.transform(engine)
