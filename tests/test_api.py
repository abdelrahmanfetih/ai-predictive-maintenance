import os
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import requests

from src.predict import PROJECT_ROOT, DATA_PATH
from src.preprocessing import RAW_COLUMNS


BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_API_TESTS") != "1",
    reason="Live API integration tests are disabled"
)


@pytest.fixture(scope="module")
def session():

    with requests.Session() as client:
        yield client


@pytest.fixture(scope="module")
def processed_sample():

    with np.load(DATA_PATH, allow_pickle=False) as data:
        return data["X_test"][0].tolist()


@pytest.fixture(scope="module")
def raw_sample():

    data = pd.read_csv(
        PROJECT_ROOT / "data/raw/CMAPSSData/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS
    )

    return data[
        data["engine_id"] == 1
    ].to_numpy().tolist()


def post(session, endpoint, payload, expected=200):

    response = session.post(
        BASE_URL + endpoint,
        json=payload,
        timeout=120
    )

    assert response.status_code == expected, response.text[:1000]

    return response.json()


@pytest.mark.parametrize(
    "endpoint",
    ["/", "/health", "/models"]
)
def test_get_endpoints(session, endpoint):

    response = session.get(
        BASE_URL + endpoint,
        timeout=30
    )

    assert response.status_code == 200

    result = response.json()

    if endpoint == "/health":

        assert result["status"] == "healthy"

        assert set(result["loaded_models"]) == {
            "lstm", "transformer"
        }

    elif endpoint == "/models":

        assert result["lstm"]["version"] == "1"
        assert result["transformer"]["version"] == "1"

    else:
        assert result["version"] == "1.0.0"


@pytest.mark.parametrize(
    "model, expected",
    [
        ("lstm", 112.3126),
        ("transformer", 108.8834)
    ]
)
def test_prediction_consistency(
    session,
    processed_sample,
    raw_sample,
    model,
    expected
):

    for endpoint, sample in [
        ("/predict", processed_sample),
        ("/predict/raw", raw_sample)
    ]:

        result = post(
            session,
            endpoint,
            {
                "model": model,
                "sensor_data": sample
            }
        )

        assert result["model"] == model
        assert result["model_version"] == "1"
        assert result["unit"] == "cycles"

        assert result["predicted_rul"] == pytest.approx(
            expected,
            abs=0.001
        )


@pytest.mark.parametrize(
    "case",
    [
        "missing_data",
        "invalid_model",
        "invalid_window",
        "invalid_features",
        "invalid_type"
    ]
)
def test_invalid_processed_input(
    session,
    processed_sample,
    case
):

    payload = {
        "model": "lstm",
        "sensor_data": deepcopy(processed_sample)
    }

    if case == "missing_data":
        payload.pop("sensor_data")

    elif case == "invalid_model":
        payload["model"] = "unknown"

    elif case == "invalid_window":
        payload["sensor_data"] = processed_sample[:20]

    elif case == "invalid_features":
        payload["sensor_data"] = [
            row[:10] for row in processed_sample
        ]

    elif case == "invalid_type":
        payload["sensor_data"][0][0] = "invalid"

    post(session, "/predict", payload, expected=422)


@pytest.mark.parametrize(
    "case",
    [
        "insufficient_cycles",
        "invalid_columns",
        "multiple_engines",
        "duplicate_cycles",
        "missing_cycle",
        "fractional_cycle",
        "invalid_engine_id"
    ]
)
def test_invalid_raw_input(session, raw_sample, case):

    rows = deepcopy(raw_sample)

    if case == "insufficient_cycles":
        rows = rows[:20]

    elif case == "invalid_columns":
        rows = [row[:20] for row in rows]

    elif case == "multiple_engines":
        rows[0][0] = 2

    elif case == "duplicate_cycles":
        rows[1][1] = rows[0][1]

    elif case == "missing_cycle":
        rows.pop(1)

    elif case == "fractional_cycle":
        rows[0][1] = 1.5

    elif case == "invalid_engine_id":
        for row in rows:
            row[0] = -1

    post(
        session,
        "/predict/raw",
        {
            "model": "transformer",
            "sensor_data": rows
        },
        expected=422
    )


def test_unsorted_raw_input(session, raw_sample):

    result = post(
        session,
        "/predict/raw",
        {
            "model": "transformer",
            "sensor_data": raw_sample[::-1]
        }
    )

    assert result["predicted_rul"] == pytest.approx(
        108.8834,
        abs=0.001
    )


@pytest.mark.parametrize("model", ["lstm", "transformer"])
@pytest.mark.parametrize("method", ["ig", "shap"])
def test_explanation_consistency(
    session,
    processed_sample,
    raw_sample,
    model,
    method
):

    results = []

    for endpoint, sample in [
        ("/explain", processed_sample),
        ("/explain/raw", raw_sample)
    ]:

        result = post(
            session,
            endpoint,
            {
                "model": model,
                "method": method,
                "sensor_data": sample
            }
        )

        assert result["model"] == model
        assert result["model_version"] == "1"
        assert result["method"] == method

        features = result["feature_importance"]

        assert len(features) == 16

        names = [f["feature"] for f in features]
        assert len(set(names)) == 16

        importance = np.array([
            f["mean_absolute_attribution"]
            for f in features
        ])

        assert np.isfinite(importance).all()
        assert np.all(importance >= 0)
        assert np.all(np.diff(importance) <= 0)

        assert sum(
            f["importance_percent"] for f in features
        ) == pytest.approx(100, abs=0.001)

        if method == "ig":
            assert np.isfinite(result["convergence_delta"])
        else:
            assert result["convergence_delta"] is None

        results.append(result)

    first, second = results

    assert first["predicted_rul"] == pytest.approx(
        second["predicted_rul"],
        abs=0.001
    )

    first_features = {
        f["feature"]: f["mean_absolute_attribution"]
        for f in first["feature_importance"]
    }

    second_features = {
        f["feature"]: f["mean_absolute_attribution"]
        for f in second["feature_importance"]
    }

    assert first_features.keys() == second_features.keys()

    for name in first_features:

        np.testing.assert_allclose(
            first_features[name],
            second_features[name],
            rtol=1e-4,
            atol=1e-5
        )


@pytest.mark.parametrize(
    "endpoint",
    ["/explain", "/explain/raw"]
)
@pytest.mark.parametrize(
    "case",
    ["invalid_method", "missing_data"]
)
def test_invalid_explanation(
    session,
    processed_sample,
    raw_sample,
    endpoint,
    case
):

    payload = {
        "model": "transformer",
        "method": "ig",
        "sensor_data": (
            raw_sample
            if endpoint.endswith("/raw")
            else processed_sample
        )
    }

    if case == "invalid_method":
        payload["method"] = "unknown"

    else:
        payload.pop("sensor_data")

    post(session, endpoint, payload, expected=422)
