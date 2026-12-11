import argparse
import json
import random
import time

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from src.preprocessing import RAW_COLUMNS
from src.predict import PROJECT_ROOT, DATA_PATH


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000"
    )

    args = parser.parse_args()
    base_url = args.url.rstrip("/")

    raw_data = pd.read_csv(
        PROJECT_ROOT / "data/raw/CMAPSSData/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=RAW_COLUMNS
    )

    raw_sample = raw_data[
        raw_data["engine_id"] == 1
    ].to_numpy().tolist()

    with np.load(DATA_PATH, allow_pickle=False) as data:
        processed_sample = data["X_test"][0].tolist()

    cases = {}

    for model in ["lstm", "transformer"]:

        for input_type, sample in [
            ("processed", processed_sample),
            ("raw", raw_sample)
        ]:

            suffix = "/raw" if input_type == "raw" else ""

            cases[(model, input_type, "predict")] = (
                "/predict" + suffix,
                {"model": model, "sensor_data": sample},
                100
            )

            for method in ["ig", "shap"]:

                cases[(model, input_type, method)] = (
                    "/explain" + suffix,
                    {
                        "model": model,
                        "method": method,
                        "sensor_data": sample
                    },
                    50
                )

    timings = {key: [] for key in cases}

    with requests.Session() as session:

        def execute(key):

            endpoint, payload, _ = cases[key]

            start = time.perf_counter()

            response = session.post(
                base_url + endpoint,
                json=payload,
                timeout=120
            )

            response.raise_for_status()
            result = response.json()

            elapsed = (time.perf_counter() - start) * 1000

            assert result["model"] == key[0]
            assert result["model_version"] == "1"
            assert np.isfinite(result["predicted_rul"])

            if key[2] != "predict":
                assert result["method"] == key[2]
                assert len(result["feature_importance"]) == 16

            return elapsed

        print("Starting warm-up...")

        for key in cases:
            for _ in range(5):
                execute(key)

        schedule = [
            key
            for key, (_, _, count) in cases.items()
            for _ in range(count)
        ]

        random.Random(42).shuffle(schedule)

        print("Warm-up completed")
        print("Benchmark requests:", len(schedule))

        for index, key in enumerate(schedule, start=1):

            timings[key].append(execute(key))

            if index % 100 == 0:
                print(f"Completed: {index}/{len(schedule)}")

    results = []

    for key, values in timings.items():

        values = np.asarray(values)

        result = {
            "model": key[0],
            "input_type": key[1],
            "operation": key[2],
            "requests": len(values),
            "mean_ms": float(values.mean()),
            "min_ms": float(values.min()),
            "max_ms": float(values.max()),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
            "serial_requests_per_second": float(
                1000 / values.mean()
            )
        }

        results.append(result)

    table = pd.DataFrame(results)

    print("\n--- BENCHMARK RESULTS ---\n")
    print(table.round(2).to_string(index=False))

    output_dir = PROJECT_ROOT / "results/benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = output_dir / f"api_benchmark_{timestamp}.json"

    report = {
        "timestamp_utc": timestamp,
        "base_url": base_url,
        "concurrency": 1,
        "warmup_per_case": 5,
        "total_requests": len(schedule),
        "results": results
    }

    output_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nBenchmark successful")
    print("Results saved:", output_file)


if __name__ == "__main__":
    main()
