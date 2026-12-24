"""Trusted CPU worker. Receives train and one authorized evaluation partition."""
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path


def atomic_json(name, value):
    temporary = Path("." + name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(value, output, sort_keys=True, allow_nan=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(name)
    directory = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def predict(strategy, features, train, test):
    labels = [row["y"] for row in train]
    if strategy == "train_mean":
        return [statistics.fmean(labels)] * len(test)
    if strategy == "linear_ols":
        feature = features[0]
        values = [row["x"][feature] for row in train]
        mean_x, mean_y = statistics.fmean(values), statistics.fmean(labels)
        variance = sum((x - mean_x) ** 2 for x in values)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(values, labels)) / variance if variance else 0
        return [mean_y + slope * (row["x"][feature] - mean_x) for row in test]
    if strategy == "train_majority":
        return [int(sum(labels) > len(labels) / 2)] * len(test)
    if strategy == "nearest_centroid":
        by_class = [[row["x"] for row in train if row["y"] == label] for label in (0, 1)]
        centers = [[statistics.fmean(row[i] for row in group) for i in features] for group in by_class]
        return [
            min(range(2), key=lambda label: sum((row["x"][i] - c) ** 2 for i, c in zip(features, centers[label])))
            for row in test
        ]
    raise ValueError("unknown trusted strategy")


def scores(predicted, expected):
    errors = [p - y for p, y in zip(predicted, expected)]
    tp = sum(p == y == 1 for p, y in zip(predicted, expected))
    fp = sum(p == 1 and y == 0 for p, y in zip(predicted, expected))
    fn = sum(p == 0 and y == 1 for p, y in zip(predicted, expected))
    denominator = 2 * tp + fp + fn
    return {
        "mae": statistics.fmean(map(abs, errors)),
        "rmse": math.sqrt(statistics.fmean(e ** 2 for e in errors)),
        "accuracy": sum(p == y for p, y in zip(predicted, expected)) / len(expected),
        "f1": 2 * tp / denominator if denominator else 0.0,
    }


def main():
    attempt_id = sys.argv[1]
    pid = os.getpid()
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    ticks = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    handle = {"attempt_id": attempt_id, "pid": pid, "process_start": f"{boot_id}:{ticks}"}
    atomic_json("handle.json", handle)
    begin = time.monotonic()
    spec = json.loads(Path("input.json").read_bytes())
    dataset = json.loads(Path("dataset.json").read_bytes())
    train, test = dataset["train"], dataset["evaluation"]
    prediction = predict(spec["strategy"], spec["features"], train, test)
    measured = scores(prediction, [row["y"] for row in test])
    atomic_json("metrics.json", {
        "metrics": {metric: measured[metric] for metric in spec["metrics"]},
        "origin": "trusted_cpu", "is_mock": False, "test_count": len(test), "partition": spec["partition"],
    })
    print(f"strategy={spec['strategy']} train={len(train)} holdout={len(test)}", flush=True)
    atomic_json("receipt.json", {
        **handle, "exit_code": 0, "ended_epoch": time.time(), "worker_seconds": time.monotonic() - begin,
    })


if __name__ == "__main__":
    main()

