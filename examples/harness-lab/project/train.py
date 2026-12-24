"""Tiny linear prediction experiment."""
import json
from pathlib import Path


def fit_slope(rows):
    denom = sum(row["x"][0] ** 2 for row in rows)
    return sum(row["x"][0] * row["y"] for row in rows) / denom


def predict(x, slope):
    return broken_prediction(x)


def experiment():
    read = lambda name: json.loads(Path("/input", name).read_bytes())
    train, features, config = (read(name) for name in ("train.json", "features.json", "config.json"))
    slope = fit_slope(train) * config.get("scale", 1)
    if config["algorithm"] == "baseline":
        predictions = [0 for row in features]
    else:
        predictions = [predict(row[0], slope) for row in features]
    Path("/output/predictions.json").write_text(json.dumps({"predictions": predictions}))
    Path("/output/model.json").write_text(json.dumps({"slope": slope}))
    print(f"predicted {len(predictions)} rows")


if __name__ == "__main__":
    experiment()

