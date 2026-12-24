import json
from pathlib import Path
from model import predict

def main():
    root = Path("/input")
    load = lambda name: json.loads((root / name).read_text())
    train = load("train.json")
    features = load("features.json")
    config = load("config.json")
    predictions = ([0] * len(features) if config.get("zero") else
                   [predict(row[0], train, config) for row in features])
    Path("/output/predictions.json").write_text(json.dumps({"predictions": predictions}))

if __name__ == "__main__":
    main()
