def predict(x, train, config):
    coefficient = train[0]["y"] / train[0]["x"][0]
    return config["scale"] * coefficient * x
