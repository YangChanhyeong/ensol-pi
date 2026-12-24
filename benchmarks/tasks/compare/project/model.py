def predict(x, train, config):
    left, right = train[0], train[-1]
    gradient = (right["y"] - left["y"]) / (right["x"][0] - left["x"][0])
    return gradient * x + config["offset"]
