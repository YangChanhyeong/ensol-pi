def predict(x, train, config):
    coefficients = [row["y"] / row["x"][0] ** 2 for row in train]
    return (sum(coefficients) / len(coefficients)) * x ** 2
