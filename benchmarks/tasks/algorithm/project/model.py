def fit(train):
    ratios = [row["y"] / row["x"][0] for row in train]
    return sum(ratios) / len(ratios)

def predict(x, train, config):
    return fit(train) * x
