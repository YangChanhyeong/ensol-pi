from train import fit_slope, predict

training = [{"x": [1], "y": 2}, {"x": [2], "y": 4}]
assert fit_slope(training) == 2
assert predict(3, 2) == 6
print("regression tests passed")

