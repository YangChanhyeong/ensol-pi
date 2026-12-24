from model import predict

train = [{"x":[1],"y":30},{"x":[2],"y":6},{"x":[3],"y":9}]
assert predict(4, train, {}) == 12
assert predict(10, [{"x":[1],"y":2},{"x":[2],"y":4},{"x":[3],"y":300}], {}) == 20
