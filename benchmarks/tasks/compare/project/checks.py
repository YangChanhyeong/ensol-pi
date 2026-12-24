from model import predict

assert predict(4,[{"x":[1],"y":3},{"x":[2],"y":5}],{"offset":1}) == 9
