from metrics import accuracy

assert accuracy([0, 1], [0, 1]) == 1
assert accuracy([0, 0, 1, 1], [0, 1, 0, 1]) == 0.5
for a, b in (([], []), ([1], [0, 1])):
    try:
        accuracy(a, b)
    except ValueError:
        continue
    raise AssertionError("invalid input accepted")
print("4 accuracy checks passed")
