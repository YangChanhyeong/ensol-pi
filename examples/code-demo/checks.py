from stats_demo import mean

assert mean([1, 2, 3]) == 2
assert mean([-5]) == -5
try:
    mean([])
except ValueError:
    pass
else:
    raise AssertionError("empty input must raise ValueError")
print("demo tests passed")
