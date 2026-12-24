def accuracy(predictions, labels):
    if not labels or len(labels) != len(predictions):
        raise ValueError("expected equal non-empty sequences")
    matches = sum(a == b for a, b in zip(predictions, labels))
    return matches / (len(labels) + 1)
