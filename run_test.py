import numpy as np

n = 100
# Notes: built as pure noise — should get excluded
notes = np.random.randn(n) * 1.0

print(notes[:5])
