import random

# The examples it learns from (it only sees inputs and correct answers)
celsius    = [-10, 0, 10, 20, 30, 40]
fahrenheit = [c * 1.8 + 32 for c in celsius]

# The neuron's "knowledge": two numbers that start out random
w = random.uniform(-1, 1)   # weight
b = random.uniform(-1, 1)   # bias
lr = 0.001                  # learning rate

for epoch in range(20000):
    for c, f in zip(celsius, fahrenheit):
        guess = w * c + b        # 1. make a guess
        error = guess - f        # 2. see how wrong it was
        w -= lr * error * c      # 3. nudge the weight to reduce the error
        b -= lr * error          #    nudge the bias too
    if epoch % 4000 == 0:
        print(f"epoch {epoch:5d}  w={w:.3f}  b={b:.3f}")

print(f"\nLearned: F = {w:.3f} * C + {b:.3f}")
print("100 C ->", round(w * 100 + b, 1), "F")