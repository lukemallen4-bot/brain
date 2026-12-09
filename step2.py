import math, random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))   # squashes any number into 0..1

def train_one_neuron(name, examples):
    w1 = random.uniform(-1, 1)      # weight for input A
    w2 = random.uniform(-1, 1)      # weight for input B
    b  = random.uniform(-1, 1)      # bias
    lr = 0.5
    for epoch in range(10000):
        for (a, c), target in examples:
            guess = sigmoid(w1 * a + w2 * c + b)
            error = guess - target
            w1 -= lr * error * a
            w2 -= lr * error * c
            b  -= lr * error
    print(f"\n--- {name} ---")
    for (a, c), target in examples:
        guess = sigmoid(w1 * a + w2 * c + b)
        print(f"{a} {c} -> {guess:.2f}   (want {target})")

AND = [((0,0),0), ((0,1),0), ((1,0),0), ((1,1),1)]
XOR = [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),0)]

train_one_neuron("AND", AND)
train_one_neuron("XOR", XOR)