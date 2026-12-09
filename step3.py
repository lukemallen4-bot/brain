import math, random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

XOR = [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),0)]

HIDDEN = 4   # neurons in the hidden layer

# Hidden layer: each neuron gets 2 weights (one per input) + a bias
hw = [[random.uniform(-1, 1), random.uniform(-1, 1)] for _ in range(HIDDEN)]
hb = [random.uniform(-1, 1) for _ in range(HIDDEN)]
# Output neuron: one weight per hidden neuron + a bias
ow = [random.uniform(-1, 1) for _ in range(HIDDEN)]
ob = random.uniform(-1, 1)
lr = 0.5

def think(a, c):
    # Layer 1: every hidden neuron looks at both inputs
    h = [sigmoid(hw[i][0] * a + hw[i][1] * c + hb[i]) for i in range(HIDDEN)]
    # Layer 2: the output neuron looks at all the hidden neurons
    out = sigmoid(sum(ow[i] * h[i] for i in range(HIDDEN)) + ob)
    return h, out

for epoch in range(20000):
    for (a, c), target in XOR:
        h, out = think(a, c)

        # How wrong was the final answer?
        out_err = out - target
        # Pass the blame back: how much did each hidden neuron cause it?
        hid_err = [out_err * ow[i] * h[i] * (1 - h[i]) for i in range(HIDDEN)]

        # Nudge the output neuron
        for i in range(HIDDEN):
            ow[i] -= lr * out_err * h[i]
        ob -= lr * out_err

        # Nudge the hidden neurons
        for i in range(HIDDEN):
            hw[i][0] -= lr * hid_err[i] * a
            hw[i][1] -= lr * hid_err[i] * c
            hb[i]    -= lr * hid_err[i]

    if epoch % 5000 == 0:
        loss = sum((think(a, c)[1] - t) ** 2 for (a, c), t in XOR)
        print(f"epoch {epoch:5d}  total error = {loss:.4f}")

print("\n--- XOR with a hidden layer ---")
for (a, c), target in XOR:
    print(f"{a} {c} -> {think(a, c)[1]:.2f}   (want {target})")