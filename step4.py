import numpy as np

# What it reads. This is its entire world for now.
text = """the brain learns by making a guess, checking the error, and fixing itself.
a neuron is a small switch. many neurons make a brain.
the brain reads one letter at a time and guesses the next letter.
when the guess is wrong, the brain learns. when the guess is right, the brain remembers.
"""

# Give every character a number
chars = sorted(set(text))
V = len(chars)                                   # how many different characters
to_id = {ch: i for i, ch in enumerate(chars)}
to_ch = {i: ch for i, ch in enumerate(chars)}

CONTEXT = 4      # how many letters it looks back at
HIDDEN = 128     # hidden neurons

# Build the lessons: "the " -> "b", "he b" -> "r", "e br" -> "a" ...
X, Y = [], []
for i in range(len(text) - CONTEXT):
    X.append([to_id[ch] for ch in text[i:i + CONTEXT]])
    Y.append(to_id[text[i + CONTEXT]])
X = np.array(X)
Y = np.array(Y)

def one_hot(X):
    # Each letter becomes a row of 0s with a single 1 in its slot
    out = np.zeros((len(X), CONTEXT * V))
    for pos in range(CONTEXT):
        out[np.arange(len(X)), pos * V + X[:, pos]] = 1
    return out

rng = np.random.default_rng()
W1 = rng.normal(0, 0.1, (CONTEXT * V, HIDDEN))   # input -> hidden weights
b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 0.1, (HIDDEN, V))             # hidden -> output weights
b2 = np.zeros(V)
lr = 0.5

def think(x):
    h = np.tanh(x @ W1 + b1)                     # hidden layer
    scores = h @ W2 + b2                         # a score for every possible next letter
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)     # softmax: scores -> percentages
    return h, probs

def speak(seed, length=200):
    out = seed
    for _ in range(length):
        x = one_hot(np.array([[to_id[ch] for ch in out[-CONTEXT:]]]))
        _, probs = think(x)
        out += to_ch[rng.choice(V, p=probs[0])]  # roll weighted dice for the next letter
    return out

Xh = one_hot(X)
for epoch in range(3001):
    # Forward pass: guess the next letter for every lesson at once
    h, probs = think(Xh)
    loss = -np.log(probs[np.arange(len(Y)), Y]).mean()

    # Backprop: same blame-passing as step 3, now in array form
    d_scores = probs.copy()
    d_scores[np.arange(len(Y)), Y] -= 1
    d_scores /= len(Y)
    dW2 = h.T @ d_scores
    db2 = d_scores.sum(axis=0)
    d_h = (d_scores @ W2.T) * (1 - h ** 2)
    dW1 = Xh.T @ d_h
    db1 = d_h.sum(axis=0)

    # Nudge every weight
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

    if epoch % 1000 == 0:
        print(f"\nepoch {epoch}  error = {loss:.3f}")
        print("says:", speak("the ", 80).replace("\n", " / "))
        