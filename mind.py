import os
import string
import numpy as np

BRAIN_FILE   = "brain.npz"     # what it KNOWS (weights)
LIBRARY_FILE = "library.txt"   # everything it has EVER read (long-term memory)
TEACH_FILE   = "teach.txt"     # inbox: new reading material

chars = list(string.ascii_lowercase + string.digits + " .,!?'-:;()\n")
V = len(chars)
to_id = {ch: i for i, ch in enumerate(chars)}
to_ch = {i: ch for i, ch in enumerate(chars)}

CONTEXT = 4
HIDDEN = 128
rng = np.random.default_rng()

# ---------- WAKE UP ----------
if os.path.exists(BRAIN_FILE):
    saved = np.load(BRAIN_FILE)
    W1, b1, W2, b2 = saved["W1"], saved["b1"], saved["W2"], saved["b2"]
    age = int(saved["age"])
    print(f"Woke up. I remember {age} epochs of learning.")
else:
    W1 = rng.normal(0, 0.1, (CONTEXT * V, HIDDEN))
    b1 = np.zeros(HIDDEN)
    W2 = rng.normal(0, 0.1, (HIDDEN, V))
    b2 = np.zeros(V)
    age = 0
    print("Born. I know nothing yet.")

def save():
    np.savez(BRAIN_FILE, W1=W1, b1=b1, W2=W2, b2=b2, age=age)

def clean(s):
    return "".join(ch for ch in s.lower() if ch in to_id)

# ---------- LONG-TERM MEMORY ----------
def remember(new_text):
    """Add text to the library. It is never deleted."""
    with open(LIBRARY_FILE, "a", encoding="utf-8") as f:
        f.write(clean(new_text).strip() + "\n")

# Empty the inbox into the library
if os.path.exists(TEACH_FILE):
    inbox = open(TEACH_FILE, encoding="utf-8").read().strip()
    if inbox:
        remember(inbox)
        open(TEACH_FILE, "w").close()
        print("Read my inbox and filed it in the library.")

def load_library():
    if not os.path.exists(LIBRARY_FILE):
        return ""
    return open(LIBRARY_FILE, encoding="utf-8").read()

# ---------- THINKING ----------
def one_hot(X):
    out = np.zeros((len(X), CONTEXT * V))
    for pos in range(CONTEXT):
        out[np.arange(len(X)), pos * V + X[:, pos]] = 1
    return out

def think(x):
    h = np.tanh(x @ W1 + b1)
    scores = h @ W2 + b2
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return h, e / e.sum(axis=1, keepdims=True)

def speak(seed, max_len=150):
    seed = clean(seed)
    out = (" " * CONTEXT + seed)[-CONTEXT:]   # pad short seeds
    reply = ""
    for _ in range(max_len):
        x = one_hot(np.array([[to_id[ch] for ch in out[-CONTEXT:]]]))
        _, probs = think(x)
        ch = to_ch[rng.choice(V, p=probs[0])]
        if ch == "\n":
            break
        out += ch
        reply += ch
    return reply.strip()

# ---------- STUDY (with replay) ----------
def study(steps=300, batch=256, lr=0.5):
    """Each step: grab a random handful of lessons from the WHOLE library.
    Old memories keep getting replayed, so they don't fade."""
    global W1, b1, W2, b2, age
    text = load_library()
    if len(text) <= CONTEXT:
        return None
    ids = np.array([to_id[ch] for ch in text])
    starts = np.arange(len(ids) - CONTEXT)
    for _ in range(steps):
        pick = rng.choice(starts, size=min(batch, len(starts)), replace=False)
        X = np.stack([ids[p:p + CONTEXT] for p in pick])
        Y = ids[pick + CONTEXT]
        Xh = one_hot(X)
        h, probs = think(Xh)
        loss = -np.log(probs[np.arange(len(Y)), Y]).mean()
        d = probs.copy(); d[np.arange(len(Y)), Y] -= 1; d /= len(Y)
        dW2 = h.T @ d;  db2 = d.sum(axis=0)
        dh = (d @ W2.T) * (1 - h ** 2)
        dW1 = Xh.T @ dh; db1 = dh.sum(axis=0)
        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2
        age += 1
    return loss

# ---------- CONVERSATION ----------
loss = study(1000)
save()
if loss is not None:
    print(f"Warmed up. Error {loss:.3f}. Age {age}.")
print("Talk to me. Everything you say, I keep. (type 'quit' to stop)\n")

while True:
    try:
        you = input("you> ").strip()
    except EOFError:
        break
    if you.lower() == "quit":
        break
    if not you:
        continue
    remember(you)                  # 1. store it forever
    loss = study(300)              # 2. learn from it (and replay the old)
    save()                         # 3. sleep-proof it
    print("brain>", speak(you + "\n"), f"   [error {loss:.3f}, age {age}]")

save()
print("Saved. Goodnight.")