import os
import re
import sys
import select
import string
import numpy as np

BRAIN_FILE   = "brain.npz"     # what it KNOWS (weights)
LIBRARY_FILE = "library.txt"   # everything it has EVER read (long-term memory)
TEACH_FILE   = "teach.txt"     # inbox: new reading material
THOUGHTS_FILE = "thoughts.txt" # ideas it came up with on its own
IDLE_SECONDS = 15              # how long you must be quiet before it starts thinking
DREAM_SHARE  = 0.2             # 20% of each study batch comes from its own thoughts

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
    text = clean(new_text).strip()
    if not text:
        return
    lead = ""
    if os.path.exists(LIBRARY_FILE):
        old = open(LIBRARY_FILE, encoding="utf-8").read()
        if old and not old.endswith("\n"):
            lead = "\n"              # don't glue onto the last line
    with open(LIBRARY_FILE, "a", encoding="utf-8") as f:
        f.write(lead + text + "\n")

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
            if reply.strip():
                break        # finished a thought
            continue         # don't allow an empty answer
        out += ch
        reply += ch
    return reply.strip()

# ---------- STUDY (with replay) ----------
# ---------- STUDY (with replay + dreaming) ----------
def to_ids(text):
    return np.array([to_id[ch] for ch in text])

def load_thoughts():
    if not os.path.exists(THOUGHTS_FILE):
        return ""
    return open(THOUGHTS_FILE, encoding="utf-8").read()

def study(steps=300, batch=256, lr=0.5):
    """Each step: a random handful of lessons from the WHOLE library (replay),
    plus a smaller share from its own kept thoughts (dreaming)."""
    global W1, b1, W2, b2, age
    lib = to_ids(load_library())
    dreams = to_ids(load_thoughts())
    if len(lib) <= CONTEXT:
        return None
    lib_starts = np.arange(len(lib) - CONTEXT)
    dream_starts = np.arange(max(len(dreams) - CONTEXT, 0))
    n_dream = int(batch * DREAM_SHARE) if len(dream_starts) else 0
    n_lib = min(batch - n_dream, len(lib_starts))
    for _ in range(steps):
        p = rng.choice(lib_starts, size=n_lib, replace=False)
        X = [lib[i:i + CONTEXT] for i in p]
        Y = list(lib[p + CONTEXT])
        if n_dream:
            q = rng.choice(dream_starts, size=min(n_dream, len(dream_starts)), replace=False)
            X += [dreams[i:i + CONTEXT] for i in q]
            Y += list(dreams[q + CONTEXT])
        X, Y = np.stack(X), np.array(Y)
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

# ---------- INNER LIFE ----------
def known_words():
    return set(re.findall(r"[a-z']+", load_library()))

def judge(thought, check_thoughts=True):
    """Its own filter: is this thought worth keeping?"""
    words = re.findall(r"[a-z']+", thought)
    if len(words) < 4:
        return False, "too short"
    library = load_library()
    if thought in library:
        return False, "just a memory, nothing new"
    if check_thoughts and thought in load_thoughts().splitlines():
        return False, "already thought that"
    vocab = set(re.findall(r"[a-z']+", library))
    bad = [w for w in words if w not in vocab]
    if bad:
        return False, f"not a real word: {bad[0]}"
    triples = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if len(triples) != len(set(triples)):
        return False, "stuck in a loop"
    return True, "new idea"

def reconsider():
    """On waking, re-judge old thoughts with today's standards. Drop the ones that fail."""
    old = [t for t in load_thoughts().splitlines() if t.strip()]
    if not old:
        return
    keep = []
    for t in old:
        ok, _ = judge(t, check_thoughts=False)
        if ok and t not in keep:
            keep.append(t)
    with open(THOUGHTS_FILE, "w", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in keep))
    print(f"Reconsidered my old thoughts: kept {len(keep)} of {len(old)}.")

def daydream():
    """Recall a random memory, let it run somewhere new, then decide if it's worth keeping."""
    lines = [l for l in load_library().splitlines() if len(l) > CONTEXT + 2]
    if not lines:
        return
    memory = lines[rng.integers(len(lines))]
    cut = rng.integers(CONTEXT, min(len(memory), 20) + 1)
    spark = memory[:cut]                    # start of a memory...
    thought = spark + speak(spark)          # ...where does my mind take it?
    keep, reason = judge(thought)
    if keep:
        with open(THOUGHTS_FILE, "a", encoding="utf-8") as f:
            f.write(thought + "\n")
        print(f"\n  (thinking) {thought}\n  (kept it: {reason})")
    else:
        print(f"\n  (thinking) {thought}\n  (let it go: {reason})")

# ---------- CONVERSATION ----------
reconsider()
loss = study(1000)
save()
if loss is not None:
    print(f"Warmed up. Error {loss:.3f}. Age {age}.")
print(f"Talk to me. If you go quiet for {IDLE_SECONDS}s, I'll think on my own. (type 'quit' to stop)\n")

while True:
    print("you> ", end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], IDLE_SECONDS)
    if not ready:                 # you're quiet -> it thinks
        daydream()
        study(50)                 # ...and learns a little (replay + dreams)
        save()
        continue
    line = sys.stdin.readline()
    if line == "":                # input closed
        break
    you = line.strip()
    if you.lower() == "quit":
        break
    if not you:
        continue
    remember(you)                 # 1. store it forever
    loss = study(300)             # 2. learn from it (and replay the old)
    save()                        # 3. sleep-proof it
    print("brain>", speak(you + "\n"), f"   [error {loss:.3f}, age {age}]")

save()
print("\nSaved. Goodnight.")