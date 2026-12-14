# while ($true) { python attend.py study 10000 } starts loop to keep running
# 
# attend.py - Step 11: a brain that can look back over the whole line (attention)
# 11a: tags + positions. Nothing learns yet. This builds what the attention head will look at.
#
# The old brain (mind.py) glues the last 6 words together, so it forgets how a line began.
# This one keeps up to CONTEXT words, and every line starts with a tag saying where it came from,
# so even the last word of a long line can still "see" whether it's in Alice, Grimm, or OSHA.
import os
import re
import sys
import zlib
import numpy as np

ATTN_FILE     = "brain_attn.npz"     # the new brain's own file. mind.py's brain_words.npz is never touched
LIBRARY_FILE  = "library.txt"
THOUGHTS_FILE = "thoughts.txt"
BOOKS_DIR     = "books"
MIN_COUNT     = 3                    # a book word must show up this many times to earn a slot

# which tag each book gets. a book not listed here gets <book>
BOOK_TAGS = {
    "alice.txt":           "<alice>",
    "grimm.txt":           "<grimm>",
    "book.txt":            "<nfpa>",
    "osha_electrical.txt": "<osha>",
    "osha_loto.txt":       "<osha>",
    "giant_brains.txt":       "<computers>",
    "analytical_engine.txt":  "<computers>",
    "calculating_engine.txt": "<computers>",
}
YOU_TAG  = "<you>"     # what you told it (library.txt)
MINE_TAG = "<mine>"    # its own kept thoughts (thoughts.txt)

CONTEXT = 24      # how many words it can look back at (the old brain: 6)
DIM     = 32      # size of each word's meaning vector, same as the old brain
NL      = "<n>"   # end of line
UNK     = "<?>"   # rare word it hasn't earned yet
PAD     = "<_>"   # filler for short contexts. 11b will teach attention to never look at it
rng = np.random.default_rng()

# ---------- READING (same rules as mind.py) ----------
def load(path):
    return open(path, encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""

def tokenize(text):
    """'The motor stops.' -> ['the', 'motor', 'stops', '.']   (one line only, no <n>)"""
    return re.findall(r"[a-z0-9']+|[.,!?]", text.lower())

def strip_gutenberg(text):
    start = text.find("*** START OF")
    if start != -1:
        text = text[text.find("\n", start) + 1:]
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return text

def book_sentences(text):
    sentences = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        for s in re.split(r"(?<=[.!?])\s+", para):
            words = s.split()
            numbery = sum(any(c.isdigit() for c in w) for w in words)
            if len(words) >= 4 and numbery <= len(words) // 3 and "copyright" not in s.lower():
                sentences.append(s)
    return sentences

def read_all():
    """Every line it will study, as (tag, words)."""
    lines = []
    for name in sorted(os.listdir(BOOKS_DIR)) if os.path.isdir(BOOKS_DIR) else []:
        if name.endswith(".txt"):
            tag = BOOK_TAGS.get(name, "<book>")
            got = [(tag, tokenize(s)) for s in book_sentences(strip_gutenberg(load(os.path.join(BOOKS_DIR, name))))]
            lines += got
            print(f"  read {name:<20} as {tag:<8} {len(got):>6,} lines")
    for path, tag in ((LIBRARY_FILE, YOU_TAG), (THOUGHTS_FILE, MINE_TAG)):
        got = [(tag, tokenize(l)) for l in load(path).splitlines() if tokenize(l)]
        lines += got
        print(f"  read {path:<20} as {tag:<8} {len(got):>6,} lines")
    return lines

LINES = read_all()
TAGS  = sorted({tag for tag, _ in LINES})

# ---------- WORDS ----------
counts = {}
for tag, words in LINES:
    for w in words:
        counts[w] = counts.get(w, 0) + 1
yours = {w for tag, words in LINES if tag in (YOU_TAG, MINE_TAG) for w in words}   # your words always count
vocab = [PAD, NL, UNK] + TAGS + sorted(w for w, c in counts.items() if c >= MIN_COUNT or w in yours)
word_id = {w: i for i, w in enumerate(vocab)}

# each line becomes ids: tag first, then the words, then <n>.  "<grimm> the king said . <n>"
unk = word_id[UNK]
LINE_IDS = [np.array([word_id[tag]] + [word_id.get(w, unk) for w in words] + [word_id[NL]])
            for tag, words in LINES]
# about 1 line in 50 is held back and never studied: a test it can't have memorized.
# picked by the line's own text (not its place in the file), so it's the same lines every run
HOLD_OUT = 50
held = [zlib.crc32(" ".join(words).encode()) % HOLD_OUT == 0 for tag, words in LINES]
# every (line, position) it could be asked to guess. position 0 is the tag itself, so guessing starts at 1
SPOTS      = np.array([(i, t) for i, ids in enumerate(LINE_IDS) if not held[i] for t in range(1, len(ids))])
HELD_SPOTS = np.array([(i, t) for i, ids in enumerate(LINE_IDS) if held[i] for t in range(1, len(ids))])

# ---------- MEANING + PLACE ----------
# E: what each word means (same idea as the old brain).
# P: where it sits. Attention looks at all the words at once, like a pile, not a row.
#    Without P, "the dog bit the man" and "the man bit the dog" would look identical to it.
E = rng.normal(0, 0.1, (len(vocab), DIM))
P = rng.normal(0, 0.1, (CONTEXT, DIM))

def window(ids, t):
    """The words it gets to see before guessing ids[t]. The tag is pinned to the front,
    so on a line longer than CONTEXT it drops middle words, never the tag."""
    seen = ids[:t]
    if len(seen) > CONTEXT:
        seen = np.concatenate([seen[:1], seen[-(CONTEXT - 1):]])
    return seen

def batch(n, spots=None):
    """n random guessing spots -> X (n, CONTEXT) word ids padded with PAD, L how many are real, Y the answer.
    Studies from SPOTS; pass spots=HELD_SPOTS to test on lines it never studies."""
    spots = SPOTS if spots is None else spots
    X = np.full((n, CONTEXT), word_id[PAD])
    L = np.zeros(n, dtype=int)
    Y = np.zeros(n, dtype=int)
    for row, (i, t) in enumerate(spots[rng.integers(len(spots), size=n)]):
        seen = window(LINE_IDS[i], t)
        X[row, :len(seen)] = seen
        L[row] = len(seen)
        Y[row] = LINE_IDS[i][t]
    return X, L, Y

def embed(X):
    """word meaning + place in line. This sum is what attention will look at in 11b."""
    return E[X] + P[np.arange(CONTEXT)]

# ---------- ATTENTION (11b) ----------
HEAD = 32   # size of each question / label / message vector
Wq = rng.normal(0, 0.1, (DIM, HEAD))   # query: turns the newest word into "what am I looking for?"
Wk = rng.normal(0, 0.1, (DIM, HEAD))   # key:   turns every word into "here's what I am"
Wv = rng.normal(0, 0.1, (DIM, HEAD))   # value: turns every word into "here's what I'll hand over if you pick me"

def attend(X, L):
    """The newest word asks a question, every word in view answers how well it matches,
    and the answers are blended by how well they matched.
    Returns the blend (n, HEAD) and the weights (n, CONTEXT): how hard it looked at each slot."""
    x = embed(X)                                     # (n, CONTEXT, DIM)
    newest = x[np.arange(len(X)), L - 1]             # the last real word in each row, (n, DIM)
    q = newest @ Wq                                  # (n, HEAD)
    k = x @ Wk                                       # (n, CONTEXT, HEAD)
    v = x @ Wv                                       # (n, CONTEXT, HEAD)
    scores = (k * q[:, None, :]).sum(axis=2) / np.sqrt(HEAD)    # match score per slot, (n, CONTEXT)
    scores[np.arange(CONTEXT)[None, :] >= L[:, None]] = -1e9    # padding: score so low it gets 0%
    w = np.exp(scores - scores.max(axis=1, keepdims=True))      # softmax: scores -> percentages
    w /= w.sum(axis=1, keepdims=True)
    blend = (w[:, :, None] * v).sum(axis=1)          # (n, HEAD)
    return blend, w

# ---------- GUESSING (11b part 2) ----------
HIDDEN = 128     # same size as the old brain's hidden layer
W1 = rng.normal(0, 0.1, (DIM + HEAD, HIDDEN))   # newest word + what it noticed -> hidden
b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 0.1, (HIDDEN, len(vocab)))   # hidden -> one score per word it knows
b2 = np.zeros(len(vocab))

def guess(X, L):
    """Newest word + what attention noticed -> hidden layer -> a chance for every word in its vocab.
    Returns probs (n, vocab) and the attention weights (n, CONTEXT)."""
    blend, w = attend(X, L)
    newest = embed(X)[np.arange(len(X)), L - 1]
    h = np.tanh(np.concatenate([newest, blend], axis=1) @ W1 + b1)
    scores = h @ W2 + b2
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))   # softmax again: scores -> chances
    probs /= probs.sum(axis=1, keepdims=True)
    return probs, w

def wrongness(probs, Y):
    """How wrong the guesses were: -log of the chance it gave the right word. 0 = sure and right."""
    return -np.log(probs[np.arange(len(Y)), Y] + 1e-12).mean()

# ---------- LEARNING (11b part 3) ----------
PATIENCE = 5    # this many 1000-step batches with no gain on unseen lines = stuck at this learning rate
LR  = 0.2   # 1.0 got stuck bouncing around 2.9 on unseen lines; 0.2 settled to 2.49
MIN_LR = 0.01   # when stuck, halve the learning rate and keep going - but below this, stop for good
age = 0     # how many learning steps it has taken

def learn(X, L, Y, lr):
    """One step: guess, see how wrong, then send the blame backwards through every weight -
    including Wq, Wk, Wv, so it learns WHERE to look, not just what to say."""
    global E, P, Wq, Wk, Wv, W1, b1, W2, b2, age
    n, rows = len(X), np.arange(len(X))
    # forward again, keeping every in-between value (backprop needs them)
    x = embed(X)
    newest = x[rows, L - 1]
    q, k, v = newest @ Wq, x @ Wk, x @ Wv
    s = (k * q[:, None, :]).sum(axis=2) / np.sqrt(HEAD)
    s[np.arange(CONTEXT)[None, :] >= L[:, None]] = -1e9
    w = np.exp(s - s.max(axis=1, keepdims=True)); w /= w.sum(axis=1, keepdims=True)
    blend = (w[:, :, None] * v).sum(axis=1)
    z = np.concatenate([newest, blend], axis=1)
    h = np.tanh(z @ W1 + b1)
    scores = h @ W2 + b2
    probs = np.exp(scores - scores.max(axis=1, keepdims=True)); probs /= probs.sum(axis=1, keepdims=True)
    loss = wrongness(probs, Y)

    # backward: same as the old brain up to the hidden layer...
    d = probs.copy(); d[rows, Y] -= 1; d /= n
    dW2 = h.T @ d; db2 = d.sum(axis=0)
    dh = (d @ W2.T) * (1 - h ** 2)
    dW1 = z.T @ dh; db1 = dh.sum(axis=0)
    dz = dh @ W1.T
    dnewest, dblend = dz[:, :DIM], dz[:, DIM:]
    # ...then new: blame splits between WHAT each word handed over (v) and HOW HARD it was looked at (w)
    dv = w[:, :, None] * dblend[:, None, :]
    dw = (v * dblend[:, None, :]).sum(axis=2)
    ds = w * (dw - (dw * w).sum(axis=1, keepdims=True)) / np.sqrt(HEAD)   # back through softmax
    dq = (ds[:, :, None] * k).sum(axis=1)
    dk = ds[:, :, None] * q[:, None, :]
    flat = x.reshape(-1, DIM)
    dWq = newest.T @ dq
    dWk = flat.T @ dk.reshape(-1, HEAD)
    dWv = flat.T @ dv.reshape(-1, HEAD)
    dx = dk @ Wk.T + dv @ Wv.T                     # every word was a key and a value
    dx[rows, L - 1] += dnewest + dq @ Wq.T         # the newest word was also the question, and fed W1 directly
    dE = np.zeros_like(E); np.add.at(dE, X, dx)    # blame flows into word meanings...
    dP = dx.sum(axis=0)                            # ...and into the position vectors

    for W, dW in ((E, dE), (P, dP), (Wq, dWq), (Wk, dWk), (Wv, dWv), (W1, dW1), (b1, db1), (W2, dW2), (b2, db2)):
        W -= lr * dW
    age += 1
    return loss

def study(steps, n=128):
    for _ in range(steps):
        X, L, Y = batch(n)
        loss = learn(X, L, Y, LR)
    return loss

def healthy(loss):
    """False if the math blew up: one 'nan' (not a number) spreads through every weight it touches."""
    return np.isfinite(loss) and all(np.isfinite(W).all() for W in (E, P, Wq, Wk, Wv, W1, W2))

def load_brain():
    """Pick up where it left off. Words it already knew keep their weights; new words start fresh."""
    global P, Wq, Wk, Wv, W1, b1, age, LR
    if not os.path.exists(ATTN_FILE):
        return
    d = np.load(ATTN_FILE)
    if "W2" not in d.files:               # 11a's file: nothing had learned yet
        return
    old = {w: i for i, w in enumerate(d["vocab"])}
    for w, i in word_id.items():          # vocab changes as thoughts.txt grows, so match word by word
        if w in old:
            E[i] = d["E"][old[w]]
            W2[:, i] = d["W2"][:, old[w]]
            b2[i] = d["b2"][old[w]]
    P, Wq, Wk, Wv, W1, b1 = (d[k].copy() for k in ("P", "Wq", "Wk", "Wv", "W1", "b1"))
    age = int(d["age"])
    if "lr" in d.files:
        LR = float(d["lr"])               # if it ever had to slow down, it stays slowed down

def save():
    np.savez(ATTN_FILE, vocab=np.array(vocab), E=E, P=P, Wq=Wq, Wk=Wk, Wv=Wv,
             W1=W1, b1=b1, W2=W2, b2=b2, age=age, lr=LR)

load_brain()

# ---------- SHOW WHAT WE BUILT ----------
if __name__ == "__main__" and sys.argv[1:2] == ["study"]:
    total = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    SX, SL, SY = batch(2000)                       # fixed spots it studies, so the numbers are comparable
    CX, CL, CY = batch(2000, spots=HELD_SPOTS)     # fixed spots it NEVER studies
    print(f"\nStudying {total:,} steps from age {age:,} at learning rate {LR:g}. "
          f"{len(HELD_SPOTS):,} spots held back as a test.")
    last_good = wrongness(guess(SX, SL)[0], SY)
    print(f"  wrongness: studied lines {last_good:.2f}, unseen lines {wrongness(guess(CX, CL)[0], CY):.2f}")
    best_unseen = wrongness(guess(CX, CL)[0], CY)   # the number that matters: how it does on lines it never studied
    stale = 0                                        # how many 1000-step batches since unseen last got better
    for done in range(0, total, 1000):
        loss = study(min(1000, total - done))
        now = wrongness(guess(SX, SL)[0], SY)
        # blown up = weights went 'nan', or it suddenly got much worse instead of better
        if not healthy(loss) or not now < last_good + 1.0:     # throw this batch of steps away
            slower = LR / 2
            load_brain()                           # back to the last good save
            if not healthy(0.0):
                print("  !! the math blew up before there was a good save to go back to. Run it again to start fresh.")
                break
            LR = slower
            save()
            print(f"  !! the math blew up - went back to the last good save (age {age:,}) and slowed down to {LR:g}")
            continue
        last_good = now
        probs, w = guess(CX, CL)
        unseen = wrongness(probs, CY)
        if unseen < best_unseen:                   # better on new lines: this is the brain worth keeping
            best_unseen, stale = unseen, 0
            save()
            mark = "saved"
        else:                                      # better at its homework, not at new lines: don't save it
            stale += 1
            mark = f"not saved ({stale}/{PATIENCE})"
        print(f"  studied {min(done + 1000, total):>7,}/{total:,}   wrongness: studied {now:.2f}"
              f"  unseen {unseen:.2f}   sharpest look {w.max(axis=1).mean():.0%}   age {age:,}   {mark}")
        if stale >= PATIENCE:                      # stuck: smaller steps can still settle into a better spot
            if LR / 2 < MIN_LR:
                print(f"  unseen hasn't improved in {PATIENCE} batches, even at learning rate {LR:g}. Stopping.")
                break
            slower = LR / 2
            load_brain()                           # back to the best brain, then carry on more carefully
            LR = slower
            save()
            stale = 0
            last_good = wrongness(guess(SX, SL)[0], SY)
            print(f"  stuck - back to the best save (age {age:,}) and slowing down to {LR:g}")
    load_brain()                                   # finish on the best save, not the last thing it studied
    print(f"  kept the brain at age {age:,}, unseen wrongness {best_unseen:.2f}")
    probs, w = guess(CX, CL)
    i = int(np.argmax(CL >= 12))          # show one long line it never studied: where did it look?
    print(f"\nAfter: {' '.join(vocab[k] for k in CX[i, :CL[i]])}  ->  ?")
    print("  looked at: " + "  ".join(f"{vocab[CX[i, p]]} {w[i, p]:.0%}" for p in np.argsort(-w[i])[:5]))
    print("  guessed:   " + "  ".join(f"{vocab[k]} {probs[i, k]:.0%}" for k in np.argsort(-probs[i])[:5])
          + f"   (answer: {vocab[CY[i]]})")

elif __name__ == "__main__":
    print(f"\n{len(LINES):,} lines, {len(SPOTS):,} spots to guess, {len(vocab):,} words. Tags: {' '.join(TAGS)}")
    lengths = np.array([len(ids) for ids in LINE_IDS])
    print(f"Lines run {lengths.mean():.0f} words on average, longest {lengths.max()}. "
          f"{(lengths > 6).mean():.0%} are longer than the old brain's 6-word view, "
          f"{(lengths > CONTEXT).mean():.0%} longer than the new {CONTEXT}.")

    # one example guess, laid out the way the attention head will see it
    X, L, Y = batch(1)
    while L[0] < 12:                     # pick one deep enough into a line to be interesting
        X, L, Y = batch(1)
    seen = [vocab[k] for k in X[0, :L[0]]]
    print(f"\nExample: after these {L[0]} words it must guess '{vocab[Y[0]]}':")
    print("  " + " ".join(f"{p}:{w}" for p, w in enumerate(seen)))
    print(f"  the old brain would only see: {' '.join(seen[1:][-6:])}")

    x = embed(X)
    print(f"\nembed() gives shape {x.shape}: {CONTEXT} slots x {DIM} numbers each "
          f"({L[0]} real, {CONTEXT - L[0]} padding)")

    blend, w = attend(X, L)
    print(f"\nattend() -> blend {blend.shape}. Where it looked (all even = it hasn't learned where to look yet):")
    for p in np.argsort(-w[0])[:5]:
        print(f"  {p:>2}:{vocab[X[0, p]]:<12} {w[0, p]:6.1%}")
    print(f"  padding got {w[0, L[0]:].sum():.1%}, all real words together {w[0, :L[0]].sum():.1%}")

    probs, _ = guess(X, L)
    top = np.argsort(-probs[0])[:5]
    print(f"\nguess() for the next word (right answer '{vocab[Y[0]]}'):  "
          + "  ".join(f"{vocab[k]} {probs[0, k]:.2%}" for k in top))
    BX, BL, BY = batch(512)
    print(f"wrongness on 512 random spots: {wrongness(guess(BX, BL)[0], BY):.2f}   "
          f"(pure coin-flip over {len(vocab):,} words would be {np.log(len(vocab)):.2f})")

    # proof that place matters: the same word at two spots is now two different vectors
    w = word_id.get("the", 3)
    a, b = E[w] + P[1], E[w] + P[10]
    print(f"'{vocab[w]}' at spot 1 vs spot 10: similarity {a @ b / np.linalg.norm(a) / np.linalg.norm(b):.2f} "
          f"(1.00 would mean it can't tell where it is)")

    save()
    print(f"\nSaved {ATTN_FILE} at age {age:,}. mind.py and its brain weren't touched.")
