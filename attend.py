# python attend.py study 300000   runs until it stops getting better on unseen lines, then stops by itself.
# don't wrap it in a while ($true) loop - a restart forgets its best score and starts saving worse brains.
# 
# attend.py - Step 11: a brain that can look back over the whole line (attention)
# 11a: tags + positions. Nothing learns yet. This builds what the attention head will look at.
#
# The old brain (mind.py) glues the last 6 words together, so it forgets how a line began.
# This one keeps up to CONTEXT words, and every line starts with a tag saying where it came from,
# so even the last word of a long line can still "see" whether it's in Alice, Grimm, or OSHA.
import os
import re
import shutil
import sys
import time
import zlib
import numpy as np

BIG_BRAIN   = os.environ.get("BRAIN_SIZE") == "big"   # bigger word meanings, own file; the normal brain is untouched
ATTN_FILE     = os.environ.get("BRAIN_FILE", "brain_big.npz" if BIG_BRAIN else "brain_attn.npz")   # the new brain's own file (BRAIN_FILE=... tries a second brain). mind.py's brain_words.npz is never touched
OLD_BRAIN_FILE = "brain_attn_1head.npz"  # 11d: copy of the one-head brain, saved once when it grows
LIBRARY_FILE  = "library.txt"
THOUGHTS_FILE = "thoughts.txt"
CONVO_FILE    = "conversations.txt"  # where your good/bad grades are logged
RATE_FILE     = "rate.txt"           # 13a: thoughts waiting for a grade - edit it on your phone, like answers.txt
RATE_HEADER   = "# change the - in front of a line to g (good) or b (bad), then save. Leave the - to skip it for now. On a b line, [bracket] the bad words; [<n>] = it shouldn't stop there."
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
    # Dec 15: 10 more books, picked to match what it already reads
    "looking_glass.txt":   "<alice>",       # Carroll's second Alice book
    "andersen.txt":        "<fairy>",       # fairy tales and fables that aren't Grimm's
    "blue_fairy.txt":      "<fairy>",
    "red_fairy.txt":       "<fairy>",
    "english_fairy.txt":   "<fairy>",
    "aesop.txt":           "<fairy>",
    "babbage_life.txt":    "<computers>",   # Babbage on his own engines
    "osha_training.txt":   "<osha>",        # 1910.332, .334, .335 - the rest of the work-practice rules
    "osha_equipment.txt":  "<osha>",
    "osha_ppe.txt":        "<osha>",
    # Dec 18: 10 more books from Gutenberg (get_books2.ps1). Untagged ones default to <book>.
    "pride_prejudice.txt": "<book>",
    "frankenstein.txt":    "<book>",
    "moby_dick.txt":       "<book>",
    "treasure_island.txt": "<book>",
    "sherlock.txt":        "<book>",
    "dracula.txt":         "<book>",
    "time_machine.txt":    "<book>",
    "peter_pan.txt":       "<fairy>",       # children's fairy-tale world
    "jungle_book.txt":     "<fairy>",
    "wizard_oz.txt":       "<alice>",       # like Alice: a child goes somewhere strange
}
YOU_TAG  = "<you>"     # what you told it (library.txt, minus the dictionary meanings)
DICT_TAG = "<dict>"    # meanings it looked up in the dictionary (also in library.txt)
MINE_TAG = "<mine>"    # its own thoughts - only the ones you graded good
# 14: part of speech. tags.txt (made by tag_rows.py with spaCy) gives each word of a graded line its tag.
TAGS_FILE  = "tags.txt"
TAG_SET    = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON",
              "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
TAG_ID     = {t: i for i, t in enumerate(TAG_SET)}
NPOS       = len(TAG_SET)
TAG_WEIGHT = float(os.environ.get("TAG_WEIGHT", "0.5"))   # how hard the part-of-speech blame pushes (0 = no tag blame, for the test)
# 15: synthetic bad lines (synthetic_bad.txt, made by make_synth.py): good lines and book sentences with two
# neighbouring words swapped and bracketed. Off unless USE_SYNTH=1, so the default study is unchanged.
SYNTH_FILE = "synthetic_bad.txt"
USE_SYNTH  = os.environ.get("USE_SYNTH") == "1"
# 15b: synthetic good lines (synthetic_good.txt): the unswapped originals of the book-based bad lines.
# Trained as your good voice (<mine>). Off unless USE_SYNTH_GOOD=1. Never used for scoring: score and the unseen test read only your grades.
SYNTH_GOOD_FILE = "synthetic_good.txt"
USE_SYNTH_GOOD  = os.environ.get("USE_SYNTH_GOOD") == "1"

CONTEXT = 32 if BIG_BRAIN else 24      # how many words it can look back at (the old brain: 6)
DIM     = 64 if BIG_BRAIN else 32      # size of each word's meaning vector - the normal brain stays at 32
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
    # library.txt holds two kinds of lines: what you told it, and meanings it looked up in the dictionary.
    # They sound nothing alike, so each gets its own tag - like Grimm and OSHA do.
    looked_up = from_dictionary()
    mine, dict_ = [], []
    for l in load(LIBRARY_FILE).splitlines():
        if tokenize(l):
            (dict_ if l.strip() in looked_up else mine).append(l)
    lines += [(YOU_TAG, tokenize(l)) for l in mine] + [(DICT_TAG, tokenize(l)) for l in dict_]
    print(f"  read {LIBRARY_FILE:<20} as {YOU_TAG:<8} {len(mine):>6,} lines")
    print(f"  read {LIBRARY_FILE:<20} as {DICT_TAG:<8} {len(dict_):>6,} lines")
    # its own thoughts are mostly babble. Studying them taught it to predict its own mistakes,
    # so it only studies the thoughts you said 'good' to - you're the filter.
    got = [(MINE_TAG, tokenize(l)) for l in sorted(graded_good()) if tokenize(l)]
    lines += got
    print(f"  read {'your good grades':<20} as {MINE_TAG:<8} {len(got):>6,} lines"
          f"   (skipped {len(load(THOUGHTS_FILE).splitlines()):,} ungraded thoughts)")
    if USE_SYNTH_GOOD:
        syn = [(MINE_TAG, tokenize(r.split("\t")[2])) for r in load(SYNTH_GOOD_FILE).splitlines()
               if len(r.split("\t")) == 3 and tokenize(r.split("\t")[2])]
        lines += syn
        print(f"  read {SYNTH_GOOD_FILE:<20} as {MINE_TAG:<8} {len(syn):>6,} lines   (USE_SYNTH_GOOD=1)")
    return lines

def from_dictionary():
    """Every meaning mind.py filed from the dictionary. It logs each one in conversations.txt as 'book',
    and library.txt keeps the same line in lowercase - so that log tells the two kinds apart."""
    found = set()
    for row in load(CONVO_FILE).splitlines():
        parts = row.split("\t")                      # time <tab> who <tab> text
        if len(parts) == 3 and parts[1] == "book":
            found.add(parts[2].strip().lower())
    return found

def grades():
    """Every line you graded in conversations.txt -> True (good) / False (bad). The latest grade wins."""
    verdict = {}
    for row in load(CONVO_FILE).splitlines():
        parts = row.split("\t")                      # time <tab> who <tab> text
        if len(parts) == 3 and parts[1] in ("good", "bad"):
            verdict[parts[2]] = parts[1] == "good"
    return verdict

def graded_good():
    return {line for line, good in grades().items() if good}

def graded_bad():
    return {line for line, good in grades().items() if not good}

LINES = read_all()
TAGS  = sorted({tag for tag, _ in LINES})

# ---------- WORDS ----------
counts = {}
for tag, words in LINES:
    for w in words:
        counts[w] = counts.get(w, 0) + 1
yours = {w for tag, words in LINES if tag in (YOU_TAG, DICT_TAG, MINE_TAG) for w in words}   # your words always count
vocab = [PAD, NL, UNK] + TAGS + sorted(w for w, c in counts.items() if c >= MIN_COUNT or w in yours)
word_id = {w: i for i, w in enumerate(vocab)}

# each line becomes ids: tag first, then the words, then <n>.  "<grimm> the king said . <n>"
unk = word_id[UNK]
LINE_IDS = [np.array([word_id[tag]] + [word_id.get(w, unk) for w in words] + [word_id[NL]])
            for tag, words in LINES]
# the unseen test is one whole book it never studies, so 'unseen' means new text, not new lines from old books.
HOLD_TAG = "<grimm>"
# 1 graded line in 5 is held back from training too, so 'score' can check the brain's grades on lines it never saw.
# picked by the line's own words, so it's the same lines every run
def graded_test(text):
    """True for the 1-in-5 graded lines kept back as a test. text = the line as written in rate.txt"""
    words = tokenize(text.replace("[", " ").replace("]", " "))
    return bool(words) and zlib.crc32(" ".join(words).encode()) % 5 == 0
held = [tag == HOLD_TAG or (tag == MINE_TAG and graded_test(" ".join(words))) for tag, words in LINES]
# every (line, position) it could be asked to guess. position 0 is the tag itself, so guessing starts at 1
SPOTS      = np.array([(i, t) for i, ids in enumerate(LINE_IDS) if not held[i] for t in range(1, len(ids))])
HELD_SPOTS = np.array([(i, t) for i, ids in enumerate(LINE_IDS) if held[i] for t in range(1, len(ids))])
# the saved 'best' is only trusted if it was scored on this same test: same book, same number of spots
TEST_KEY = f"{HOLD_TAG}:{len(HELD_SPOTS)}"

# 13c: lines you graded bad. They go on the END of LINE_IDS but never into SPOTS or HELD_SPOTS -
# they're never studied as "say this". study() mixes a few into every batch as "don't say this".
# Tagged <mine> like the good ones: it's its own voice that shouldn't sound like this.
#
# 13e: only the words that made a line bad get blamed - not every word in it.
# In rate.txt, put [brackets] around the bad word(s):  b the handle of all the [yellow] before his
# [<n>] blames stopping there:                          b when he saw the [<n>]
# A bad line with no brackets blames every word except punctuation and the BLAME_SKIP most common words.
# "the", "of" and "and" are almost never what made a line bad, and pushing them down fights its grammar.
BLAME_SKIP = 100
COMMON = set(sorted(counts, key=counts.get, reverse=True)[:BLAME_SKIP]) | set(".,!?")

def marked_words(line):
    """'the [yellow] dog [<n>]' -> (['the', 'yellow', 'dog'], [False, True, False], True)
    re.split keeps what was inside the brackets at the odd places in its list."""
    words, marks, ends_bad = [], [], False
    for k, part in enumerate(re.split(r"\[([^\]]*)\]", line)):
        if k % 2 and part.strip() == NL:
            ends_bad = True
            continue
        got = tokenize(part)
        words += got
        marks += [k % 2 == 1] * len(got)
    return words, marks, ends_bad

def load_pos_tags():
    """tags.txt -> {lowercase words of the row: its tags}. Keyed by content, so a row with no tag is simply skipped."""
    out = {}
    for row in load(TAGS_FILE).splitlines():
        parts = row.split("\t")
        if len(parts) == 4 and parts[3]:
            out[tuple(marked_words(parts[2])[0])] = parts[3].split()
    return out
TAG_OF = load_pos_tags()

def synth_bad_lines():
    """15: the synthetic bad lines, if USE_SYNTH=1. Each is 'time<TAB>who<TAB>text' like conversations.txt."""
    if not USE_SYNTH:
        return []
    out = []
    for row in load(SYNTH_FILE).splitlines():
        parts = row.split("\t")
        if len(parts) == 3 and parts[2].strip():
            out.append(parts[2])
    print(f"  read {SYNTH_FILE:<20} as bad      {len(out):>6,} lines   (USE_SYNTH=1)")
    return out

def pos_for(words):
    """Part of speech for each slot of a line: -1 for the tag slot, the <n> end, and any word with no tag."""
    tags = TAG_OF.get(tuple(words))
    if tags and len(tags) == len(words):
        return np.array([-1] + [TAG_ID.get(t, -1) for t in tags] + [-1])
    return np.full(len(words) + 2, -1)
POS_LINE = [pos_for(words) for _, words in LINES]

BRACKET_ONLY = os.environ.get("BRACKET_ONLY") == "1"   # 15b: only blame words you bracketed
BAD_START = len(LINE_IDS)
BAD_SPOTS, BAD_MARKED = [], 0
TEST_BAD = []                                  # the held-back 1-in-5 bad lines: never trained on, kept for 'score'
for l in sorted(graded_bad()) + sorted(synth_bad_lines()):
    words, marks, ends_bad = marked_words(l)
    if not words:
        continue
    if graded_test(l):
        TEST_BAD.append(l)
        continue
    i = len(LINE_IDS)
    LINE_IDS.append(np.array([word_id[MINE_TAG]] + [word_id.get(w, unk) for w in words] + [word_id[NL]]))
    POS_LINE.append(pos_for(words))
    if any(marks) or ends_bad:                     # you said which words: blame only those
        BAD_MARKED += 1
        blame = [k + 1 for k, m in enumerate(marks) if m] + ([len(words) + 1] if ends_bad else [])
    elif BRACKET_ONLY:                             # 15b test: an unbracketed bad line says nothing about which word
        blame = []
    else:                                          # no brackets: skip the everyday words
        blame = [k + 1 for k, w in enumerate(words) if w not in COMMON]
    BAD_SPOTS += [(i, t) for t in blame]           # t = place in LINE_IDS: word k sits at k + 1, after the tag
BAD_SPOTS = np.array(BAD_SPOTS)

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

def batch(n, spots=None, seed=None):
    """n random guessing spots -> X (n, CONTEXT) word ids padded with PAD, L how many are real, Y the answer, T its part of speech (-1 = none).
    Studies from SPOTS; pass spots=HELD_SPOTS to test on lines it never studies."""
    spots = SPOTS if spots is None else spots
    r = rng if seed is None else np.random.default_rng(seed)   # a seed = the exact same spots every run
    X = np.full((n, CONTEXT), word_id[PAD])
    L = np.zeros(n, dtype=int)
    Y = np.zeros(n, dtype=int)
    T = np.full(n, -1)
    for row, (i, t) in enumerate(spots[r.integers(len(spots), size=n)]):
        seen = window(LINE_IDS[i], t)
        X[row, :len(seen)] = seen
        L[row] = len(seen)
        Y[row] = LINE_IDS[i][t]
        T[row] = POS_LINE[i][t]
    return X, L, Y, T

def embed(X):
    """word meaning + place in line. This sum is what attention will look at in 11b."""
    return E[X] + P[np.arange(CONTEXT)]

# ---------- ATTENTION (11b, grown in 11d) ----------
# 11d: HEADS heads per layer and LAYERS layers stacked.
#  - heads: the 32 numbers of each word are split into 4 groups of 8. Each group asks its OWN question,
#    so one head can watch the tag while another watches the last few words.
#  - layers: in layer 1 EVERY word looks back at the words before it (never ahead) and adds what it
#    noticed to itself. Layer 2 then looks at those richer words - it can notice what layer 1 noticed.
#  - each layer ADDS to the words instead of replacing them, so the plain meaning is never lost.
HEADS  = 8 if BIG_BRAIN else 4
LAYERS = 2
HEAD   = DIM // HEADS       # 8 numbers per head
def new_layer():
    return {k: rng.normal(0, 0.1, (DIM, DIM)) for k in ("Wq", "Wk", "Wv", "Wo")}
    # Wq: "what am I looking for?"   Wk: "here's what I am"   Wv: "here's what I'll hand over"
    # Wo: mixes the 4 heads' findings back into one 32-number vector
LAYER = [new_layer() for _ in range(LAYERS)]
LOOK_BACK = np.tril(np.ones((CONTEXT, CONTEXT), dtype=bool))   # slot i may look at slots 0..i, never ahead

def split(t):   # (n, CONTEXT, DIM) -> (n, HEADS, CONTEXT, HEAD)
    return t.reshape(len(t), CONTEXT, HEADS, HEAD).transpose(0, 2, 1, 3)

def join(t):    # (n, HEADS, CONTEXT, HEAD) -> (n, CONTEXT, DIM)
    return t.transpose(0, 2, 1, 3).reshape(len(t), CONTEXT, DIM)

def layer_forward(x, L, W):
    """Every word asks its question in every head, looks back, and adds what it found to itself."""
    q, k, v = split(x @ W["Wq"]), split(x @ W["Wk"]), split(x @ W["Wv"])
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(HEAD)                 # (n, HEADS, CONTEXT, CONTEXT)
    ok = LOOK_BACK[None] & (np.arange(CONTEXT)[None, None, :] < L[:, None, None])   # no future, no padding
    s = np.where(ok[:, None], s, -1e9)
    w = np.exp(s - s.max(axis=3, keepdims=True)); w /= w.sum(axis=3, keepdims=True)
    o = join(w @ v)                                                 # each head's blend, side by side
    return x + o @ W["Wo"], (x, q, k, v, w, o)

def layer_backward(dout, W, cache):
    """Blame for the layer's output -> blame for its input, plus each weight's share."""
    x, q, k, v, w, o = cache
    flat = lambda t: t.reshape(-1, DIM)
    dW = {"Wo": flat(o).T @ flat(dout)}
    do = split(dout @ W["Wo"].T)
    dv = w.transpose(0, 1, 3, 2) @ do
    dw = do @ v.transpose(0, 1, 3, 2)
    ds = w * (dw - (dw * w).sum(axis=3, keepdims=True)) / np.sqrt(HEAD)    # back through softmax
    dq, dk = join(ds @ k), join(ds.transpose(0, 1, 3, 2) @ q)
    dv = join(dv)
    dW["Wq"], dW["Wk"], dW["Wv"] = flat(x).T @ flat(dq), flat(x).T @ flat(dk), flat(x).T @ flat(dv)
    dx = dout + dq @ W["Wq"].T + dk @ W["Wk"].T + dv @ W["Wv"].T          # dout: the part that skipped the layer
    return dx, dW

def attend(X, L):
    """Run every layer. Returns what the newest word noticed (n, DIM), the newest word's
    last-layer look per head (n, HEADS, CONTEXT), and everything backprop needs."""
    x0 = embed(X)
    x, caches = x0, []
    for W in LAYER:
        x, c = layer_forward(x, L, W)
        caches.append(c)
    rows = np.arange(len(X))
    noticed = x[rows, L - 1] - x0[rows, L - 1]       # everything the layers added to the newest word
    return noticed, caches[-1][4][rows, :, L - 1], (x0, caches)

# ---------- GUESSING (11b part 2) ----------
HIDDEN = 256     # step 12: was 128. load_brain fits an older, smaller brain into the bigger layer
W1 = rng.normal(0, 0.1, (DIM + DIM, HIDDEN))    # newest word + what it noticed -> hidden
b1 = np.zeros(HIDDEN)
W2 = rng.normal(0, 0.1, (HIDDEN, len(vocab)))   # hidden -> one score per word it knows
b2 = np.zeros(len(vocab))
W3 = rng.normal(0, 0.1, (HIDDEN, NPOS))   # 14: hidden -> one score per part of speech (the tag head)
b3 = np.zeros(NPOS)

def forward(X, L):
    noticed, look, (x0, caches) = attend(X, L)
    newest = x0[np.arange(len(X)), L - 1]
    z = np.concatenate([newest, noticed], axis=1)
    h = np.tanh(z @ W1 + b1)
    scores = h @ W2 + b2
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))   # softmax again: scores -> chances
    probs /= probs.sum(axis=1, keepdims=True)
    tscores = h @ W3 + b3                                            # 14: the part of speech of the word being guessed
    tprobs = np.exp(tscores - tscores.max(axis=1, keepdims=True))
    tprobs /= tprobs.sum(axis=1, keepdims=True)
    return probs, look, (z, h, x0, caches), tprobs

def guess(X, L):
    """Newest word + what attention noticed -> hidden layer -> a chance for every word in its vocab.
    Returns probs (n, vocab) and where the newest word looked (n, CONTEXT), averaged over the heads."""
    probs, look, _, _ = forward(X, L)
    return probs, look.mean(axis=1)

def wrongness(probs, Y):
    """How wrong the guesses were: -log of the chance it gave the right word. 0 = sure and right."""
    return -np.log(probs[np.arange(len(Y)), Y] + 1e-12).mean()

# ---------- LEARNING (11b part 3) ----------
PATIENCE = 5    # this many 1000-step batches with no gain on unseen lines = stuck at this learning rate
BAD_ROWS   = 8     # 13c: of each 128-guess batch, this many come from lines you graded bad
BAD_WEIGHT = 0.3   # 13f: was 0.1 (13c), to protect grammar when every word of a bad line was blamed. 13e blames only culprits
BAD_SURE   = 0.9   # 13c: caps the push when it was very sure of a bad word (the push grows as p/(1-p))
LR  = 0.2   # 1.0 got stuck bouncing around 2.9 on unseen lines; 0.2 settled to 2.49
MIN_LR = 0.001   # when stuck, halve the learning rate and keep going - but below this, stop for good
BAD_SLACK = 0.01   # 13d: a save may cost this much unseen wrongness if it got surer of "not this"
BAD_GAIN  = 0.001  # 13f: "less bad" must drop at least this much to count (was 0.002 - too big once bad sat near 5%)
age = 0     # how many learning steps it has taken

def gradients(X, L, Y, bad=None, T=None):
    """Guess, see how wrong, then send the blame backwards through every weight - down through
    layer 2, then layer 1, into the word meanings and places. Returns (loss, {name: blame}).
    bad (13c): True for rows from lines you graded bad. Those push the other way - see below."""
    n, rows = len(X), np.arange(len(X))
    bad = np.zeros(n, dtype=bool) if bad is None else bad
    probs, _, (z, h, x0, caches), tprobs = forward(X, L)
    T = np.full(n, -1) if T is None else T          # -1 = no part of speech known: no tag blame for that row
    loss = wrongness(probs[~bad], Y[~bad])          # the number it reports is still "how wrong on good lines"
    d = probs.copy(); d[rows, Y] -= 1               # good rows: blame that makes the right word MORE likely
    # bad rows: blame for -log(1 - p), "how sure it was of the word you said was bad".
    # Its blame is the good-row blame flipped and scaled by p/(1-p): if it barely expected that word
    # (p near 0) the push is almost nothing, so common words like "the" aren't punished just for showing up.
    p = np.minimum(probs[rows, Y], BAD_SURE)
    d[bad] *= -BAD_WEIGHT * (p / (1 - p))[bad, None]
    d /= n
    has = T >= 0
    dt = tprobs.copy(); dt[rows, np.maximum(T, 0)] -= 1   # blame that makes the right part of speech more likely
    dt[~has] = 0
    dt *= TAG_WEIGHT / n
    g = {"W2": h.T @ d, "b2": d.sum(axis=0), "W3": h.T @ dt, "b3": dt.sum(axis=0)}
    dh = (d @ W2.T + dt @ W3.T) * (1 - h ** 2)
    g["W1"], g["b1"] = z.T @ dh, dh.sum(axis=0)
    dz = dh @ W1.T
    dx = np.zeros_like(x0)
    dx[rows, L - 1] = dz[:, DIM:]                  # 'noticed' = top layer's newest word minus x0's...
    for i in reversed(range(LAYERS)):
        dx, dW = layer_backward(dx, LAYER[i], caches[i])
        for k_, v_ in dW.items():
            g[f"{k_}{i + 1}"] = v_
    dx[rows, L - 1] += dz[:, :DIM] - dz[:, DIM:]   # ...so the newest word's own meaning gets +newest, -noticed
    g["E"] = np.zeros_like(E); np.add.at(g["E"], X, dx)   # blame flows into word meanings...
    g["P"] = dx.sum(axis=0)                               # ...and into the position vectors
    return loss, g

def weights():
    """Every weight by name - the same names used in the save file."""
    named = {"E": E, "P": P, "W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}
    for i, W in enumerate(LAYER):
        named.update({f"{k}{i + 1}": W[k] for k in W})
    return named

OPTIM = os.environ.get("OPTIM", "sgd")   # 'sgd' (default: plain steps) or 'adam' (tested: makes training worse so far)
KEEP_PROGRESS = os.environ.get("KEEP_PROGRESS", "1") == "1"   # when stuck, keep training the live weights instead of rolling back
LIVE_FILE = "brain_live.npz"               # the live weights when KEEP_PROGRESS is on (not committed - too big to commit every run)
ADAM_M, ADAM_V, ADAM_T = {}, {}, {}

def learn(X, L, Y, lr, bad=None, T=None):
    global age
    loss, g = gradients(X, L, Y, bad, T)
    named = weights()
    if OPTIM == "adam":
        for name, dW in g.items():
            m = ADAM_M.get(name, np.zeros_like(dW)); v = ADAM_V.get(name, np.zeros_like(dW))
            t = ADAM_T.get(name, 0) + 1
            m = 0.9 * m + 0.1 * dW
            v = 0.999 * v + 0.001 * dW * dW
            ADAM_M[name], ADAM_V[name], ADAM_T[name] = m, v, t
            mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
            named[name] -= lr * mh / (np.sqrt(vh) + 1e-8)
    else:
        for name, dW in g.items():
            named[name] -= lr * dW
    age += 1
    return loss

GRADED_STUDY = False   # 'study N LR graded': train mostly on your good lines, save on agreement with your grades
GOOD_SPOTS = np.array([(i, t) for i in range(BAD_START) if LINES[i][0] == MINE_TAG and not held[i]
                       for t in range(1, len(LINE_IDS[i]))]).reshape(-1, 2)

def graded_agreement():
    """Agreement with your grades on the held-back 1-in-5 graded lines (1.0 = perfect). Same test as 'score'."""
    rows, goods = [], []
    for text, good in grades().items():
        words, _, _ = marked_words(text)
        if words and graded_test(text):
            ids = np.array([word_id[MINE_TAG]] + [word_id.get(w, unk) for w in words] + [word_id[NL]])
            for k in range(1, len(ids)):
                rows.append((ids, k))
            goods.append((good, len(rows) - (len(ids) - 1), len(rows)))
    X = np.full((len(rows), CONTEXT), word_id[PAD]); L = np.zeros(len(rows), dtype=int); Y = np.zeros(len(rows), dtype=int)
    for r, (ids, k) in enumerate(rows):
        seen = window(ids, k); X[r, :len(seen)] = seen; L[r] = len(seen); Y[r] = ids[k]
    s = np.concatenate([-np.log(guess(X[a:a + 1000], L[a:a + 1000])[0][np.arange(len(Y[a:a + 1000])), Y[a:a + 1000]] + 1e-12)
                        for a in range(0, len(Y), 1000)])   # in chunks: a full-size probability table is too big for memory
    per = [(g, s[a:b].mean()) for g, a, b in goods]
    good_s = [x for g, x in per if g]; bad_s = [x for g, x in per if not g]
    return float(np.mean([1.0 if g < b else 0.5 if g == b else 0.0 for g in good_s for b in bad_s])) if good_s and bad_s else 0.0

def study(steps, n=128):
    nb = BAD_ROWS if len(BAD_SPOTS) else 0
    for _ in range(steps):
        X, L, Y, T = batch(n - nb) if not GRADED_STUDY or not len(GOOD_SPOTS) else batch(n - nb - (n - nb) // 2)
        if GRADED_STUDY and len(GOOD_SPOTS):           # half the batch is your good lines, the rest keeps the English
            Xg, Lg, Yg, Tg = batch((n - nb) // 2, spots=GOOD_SPOTS)
            X, L, Y, T = np.concatenate([X, Xg]), np.concatenate([L, Lg]), np.concatenate([Y, Yg]), np.concatenate([T, Tg])
        bad = np.zeros(n, dtype=bool)
        if nb:                                     # 13c: a few "don't say this" guesses in every batch
            Xb, Lb, Yb, Tb = batch(nb, spots=BAD_SPOTS)
            X, L, Y, T = np.concatenate([X, Xb]), np.concatenate([L, Lb]), np.concatenate([Y, Yb]), np.concatenate([T, Tb])
            bad[-nb:] = True
        loss = learn(X, L, Y, LR, bad, T)
    return loss

def sureness_of_bad(BX, BL, BY):
    """13c: how sure it is of the words in your bad lines, on average. Should go DOWN as it learns."""
    return float(guess(BX, BL)[0][np.arange(len(BY)), BY].mean()) if len(BY) else 0.0

def tag_accuracy(X, L, T):
    """14: how often the tag head names the right part of speech, on guessed words that have a tag."""
    has = T >= 0
    if not has.any():
        return 0.0
    tp = forward(X[has], L[has])[3]
    return float((tp.argmax(axis=1) == T[has]).mean())

def healthy(loss):
    """False if the math blew up: one 'nan' (not a number) spreads through every weight it touches."""
    return np.isfinite(loss) and all(np.isfinite(W).all() for W in weights().values())

best_saved = np.inf   # unseen wrongness of the brain on disk, remembered between runs

def load_brain():
    """Pick up where it left off. Words it already knew keep their weights; new words start fresh.
    A brain saved before 11d (one head, no layers) keeps its word meanings, places and guessing layers,
    and gets fresh attention layers - and a fresh learning rate, since it's a new kind of brain."""
    global P, W1, b1, age, LR, CONVERTED, best_saved
    if not os.path.exists(ATTN_FILE):
        return
    with np.load(ATTN_FILE) as f:        # read every array ONCE, then let go of the file
        d = {k: f[k] for k in f.files}    # (f["W2"] re-reads it from disk on every use - 7,000 times in the loop below)
    if "W2" not in d:               # 11a's file: nothing had learned yet
        return
    old = {w: i for i, w in enumerate(d["vocab"])}
    h_old = d["W2"].shape[0]              # how many thinking neurons the saved brain had
    for w, i in word_id.items():          # vocab changes as thoughts.txt grows, so match word by word
        if w in old:
            E[i] = d["E"][old[w]]
            W2[:h_old, i] = d["W2"][:, old[w]]   # old neurons keep their say; new ones are filled in below
            b2[i] = d["b2"][old[w]]
    W2[h_old:, :] = 0                     # new neurons start with zero say, so the brain guesses exactly as before
    P = d["P"].copy()
    age = int(d["age"])
    if "W3" in d and d["W3"].shape == W3.shape:   # 14: brains saved before the tag head start it fresh
        W3[:] = d["W3"]; b3[:] = d["b3"]
    if "Wq1" in d:                  # an 11d brain: everything carries over
        W1[:, :h_old] = d["W1"]           # old neurons keep what they learned
        b1[:h_old] = d["b1"]              # new columns keep their fresh random start from the top
        for i, W in enumerate(LAYER):
            for k in W:
                W[k] = d[f"{k}{i + 1}"].copy()
        if "lr" in d:
            LR = float(d["lr"])           # if it ever had to slow down, it stays slowed down
        if "best" in d and str(d.get("test", "")) == TEST_KEY:
            best_saved = float(d["best"]) # the score to beat - but only if it was scored on this same test
    else:                                 # a one-head brain: its guessing layer still knows the newest word
        W1[:DIM, :h_old], b1[:h_old] = d["W1"][:DIM], d["b1"]
        CONVERTED = True

CONVERTED = False   # True when the file on disk is still the old one-head kind

def save():
    """Write to a temp file first, then swap it in, so anyone reading (say, while study runs)
    never catches a half-written brain."""
    tmp = ATTN_FILE + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, vocab=np.array(vocab), age=age, lr=LR, best=best_saved, test=TEST_KEY,
                 **{name: W for name, W in weights().items()})
    for tries in range(10):
        try:
            os.replace(tmp, ATTN_FILE)    # the swap is all-or-nothing
            return
        except PermissionError:           # Windows: someone has it open for a moment - wait and retry
            time.sleep(0.5)
    print(f"  !! couldn't swap in the new save - it's sitting in {tmp}")

load_brain()

# ---------- SAYING (11e) ----------
TEMPERATURE = 0.8   # same as mind.py's speak(): lower plays it safe, higher takes chances
NEVER_SAY = [word_id[PAD], unk] + [word_id[t] for t in TAGS]   # filler, "don't know", and tags aren't words

def say(start, tag=MINE_TAG, max_words=25, temperature=TEMPERATURE):
    """Begin a line with a tag and some words, then guess the next word, add it, and guess again,
    until it says <n> (end of line). Every guess looks back over the whole line so far."""
    ids = [word_id[tag]] + [word_id.get(w, unk) for w in tokenize(start)]
    for _ in range(max_words):
        seen = window(np.array(ids), len(ids))             # everything so far (tag pinned to the front)
        X = np.full((1, CONTEXT), word_id[PAD])
        X[0, :len(seen)] = seen
        probs = guess(X, np.array([len(seen)]))[0][0]
        probs[NEVER_SAY] = 0
        probs = probs ** (1 / temperature)                 # temperature bends the chances before picking
        probs /= probs.sum()
        nxt = rng.choice(len(vocab), p=probs)              # roll the dice, weighted by its chances
        if nxt == word_id[NL]:
            break
        ids.append(nxt)
    return " ".join(vocab[i] for i in ids[1:])

# ---------- SHOW WHAT WE BUILT ----------
if __name__ == "__main__" and sys.argv[1:2] == ["study"]:
    total = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    GRADED_STUDY = "ungraded" not in sys.argv[3:]   # graded is the default: saves and stops follow your grades; "ungraded" restores the Grimm test
    nums = [a for a in sys.argv[3:] if a not in ("graded", "ungraded")]
    if OPTIM == "adam":
        MIN_LR = 0.0001                            # Adam steps are smaller in size: stop at a lower rate
        if not nums:
            LR = 0.001                             # Adam's own starting rate (the saved rate is from the old plain steps)
    if nums:
        LR = float(nums[0])                        # 'study 300000 0.1' = start this run at a faster learning rate
    SX, SL, SY, _ = batch(2000)                       # fixed spots it studies, so the numbers are comparable
    CX, CL, CY, CT = batch(2000, spots=HELD_SPOTS, seed=0)   # fixed spots it NEVER studies - the same ones every run
    BX, BL, BY, _ = batch(500, spots=BAD_SPOTS, seed=0) if len(BAD_SPOTS) else batch(0)   # 13c: spots from bad lines
    if CONVERTED:
        shutil.copy(ATTN_FILE, OLD_BRAIN_FILE)    # keep the one-head brain, in case the bigger one does worse
        save()                                     # write it as an 11d brain now, so 'go back to the best save' works
        print(f"\nGrew the one-head brain into {HEADS} heads x {LAYERS} layers. Word meanings kept, attention starts fresh.")
    print(f"\nStudying {total:,} steps from age {age:,} at learning rate {LR:g}. "
          f"{len(HELD_SPOTS):,} spots held back as a test.")
    last_good = wrongness(guess(SX, SL)[0], SY)
    print(f"  wrongness: studied lines {last_good:.2f}, unseen lines {wrongness(guess(CX, CL)[0], CY):.2f}")
    print(f"  {len(LINE_IDS) - BAD_START} lines you graded bad ({BAD_MARKED} with [brackets]), {len(BAD_SPOTS)} words blamed:"
          f" {BAD_ROWS} of every 128 guesses say 'not this'. Sureness of bad words: {sureness_of_bad(BX, BL, BY):.1%}")
    best_unseen = (1 - graded_agreement()) if GRADED_STUDY else min(best_saved, wrongness(guess(CX, CL)[0], CY))   # the number that matters - and a restart can't lower the bar
    best_bad = sureness_of_bad(BX, BL, BY)           # 13d: the lowest sureness of bad words so far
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
        unseen = (1 - graded_agreement()) if GRADED_STUDY else wrongness(probs, CY)
        bad = sureness_of_bad(BX, BL, BY)
        if unseen < best_unseen:                   # better on new lines: this is the brain worth keeping
            best_unseen, best_bad, stale = unseen, bad, 0
            best_saved = unseen
            save()
            mark = "saved"
        elif len(BAD_SPOTS) and bad < best_bad - BAD_GAIN and unseen < best_unseen + BAD_SLACK:
            best_bad, stale = bad, 0               # 13d: same grammar, fewer bad words - worth keeping too
            save()
            mark = "saved (less bad)"
        else:                                      # better at its homework, not at new lines: don't save it
            stale += 1
            mark = f"not saved ({stale}/{PATIENCE})"
        tacc = tag_accuracy(CX, CL, CT)
        print(f"  studied {min(done + 1000, total):>7,}/{total:,}   wrongness: studied {now:.2f}"
              f"  unseen {unseen:.2f}   bad {bad:.1%}   sharpest look {w.max(axis=1).mean():.0%}   tags {tacc:.0%}   age {age:,}   {mark}")
        if stale >= PATIENCE:                      # stuck: smaller steps can still settle into a better spot
            if LR / 2 < MIN_LR:
                print(f"  unseen hasn't improved in {PATIENCE} batches, even at learning rate {LR:g}. Stopping.")
                break
            slower = LR / 2
            LR = slower
            if KEEP_PROGRESS:
                stale = 0
                print(f"  stuck - keeping the live weights (age {age:,}) and slowing down to {LR:g}")
                continue
            load_brain()                           # back to the best brain, then carry on more carefully
            save()
            stale = 0
            last_good = wrongness(guess(SX, SL)[0], SY)
            print(f"  stuck - back to the best save (age {age:,}) and slowing down to {LR:g}")
    if KEEP_PROGRESS:
        np.savez(LIVE_FILE, **{k: v for k, v in weights().items()}, vocab=np.array(vocab), age=age, lr=LR)
        print(f"  live weights at age {age:,} kept in {LIVE_FILE} (not the saved brain)")
    load_brain()                                   # finish on the best save, not the last thing it studied
    print(f"  kept the brain at age {age:,}, unseen wrongness {best_unseen:.2f}")
    probs, w = guess(CX, CL)
    i = int(np.argmax(CL >= 12))          # show one long line it never studied: where did it look?
    print(f"\nAfter: {' '.join(vocab[k] for k in CX[i, :CL[i]])}  ->  ?")
    print("  looked at: " + "  ".join(f"{vocab[CX[i, p]]} {w[i, p]:.0%}" for p in np.argsort(-w[i])[:5]))
    print("  guessed:   " + "  ".join(f"{vocab[k]} {probs[i, k]:.0%}" for k in np.argsort(-probs[i])[:5])
          + f"   (answer: {vocab[CY[i]]})")

elif __name__ == "__main__" and sys.argv[1:2] == ["say"]:
    words = sys.argv[2:]
    tag = MINE_TAG
    if words and words[0].endswith(":") and f"<{words[0][:-1]}>" in TAGS:   # 'say grimm: the king'
        tag = f"<{words.pop(0)[:-1]}>"
    print(f"\nAge {age:,}, speaking as {tag}:")
    for _ in range(3):
        print("  " + say(" ".join(words), tag))
elif __name__ == "__main__" and sys.argv[1:2] == ["selfgrade"]:
    # 16: the brain grades the ungraded lines in rate.txt itself, only where it is reliable (see the cutoffs).
    # Confident calls go to selfgraded.txt, which training never reads. Everything in the middle stays in rate.txt for you.
    SELF_BAD  = float(os.environ.get("SELF_BAD", "3.6"))    # surprised this much or more: bad (98% right on your held-out grades)
    SELF_GOOD = float(os.environ.get("SELF_GOOD", "2.2"))   # less surprised than this: good (96% right, but few lines)
    SELF_FILE = "selfgraded.txt"
    def surprise_of(words):
        ids = np.array([word_id[MINE_TAG]] + [word_id.get(w, unk) for w in words] + [word_id[NL]])
        X = np.full((len(ids) - 1, CONTEXT), word_id[PAD]); L = np.zeros(len(ids) - 1, dtype=int)
        for row, k in enumerate(range(1, len(ids))):
            seen = window(ids, k); X[row, :len(seen)] = seen; L[row] = len(seen)
        probs = guess(X, L)[0]
        return float(-np.log(probs[np.arange(len(ids) - 1), ids[1:]] + 1e-12).mean())
    lines = open(RATE_FILE, encoding="utf-8").read().split("\n")
    keep, calls = [], {"good": 0, "bad": 0, "middle": 0}
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    out_rows = []
    for l in lines:
        if not l.startswith("- "):
            keep.append(l); continue
        text = l[2:]
        words, _, _ = marked_words(text)
        if not words:
            keep.append(l); continue
        sv = surprise_of(words)
        if sv >= SELF_BAD:
            calls["bad"] += 1; out_rows.append(f"{stamp}\tself-bad\t{text}\t{sv:.2f}")
        elif sv < SELF_GOOD:
            calls["good"] += 1; out_rows.append(f"{stamp}\tself-good\t{text}\t{sv:.2f}")
        else:
            calls["middle"] += 1; keep.append(l)
    if out_rows:
        with open(SELF_FILE, "a", encoding="utf-8") as f:
            f.write("\n".join(out_rows) + "\n")
    open(RATE_FILE, "w", encoding="utf-8").write("\n".join(keep))
    print(f"self-graded: {calls['bad']} bad and {calls['good']} good written to {SELF_FILE}; {calls['middle']} left in {RATE_FILE} for you")
elif __name__ == "__main__" and sys.argv[1:2] == ["score"]:
    # step 1 of self-grading: how surprised the brain is by each line you graded, on the held-back 1-in-5 it never trained on.
    # agreement = chance a random good line is less surprising than a random bad one (0.5 = guessing, 1.0 = perfect)
    def surprise(words):
        """average -log chance it gave each word of the line, guessing each word from the words before it"""
        ids = np.array([word_id[MINE_TAG]] + [word_id.get(w, unk) for w in words] + [word_id[NL]])
        X = np.full((len(ids) - 1, CONTEXT), word_id[PAD])
        L = np.zeros(len(ids) - 1, dtype=int)
        for row, k in enumerate(range(1, len(ids))):
            seen = window(ids, k)
            X[row, :len(seen)] = seen
            L[row] = len(seen)
        probs = guess(X, L)[0]
        return -np.log(probs[np.arange(len(ids) - 1), ids[1:]] + 1e-12).mean()
    scored = []
    for text, good in grades().items():
        words, _, _ = marked_words(text)
        if words and graded_test(text):
            scored.append((surprise(words), good))
    good_s = [s for s, g in scored if g]
    bad_s = [s for s, g in scored if not g]
    print(f"\nAge {age:,}: surprise on {len(good_s)} good and {len(bad_s)} bad graded lines")
    if good_s and bad_s:
        print(f"  mean surprise: good {np.mean(good_s):.2f}   bad {np.mean(bad_s):.2f}")
        agree = np.mean([1.0 if g < b else 0.5 if g == b else 0.0 for g in good_s for b in bad_s])
        print(f"  agreement with your grades: {agree:.2f}   (0.50 = no better than a coin, 1.00 = perfect)")
    else:
        print("  need both good and bad graded lines to measure agreement")

elif __name__ == "__main__" and sys.argv[1:2] == ["think"]:
    # 13a: say N lines into rate.txt, then walk away. You grade them later, whenever you have a minute.
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    waiting = [l for l in load(RATE_FILE).splitlines() if l.startswith("- ")]   # ungraded ones stay
    new = []
    for _ in range(n):
        tag = TAGS[rng.integers(len(TAGS))]        # a different voice each time: alice, osha, mine...
        line = say("", tag)
        if line:
            new.append(f"- {line}")
    with open(RATE_FILE, "w", encoding="utf-8") as f:
        f.write(RATE_HEADER + "\n" + "".join(l + "\n" for l in waiting + new))
    print(f"\nAge {age:,}: wrote {len(new)} new thoughts to {RATE_FILE} ({len(waiting) + len(new)} waiting for a grade).")

elif __name__ == "__main__" and sys.argv[1:2] == ["grades"]:
    # 13b: file the g/b lines from rate.txt into conversations.txt, the same log mind.py's 'good'/'bad' use.
    keep, got = [], {"good": 0, "bad": 0}
    for l in load(RATE_FILE).splitlines():
        if l[:2] in ("g ", "b "):
            who = "good" if l[0] == "g" else "bad"
            with open(CONVO_FILE, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{who}\t{l[2:].strip()}\n")
            got[who] += 1
        elif l.startswith("- "):
            keep.append(l)                         # not graded yet - leave it for next time
    with open(RATE_FILE, "w", encoding="utf-8") as f:
        f.write(RATE_HEADER + "\n" + "".join(l + "\n" for l in keep))
    print(f"\nFiled {got['good']} good and {got['bad']} bad. {len(keep)} still waiting in {RATE_FILE}.")

elif __name__ == "__main__":
    print(f"\n{len(LINES):,} lines, {len(SPOTS):,} spots to guess, {len(vocab):,} words. Tags: {' '.join(TAGS)}")
    lengths = np.array([len(ids) for ids in LINE_IDS])
    print(f"Lines run {lengths.mean():.0f} words on average, longest {lengths.max()}. "
          f"{(lengths > 6).mean():.0%} are longer than the old brain's 6-word view, "
          f"{(lengths > CONTEXT).mean():.0%} longer than the new {CONTEXT}.")

    # one example guess, laid out the way the attention head will see it
    X, L, Y, _ = batch(1)
    while L[0] < 12:                     # pick one deep enough into a line to be interesting
        X, L, Y, _ = batch(1)
    seen = [vocab[k] for k in X[0, :L[0]]]
    print(f"\nExample: after these {L[0]} words it must guess '{vocab[Y[0]]}':")
    print("  " + " ".join(f"{p}:{w}" for p, w in enumerate(seen)))
    print(f"  the old brain would only see: {' '.join(seen[1:][-6:])}")

    x = embed(X)
    print(f"\nembed() gives shape {x.shape}: {CONTEXT} slots x {DIM} numbers each "
          f"({L[0]} real, {CONTEXT - L[0]} padding)")

    noticed, look, _ = attend(X, L)
    w = look.mean(axis=1)
    print(f"\nattend() -> noticed {noticed.shape}, {HEADS} heads x {LAYERS} layers. Where the newest word looked, heads averaged:")
    for p in np.argsort(-w[0])[:5]:
        print(f"  {p:>2}:{vocab[X[0, p]]:<12} {w[0, p]:6.1%}")
    print(f"  padding got {w[0, L[0]:].sum():.1%}, all real words together {w[0, :L[0]].sum():.1%}")

    probs, _ = guess(X, L)
    top = np.argsort(-probs[0])[:5]
    print(f"\nguess() for the next word (right answer '{vocab[Y[0]]}'):  "
          + "  ".join(f"{vocab[k]} {probs[0, k]:.2%}" for k in top))
    BX, BL, BY, _ = batch(512)
    print(f"wrongness on 512 random spots: {wrongness(guess(BX, BL)[0], BY):.2f}   "
          f"(pure coin-flip over {len(vocab):,} words would be {np.log(len(vocab)):.2f})")

    # proof that place matters: the same word at two spots is now two different vectors
    w = word_id.get("the", 3)
    a, b = E[w] + P[1], E[w] + P[10]
    print(f"'{vocab[w]}' at spot 1 vs spot 10: similarity {a @ b / np.linalg.norm(a) / np.linalg.norm(b):.2f} "
          f"(1.00 would mean it can't tell where it is)")

    save()
    print(f"\nSaved {ATTN_FILE} at age {age:,}. mind.py and its brain weren't touched.")
