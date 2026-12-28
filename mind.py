import os
import re
import sys
import time
import select
import shutil
import numpy as np
from lookup import lookup, best_meaning   # Step 12: the dictionary + encyclopedia in reference/

BRAIN_FILE    = "brain_words.npz"  # the word-brain (old brain.npz is kept as an archive)
LIBRARY_FILE  = "library.txt"      # everything YOU have told it
TEACH_FILE    = "teach.txt"        # inbox
THOUGHTS_FILE = "thoughts.txt"     # its own kept ideas
RATE_FILE     = "rate.txt"         # kept daydreams wait here to be graded (by you on your phone, or by attend.py selfgrade)
BOOKS_DIR     = "books"            # whole books it reads (.txt files)
ASKED_FILE    = "questions.txt"    # words it has already asked you about
BACKUP_DIR    = "backups"          # dated copies of the brain, one per day
KEEP_BACKUPS  = 7                  # how many days of backups to keep
WAITING_FILE  = "waiting.txt"      # questions it saved up while you were away
ANSWERS_FILE  = "answers.txt"      # fill-in-the-blank sheet of those questions, for you to answer any time
MAX_WAITING   = 10                 # stop asking once this many are waiting
CONVO_FILE    = "conversations.txt"  # every exchange and every good/bad grade, with a timestamp
IDLE_SECONDS  = 15
DREAM_SHARE   = 0.15   # was 0.2
BOOK_SHARE    = 0.65   # was 0.5  -> library drops from 30% to 20%
MIN_COUNT     = 3                  # a book word must show up this many times to earn a slot
CURIOUS_SHARE = 0.3                # when it's quiet: 30% of the time it asks, 70% it daydreams
FEEDBACK_STEPS = 20                # how hard one 'good' or 'bad' pushes
FEEDBACK_LR   = 0.05
REFLECT_SHARE = 0.2                # when it's quiet: 20% of daydream time goes to rereading graded lines
REFLECT_STEPS = 2                  # much gentler than a live grade (20): it comes back to each line many times
RECALL_SURE   = 0.5                # how close a memory must be before it says "that reminds me"
RUT_WORDS     = 4                  # a new thought can't share a run this long with a thought it already kept
CONTEXT = 6       # how many WORDS it looks back at
DIM     = 32      # size of each word's meaning vector (embedding)
HIDDEN  = 128
NL      = "<n>"   # special word meaning "end of line"
UNK     = "<?>"   # stand-in for rare words it hasn't earned yet
rng = np.random.default_rng()

# ---------- WORDS ----------
def tokenize(text):
    """'The motor stops.' -> ['the', 'motor', 'stops', '.']"""
    out = []
    for line in text.lower().splitlines():
        words = re.findall(r"[a-z0-9']+|[.,!?]", line)
        if words:
            out += words + [NL]
    return out

def detokenize(words):
    s = " ".join(w for w in words if w != NL)
    return re.sub(r" ([.,!?])", r"\1", s)

# ---------- WAKE UP ----------
if os.path.exists(BRAIN_FILE):
    with np.load(BRAIN_FILE) as saved:       # "with" closes the file as soon as we're done
     vocab = list(saved["vocab"])
     E, W1, b1, W2, b2 = (saved[k] for k in ("E", "W1", "b1", "W2", "b2"))
     age = int(saved["age"])
    print(f"Woke up. I know {len(vocab)} words and remember {age} steps of learning.")
else:
    vocab = [NL]
    E  = np.zeros((0, DIM))
    W1 = rng.normal(0, 0.1, (CONTEXT * DIM, HIDDEN))
    b1 = np.zeros(HIDDEN)
    W2 = np.zeros((HIDDEN, 0))
    b2 = np.zeros(0)
    age = 0
    print("Born again as a word-brain. My memories are still in the library.")

word_id = {w: i for i, w in enumerate(vocab)}

def grow(words):
    """New word? Give it a slot at the END. Old words never move."""
    global E, W2, b2
    for w in words:
        if w not in word_id:
            word_id[w] = len(vocab)
            vocab.append(w)
    new = len(vocab) - len(E)
    if new > 0:
        E  = np.vstack([E,  rng.normal(0, 0.1, (new, DIM))])
        W2 = np.hstack([W2, rng.normal(0, 0.1, (HIDDEN, new))])
        b2 = np.concatenate([b2, np.zeros(new)])
        print(f"  (learned {new:,} new word{'s' if new > 1 else ''}, I know {len(vocab):,} now)")

grow([UNK])

def backup():
    """Once a day, copy the brain into backups/ before it gets overwritten. Keep the last week."""
    if not os.path.exists(BRAIN_FILE):
        return                                   # nothing to back up yet
    os.makedirs(BACKUP_DIR, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    copy = os.path.join(BACKUP_DIR, f"brain_words_{today}.npz")
    if os.path.exists(copy):
        return                                   # already backed up today
    shutil.copy2(BRAIN_FILE, copy)
    print(f"  (backed up the brain to {copy})")
    old = sorted(f for f in os.listdir(BACKUP_DIR) if f.startswith("brain_words_"))
    for name in old[:-KEEP_BACKUPS]:             # dates sort as text, so this is everything but the newest 7
        os.remove(os.path.join(BACKUP_DIR, name))

def save():
    """Write to a spare file first, then swap it in. A failed save can never wreck the real brain."""
    backup()
    tmp = BRAIN_FILE.replace(".npz", ".tmp.npz")
    error = None
    for attempt in range(5):
        try:
            np.savez(tmp, vocab=np.array(vocab), E=E, W1=W1, b1=b1, W2=W2, b2=b2, age=age)
            os.replace(tmp, BRAIN_FILE)      # the swap is instant: old brain or new, never half
            return
        except OSError as err:
            error = err
            time.sleep(0.5)                  # something else had the file open; wait and retry
    print(f"  (couldn't save just now: {error}. I'll try again next cycle.)")

# ---------- MEMORY ----------
def load(path):
    return open(path, encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""

def log(who, text):
    """One line per event: time <tab> who <tab> what. who is 'you', 'brain', 'good' or 'bad'.
    Tabs make it easy for the brain to read its own history back later."""
    with open(CONVO_FILE, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{who}\t{text}\n")

def remember(new_text):
    text = new_text.strip()
    if not text:
        return
    old = load(LIBRARY_FILE)
    lead = "\n" if old and not old.endswith("\n") else ""
    with open(LIBRARY_FILE, "a", encoding="utf-8") as f:
        f.write(lead + text.lower() + "\n")
    grow(tokenize(text))

inbox = load(TEACH_FILE).strip()
if inbox:
    remember(inbox)
    open(TEACH_FILE, "w").close()
    print("Read my inbox and filed it in the library.")

grow(tokenize(load(LIBRARY_FILE)) + tokenize(load(THOUGHTS_FILE)))

# ---------- BOOKS ----------
def strip_gutenberg(text):
    """Cut off the license text Project Gutenberg wraps around every book."""
    start = text.find("*** START OF")
    if start != -1:
        text = text[text.find("\n", start) + 1:]
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return text

def book_sentences(text):
    """Books wrap lines at ~70 characters. Re-join each paragraph, then split it into sentences."""
    sentences = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        for s in re.split(r"(?<=[.!?])\s+", para):
            words = s.split()
            numbery = sum(any(c.isdigit() for c in w) for w in words)
            if len(words) >= 4 and numbery <= len(words) // 3 and "copyright" not in s.lower():
                sentences.append(s)
    return sentences

def read_books():
    if not os.path.isdir(BOOKS_DIR):
        return []
    sentences = []
    for name in sorted(os.listdir(BOOKS_DIR)):
        if name.endswith(".txt"):
            s = book_sentences(strip_gutenberg(load(os.path.join(BOOKS_DIR, name))))
            sentences += s
            print(f"  read {name}: {len(s):,} sentences")
    return sentences

BOOK_LINES = read_books()
counts = {}                    # how often each word shows up in the books (recall uses this too)
if BOOK_LINES:
    for w in tokenize("\n".join(BOOK_LINES)):
        counts[w] = counts.get(w, 0) + 1
    grow([w for w, c in counts.items() if c >= MIN_COUNT])   # common words only

# ---------- THINKING ----------
def think(ctx):
    """ctx: rows of CONTEXT word ids -> probabilities for the next word"""
    x = E[ctx].reshape(len(ctx), CONTEXT * DIM)   # look up each word's meaning, line them up
    h = np.tanh(x @ W1 + b1)
    scores = h @ W2 + b2
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return x, h, e / e.sum(axis=1, keepdims=True)

def speak(seed_words, max_words=25, temperature=0.8):
    ctx = [word_id[NL]] * CONTEXT + [word_id[w] for w in seed_words if w in word_id]
    reply = []
    for _ in range(max_words):
        _, _, probs = think(np.array([ctx[-CONTEXT:]]))
        p = probs[0] ** (1 / temperature)     # temperature < 1 = more careful choices
        p[word_id[UNK]] = 0                   # never say "<?>" out loud
        p /= p.sum()
        nxt = rng.choice(len(vocab), p=p)
        if vocab[nxt] == NL:
            if reply:
                break
            continue
        reply.append(vocab[nxt])
        ctx.append(nxt)
    return reply

def similar(word, n=6):
    """Which words does it expect in the same places? (closest output vectors)"""
    if word not in word_id:
        return []
    M = W2.T                                  # one row per word: "when do I predict this?"
    v = M[word_id[word]]
    sims = (M @ v) / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
    order = np.argsort(-sims)
    return [vocab[i] for i in order if vocab[i] != word and vocab[i][0].isalnum()][:n]

QUESTION_WORDS = ("what", "who", "where", "when", "why", "how", "is", "are", "do", "does", "can")

def is_question(text):
    """Questions are for asking, not for filing in the library."""
    words = tokenize(text)
    return text.strip().endswith("?") or (len(words) > 0 and words[0] in QUESTION_WORDS)

# ---------- RECALL ----------
def recall(said):
    """Which library memory is closest to what you just said? Returns (memory, how sure 0-1)."""
    unit = W2.T / (np.linalg.norm(W2.T, axis=1, keepdims=True) + 1e-9)    # each word's "meaning", length 1
    asked = [w for w in tokenize(said)[:-1] if w in word_id and w[0].isalnum()]
    if not asked:
        return None, 0.0
    weight = np.array([1 / np.log(2 + counts.get(w, 0)) for w in asked])  # rare words count more than "the"
    best, best_score = None, 0.0
    for memory in load(LIBRARY_FILE).splitlines():
        if memory.strip() == said.strip().lower():   # that's just you, repeating yourself
            continue
        words = [w for w in tokenize(memory)[:-1] if w in word_id]
        if not words:
            continue
        sims = unit[[word_id[w] for w in asked]] @ unit[[word_id[w] for w in words]].T
        score = (weight * sims.max(axis=1)).sum() / weight.sum()            # each of your words finds its best partner
        if score > best_score:
            best, best_score = memory, score
    return best, best_score

# ---------- STUDY (library + books + dreams) ----------
def lessons(text):
    unk = word_id[UNK]
    ids = [word_id[NL]] * CONTEXT + [word_id.get(w, unk) for w in tokenize(text)]
    ids = np.array(ids)
    if len(ids) <= CONTEXT:
        return None, None
    starts = np.arange(len(ids) - CONTEXT)
    X = np.stack([ids[s:s + CONTEXT] for s in starts])
    Y = ids[starts + CONTEXT]
    return X, Y

BOOK_LESSONS = lessons("\n".join(BOOK_LINES)) if BOOK_LINES else (None, None)   # built once

def pick(X, Y, n):
    i = rng.integers(len(X), size=n)
    return X[i], Y[i]

def study(steps=300, batch=128, lr=0.1):
    """Each batch mixes three sources: what you told it, what it read, and its own dreams."""
    global E, W1, b1, W2, b2, age
    LX, LY = lessons(load(LIBRARY_FILE))
    DX, DY = lessons(load(THOUGHTS_FILE))
    BX, BY = BOOK_LESSONS
    if LX is None:
        return None
    n_dream = int(batch * DREAM_SHARE) if DX is not None else 0
    n_book  = int(batch * BOOK_SHARE) if BX is not None else 0
    n_lib   = batch - n_dream - n_book
    for _ in range(steps):
        X, Y = pick(LX, LY, n_lib)
        if n_book:
            bx, by = pick(BX, BY, n_book)
            X, Y = np.vstack([X, bx]), np.concatenate([Y, by])
        if n_dream:
            ddx, ddy = pick(DX, DY, n_dream)
            X, Y = np.vstack([X, ddx]), np.concatenate([Y, ddy])
        loss = learn(X, Y, lr)
    return loss

def learn(X, Y, lr, unlearn=False):
    """One step of backprop. unlearn=True runs it backwards: make these words LESS likely."""
    global E, W1, b1, W2, b2, age
    x, h, probs = think(X)
    rows = np.arange(len(Y))
    p = probs[rows, Y]                        # how likely it thought each right answer was
    loss = -np.log(p + 1e-12).mean()
    d = probs.copy(); d[rows, Y] -= 1
    if unlearn:
        d *= -np.minimum(p / (1 - p + 1e-9), 5)[:, None]   # flip the push; ease off once the word is unlikely
    d /= len(Y)
    dW2 = h.T @ d; db2 = d.sum(axis=0)
    dh = (d @ W2.T) * (1 - h ** 2)
    dW1 = x.T @ dh; db1 = dh.sum(axis=0)
    dx = (dh @ W1.T).reshape(len(X), CONTEXT, DIM)
    dE = np.zeros_like(E)
    np.add.at(dE, X, dx)                      # blame flows all the way back into word meanings
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2
    E  -= lr * dE
    age += 1
    return loss

# ---------- FEEDBACK (you grade it) ----------
last = None    # the last thing it said: (seed words, the words it chose, the line as printed)

def reply_lessons(seed, words):
    """Rebuild the exact choices it made: each row = the 6 words it was looking at, Y = the word it picked."""
    ids = [word_id[NL]] * CONTEXT + [word_id[w] for w in seed + words if w in word_id]
    first = len(ids) - len([w for w in words if w in word_id])
    X = np.array([ids[i - CONTEXT:i] for i in range(first, len(ids))])
    Y = np.array(ids[first:])
    return X, Y

def chance(X, Y):
    """Average chance it gives each word of that reply, as a percent."""
    _, _, probs = think(X)
    return 100 * np.exp(np.log(probs[np.arange(len(Y)), Y] + 1e-12).mean())

def grade(good):
    if last is None:
        print("brain> I haven't said anything yet.")
        return
    seed, words, line = last
    X, Y = reply_lessons(seed, words)
    if len(Y) == 0:
        return
    before = chance(X, Y)
    for _ in range(FEEDBACK_STEPS):
        learn(X, Y, FEEDBACK_LR, unlearn=not good)
    after = chance(X, Y)
    if not good:                              # a bad thought doesn't get to stay in the notebook
        old = load(THOUGHTS_FILE).splitlines()
        if line in old:
            with open(THOUGHTS_FILE, "w", encoding="utf-8") as f:
                f.write("".join(t + "\n" for t in old if t != line))
            print("  (crossed it out of my thoughts)")
    log("good" if good else "bad", line)      # the graded line goes with the grade, even if it was a daydream
    print(f"brain> {'thanks, I will say more like that' if good else 'ok, I will say less like that'}"
          f"   [each word {before:.1f}% -> {after:.1f}% likely]")

# ---------- REFLECTION (it rereads its own history) ----------
def graded_lines():
    """Read conversations.txt and return {line: True for good / False for bad}. The latest grade wins."""
    verdict = {}
    for row in load(CONVO_FILE).splitlines():
        parts = row.split("\t", 2)
        if len(parts) == 3 and parts[1] in ("good", "bad"):
            verdict[parts[2]] = parts[1] == "good"
    return verdict

def reflect():
    """Pick one line you graded and nudge it again: more like the good ones, less like the bad ones."""
    verdict = graded_lines()
    if not verdict:
        return False
    line = list(verdict)[rng.integers(len(verdict))]
    good = verdict[line]
    X, Y = lessons(line)
    if Y is None:
        return False
    before = chance(X, Y)
    for _ in range(REFLECT_STEPS):
        learn(X, Y, FEEDBACK_LR, unlearn=not good)
    after = chance(X, Y)
    print(f"\n  (remembering) you said '{'good' if good else 'bad'}' to: {line}"
          f"\n  (each word {before:.1f}% -> {after:.1f}% likely)")
    return True

# ---------- CURIOSITY (it asks you) ----------
pending = None   # the word it's waiting for you to explain

def puzzlement(word, most=300):
    """When this word comes next in a book, how often does it guess it? Returns N for '1 in N'."""
    BX, BY = BOOK_LESSONS
    if BX is None or word not in word_id:
        return None
    rows = np.flatnonzero(BY == word_id[word])[:most]
    if len(rows) == 0:
        return None
    _, _, probs = think(BX[rows])
    return float(np.exp(-np.log(probs[np.arange(len(rows)), BY[rows]] + 1e-12).mean()))

def most_puzzling(sample=5000):
    """Read 5,000 random spots in the books and find the words it's worst at guessing."""
    BX, BY = BOOK_LESSONS
    if BX is None:
        return []
    i = rng.integers(len(BX), size=min(sample, len(BX)))
    X, Y = BX[i], BY[i]
    total = np.zeros(len(vocab)); seen = np.zeros(len(vocab))
    for s in range(0, len(Y), 5000):                  # 5,000 at a time so memory stays small
        _, _, probs = think(X[s:s + 5000])
        y = Y[s:s + 5000]
        np.add.at(total, y, -np.log(probs[np.arange(len(y)), y] + 1e-12))   # surprise, added up per word
        np.add.at(seen, y, 1)
    already = set(tokenize(load(LIBRARY_FILE))) | set(load(ASKED_FILE).split())
    found = [(total[k] / seen[k], vocab[k]) for k in np.flatnonzero(seen >= 2)
             if vocab[k].isalpha() and len(vocab[k]) >= 4 and vocab[k] not in already]
    return sorted(found, reverse=True)

def ask(word):
    """Remember that it asked, so it never asks the same word twice."""
    global pending
    pending = word
    with open(ASKED_FILE, "a", encoding="utf-8") as f:
        f.write(word + "\n")

waiting  = load(WAITING_FILE).split()    # questions saved from last time
quizzing = False                         # True while you're going through the list

ANSWERS_HEADER = "# write what each word means after its colon, then save. I learn them when I start, or type 'answers'."

def write_answers(keep_filled=True):
    """One 'word: ' line per waiting question. Lines you've filled in stay until I've learned them."""
    lines = [l for l in load(ANSWERS_FILE).splitlines()
             if keep_filled and not l.startswith("#") and l.partition(":")[2].strip()]
    have = {l.partition(":")[0].strip().lower() for l in lines}
    lines += [f"{w}: " for w in waiting if w not in have]
    with open(ANSWERS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join([ANSWERS_HEADER] + lines) + "\n")

def save_waiting():
    with open(WAITING_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(waiting))
    write_answers()

def read_answers():
    """File every filled-in answer like a chat answer, then clear the sheet down to what's still waiting."""
    learned = []
    for line in load(ANSWERS_FILE).splitlines():
        word, _, meaning = line.partition(":")
        word, meaning = word.strip().lower(), meaning.strip()
        if line.startswith("#") or not word or len(meaning.split()) < 2:   # blank, or one word = a slip
            continue
        remember(f"{word}: {meaning}")
        log("you", f"{word}: {meaning}")
        learned.append(word)
        if word in waiting:
            waiting.remove(word)
    with open(WAITING_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(waiting))
    write_answers(keep_filled=False)
    return learned

def short_meaning(meaning, most=25):
    """Webster's runs long. Keep the first meaning only, at most 25 words, so the library stays readable."""
    first = re.split(r" 2\. ", meaning)[0]          # stop where the second meaning starts
    first = re.sub(r"^1\. ", "", first)              # drop the leading '1. '
    return " ".join(first.split()[:most])

def base_forms(word):
    """The dictionary lists 'door' and 'carry', not 'doors' and 'carried'. Try the word, then simple roots."""
    forms = [word]
    if word.endswith("ied"): forms.append(word[:-3] + "y")                 # carried -> carry
    if word.endswith("ies"): forms.append(word[:-3] + "y")                 # stories -> story
    if word.endswith("ing"): forms += [word[:-3], word[:-3] + "e"]         # walking -> walk, making -> make
    if word.endswith("ying"): forms.append(word[:-4] + "ie")               # lying -> lie, tying -> tie
    if word.endswith("ed"):  forms += [word[:-2], word[:-1]]               # passed -> pass, loved -> love
    if word.endswith("es"):  forms += [word[:-2], word[:-2] + "is"]        # boxes -> box, axes -> axis
    if word.endswith("s") and len(word) > 4: forms.append(word[:-1])      # doors -> door (but not hans -> han)
    return forms

def look_up(word):
    """Try the dictionary before bothering you. Found -> filed in the library, return True.
    Step 12b: every form's meanings compete (lights vs light), dead ones are skipped,
    and the one that fits the books it read the word in wins."""
    form, meaning = best_meaning(word, base_forms(word))
    if not meaning:
        return False
    meaning = short_meaning(meaning)
    remember(f"{word}: {meaning}")
    log("book", f"{word}: {meaning}")
    return True

def look_up_waiting():
    """Look up every question still waiting. Keep only the ones the dictionary doesn't have."""
    found = [w for w in waiting if look_up(w)]
    for w in found:
        waiting.remove(w)
    if found:
        save_waiting()
    return found

def wonder():
    """Find a word it's bad at and save the question for later instead of interrupting you."""
    puzzles = most_puzzling()
    if not puzzles:
        return False
    surprise, word = puzzles[rng.integers(min(10, len(puzzles)))]   # one of its 10 worst
    with open(ASKED_FILE, "a", encoding="utf-8") as f:
        f.write(word + "\n")                                         # never pick it twice
    if look_up(word):                                                # Step 12: look it up first
        print(f"\n  (wondering) I kept getting '{word}' wrong, so I looked it up and filed it in my library.")
        return True
    waiting.append(word)
    save_waiting()
    print(f"\n  (wondering) I keep reading '{word}' and I only guess it 1 in {np.exp(surprise):,.0f} times."
          f"\n  Saved it for later - {len(waiting)} question(s) waiting.")
    return True

def next_question():
    """Take the next saved question off the list and ask it."""
    global pending, quizzing
    if not waiting:
        quizzing = False
        print("brain> that's all my questions. thanks!")
        return
    quizzing = True
    pending = waiting.pop(0)
    save_waiting()
    print(f"brain> What is '{pending}'? ({len(waiting)} more after this. 'skip' to pass, 'stop' to pause)")

# ---------- INNER LIFE ----------
BOOK_SET = set(detokenize(tokenize(s)[:-1]) for s in BOOK_LINES)
def runs(words, n):
    """Every stretch of n words in a row: ['a','b','c'] with n=2 -> {('a','b'), ('b','c')}"""
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}

def borrowed(words, n=6):
    """True if the thought lifts a run of n words straight out of the library."""
    return bool(runs(words, n) & runs(tokenize(load(LIBRARY_FILE)), n))

def in_a_rut(words):
    """True if the thought repeats a RUT_WORDS-long run from one it already kept.
    Kept thoughts get studied again, so letting near-copies in makes the same phrase win more and more."""
    return bool(runs(words, RUT_WORDS) & runs(tokenize(load(THOUGHTS_FILE)), RUT_WORDS))

def judge(words, check_thoughts=True):
    if len(words) < 4:
        return False, "too short"
    line = detokenize(words)
    if line in load(LIBRARY_FILE).splitlines() or line in BOOK_SET:
        return False, "just a memory, nothing new"
    if borrowed(words):
        return False, "just parroting the library"
    if check_thoughts and line in load(THOUGHTS_FILE).splitlines():
        return False, "already thought that"
    if check_thoughts and in_a_rut(words):
        return False, "same old rut"
    if any(a == b and a[0].isalnum() for a, b in zip(words, words[1:])):
        return False, "stuttered"            # 'brain brain', 'to to': a slip, not an idea
    triples = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if len(triples) != len(set(triples)):
        return False, "stuck in a loop"
    return True, "new idea"

def reconsider():
    old = [t for t in load(THOUGHTS_FILE).splitlines() if t.strip()]
    keep, seen = [], set()
    for t in old:
        words = tokenize(t)[:-1]
        ok, _ = judge(words, check_thoughts=False)
        mine = runs(words, RUT_WORDS)
        if ok and not (mine & seen):          # first of each rut stays, the copies go
            keep.append(t)
            seen |= mine
    with open(THOUGHTS_FILE, "w", encoding="utf-8") as f:
        f.write("".join(t + "\n" for t in keep))
    if old:
        print(f"Reconsidered my old thoughts: kept {len(keep)} of {len(old)}.")

# ---------- DAYDREAMS THROUGH attend.py ----------
# Daydreams are spoken by the attention brain (attend.py), so they carry its tags and learn from its grades.
# attend.py is only read here (its brain is loaded, never saved). If it can't load, daydreams use speak().
_attend = None
_attend_tried = False
def attend_brain():
    global _attend, _attend_tried
    if not _attend_tried:
        _attend_tried = True
        try:
            import importlib
            _attend = importlib.import_module("attend")
        except Exception as e:
            print(f"  (attend.py didn't load, daydreaming with the word brain: {e})")
    return _attend

def daydream():
    if BOOK_LINES and rng.random() < 0.5:
        source = [BOOK_LINES[rng.integers(len(BOOK_LINES))]]   # something it read
    else:
        source = load(LIBRARY_FILE).splitlines()               # something you told it
    lines = [[w for w in tokenize(l)[:-1] if w in word_id] for l in source if l.strip()]
    lines = [l for l in lines if len(l) >= 3]
    if not lines:
        return
    memory = lines[rng.integers(len(lines))]
    spark = memory[:rng.integers(1, min(4, len(memory)) + 1)]   # first 1-4 words of a memory
    global last
    A = attend_brain()
    spark_a = [w for w in spark if A is not None and w in A.word_id]
    if A is not None and spark_a:
        words = A.say(" ".join(spark_a)).split()     # the attention brain speaks; its words include the spark
        said = words[len(spark_a):]
        spark = spark_a
    else:
        said = speak(spark)
        words = spark + said
    keep, reason = judge(words)
    line = detokenize(words)
    last = (spark, said, line)
    if keep:
        with open(THOUGHTS_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        with open(RATE_FILE, "a", encoding="utf-8") as f:    # same as attend.py think: waits to be graded
            f.write(f"- {line}\n")
        print(f"\n  (thinking) {line}\n  (kept it: {reason}, waiting in {RATE_FILE} to be graded)")
    else:
        print(f"\n  (thinking) {line}\n  (let it go: {reason})")

def wait_for_line(timeout):
    """Wait up to `timeout` seconds for you to type a line. Returns None if you stayed quiet."""
    if os.name != "nt":                                    # Linux / Mac / Codespaces
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        return sys.stdin.readline() if ready else None
    import msvcrt                                          # Windows: watch the keyboard directly
    typed = ""
    deadline = time.time() + timeout
    while True:
        if msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):                     # arrow/function keys: ignore
                msvcrt.getwch()
            elif ch == "\x03":                             # Ctrl+C
                raise KeyboardInterrupt
            elif ch in "\r\n":                             # Enter: done
                print()
                return typed + "\n"
            elif ch == "\b":                               # Backspace
                if typed:
                    typed = typed[:-1]
                    print("\b \b", end="", flush=True)
            else:
                typed += ch
                print(ch, end="", flush=True)
        elif not typed and time.time() > deadline:         # quiet the whole time -> think
            return None
        else:
            time.sleep(0.02)
# ---------- STATS ----------
def count_lines(path):
    return sum(1 for l in load(path).splitlines() if l.strip())

def stats():
    """A quick report card: how big it is, how much it has learned, and how much since it woke up."""
    words0, age0, t0 = woke
    hours = (time.time() - t0) / 3600
    backups = sorted(os.listdir(BACKUP_DIR)) if os.path.isdir(BACKUP_DIR) else []
    print(f"  words known      {len(vocab):>9,}   (+{len(vocab) - words0:,} this session)")
    print(f"  age (steps)      {age:>9,}   (+{age - age0:,} in {hours:.1f} h)")
    print(f"  last error       {loss:>9.3f}")
    print(f"  book sentences   {len(BOOK_LINES):>9,}")
    print(f"  things you said  {count_lines(LIBRARY_FILE):>9,}")
    print(f"  thoughts kept    {count_lines(THOUGHTS_FILE):>9,}")
    print(f"  words asked      {count_lines(ASKED_FILE):>9,}   ({len(waiting)} waiting)")
    convo = load(CONVO_FILE).splitlines()
    kinds = [l.split("\t")[1] for l in convo if l.count("\t") >= 2]
    graded = [k for k in kinds if k in ("good", "bad")]
    print(f"  conversations    {kinds.count('you'):>9,}   "
          f"(graded {graded.count('good')} good / {graded.count('bad')} bad)")
    print(f"  backups          {len(backups):>9}   " + (f"(newest {backups[-1]})" if backups else ""))

# ---------- CONVERSATION ----------
woke = (len(vocab), age, time.time())     # where it started this session, for 'stats'
reconsider()
learned = read_answers()                  # before warming up, so the warm-up studies them
if learned:
    print(f"Read answers.txt and learned: {', '.join(learned)}.")
found = look_up_waiting()                 # Step 12: anything the dictionary knows, it learns on its own
if found:
    print(f"Looked up in the dictionary: {', '.join(found)}.")
first = age == 0
loss = study(10000 if first else 500)
save()
print(f"Warmed up. Error {loss:.3f}. Age {age}. I know {len(vocab):,} words, "
      f"and I've read {len(BOOK_LINES):,} book sentences.")
print(f"Talk to me. Commands: 'similar <word>', 'study <steps>', 'stats', 'questions', 'answers', 'reflect', 'good' / 'bad' to grade my last line. "
      f"I'll ask about words I don't get; answer or 'skip'. "
      f"Quiet {IDLE_SECONDS}s and I'll think. ('quit' to stop)\n")
if waiting:
    print(f"I saved {len(waiting)} question(s) for you. Type 'questions' when you're ready.\n")

while True:
    print("you> ", end="", flush=True)
    line = wait_for_line(IDLE_SECONDS)
    if line is None:
        if pending or len(waiting) >= MAX_WAITING or rng.random() >= CURIOUS_SHARE or not wonder():
            if rng.random() >= REFLECT_SHARE or not reflect():
                daydream()
        study(50)
        save()
        continue
    if line == "":
        break
    you = line.strip()
    if you.lower() == "quit":
        break
    if not you:
        continue
    if you.lower().startswith("study "):
        total = int(you.split()[1])
        for done in range(0, total, 1000):
            loss = study(min(1000, total - done))
            save()
            print(f"  studied {min(done + 1000, total):,}/{total:,}   error {loss:.3f}   age {age:,}")
        continue
    if you.lower() == "stats":
        stats()
        continue
    if you.lower() == "reflect":
        if not reflect():
            print("brain> nothing graded yet to look back on.")
        else:
            save()
        continue
    if you.lower() == "questions":
        next_question()
        continue
    if you.lower() == "answers":
        learned = read_answers()
        if learned:
            loss = study(300)
            save()
        print(f"brain> learned {', '.join(learned)}. {len(waiting)} still waiting." if learned
              else "brain> nothing filled in yet in answers.txt.")
        continue
    if pending:                               # you're answering its question
        word, pending = pending, None
        if you.lower() == "stop":
            waiting.insert(0, word)           # put it back at the front
            save_waiting()
            quizzing = False
            print(f"brain> ok, paused. {len(waiting)} still waiting - type 'questions' when you're ready.")
            continue
        if you.lower() == "skip":
            print("brain> ok, never mind.")
            if quizzing:
                next_question()
            continue
        if len(you.split()) == 1:             # 'good', 'qquestions'... a slip, not a definition
            pending = word                    # keep waiting for a real answer
            if you.lower().strip(".!") in ("good", "bad"):
                grade(you.lower().strip(".!") == "good")
                save()
            print(f"brain> I'm still wondering what '{word}' means - tell me in a few words, or 'skip'.")
            continue
        if word not in tokenize(you):
            you = f"{word}: {you}"             # file the answer under the word it asked about
        before = puzzlement(word)
        remember(you)
        loss = study(300)
        save()
        after = puzzlement(word)
        change = f"   [guessing '{word}' in books: 1 in {before:,.0f} -> 1 in {after:,.0f}]" if before else ""
        print(f"brain> got it. {you.lower()}{change}")
        if quizzing:
            next_question()
        continue
    if you.lower().strip(".!") in ("good", "bad"):
        grade(you.lower().strip(".!") == "good")
        save()
        continue
    if you.lower().startswith("similar "):
        w = you.split()[1].lower()
        print("brain>", ", ".join(similar(w)) or "I don't know that word yet.")
        continue
    log("you", you)
    memory, sure = recall(you)                # look BEFORE filing it, or it just finds what you said
    new = [w for w in tokenize(you)[:-1] if w[0].isalnum() and w not in word_id]
    if is_question(you) and new:              # you asked about a word it has never seen
        ask(new[0])
        print(f"brain> I don't know '{new[0]}' yet. What is it?")
        log("brain", f"I don't know '{new[0]}' yet. What is it?")
        continue
    if is_question(you):
        loss = study(50)                      # think it over a little, but don't file it
    else:
        remember(you)
        loss = study(300)
    save()
    if memory and sure >= RECALL_SURE:
        print(f"brain> (that reminds me: {memory})   [sure {sure:.2f}]")
        seed = tokenize(memory)[:2]            # start talking from the memory, not from scratch
        said = speak(seed)
        line = detokenize(seed + said)
    else:
        seed = tokenize(you)[:-1] + [NL]
        said = speak(seed)
        line = detokenize(said)
    last = (seed, said, line)                 # so you can grade it: type 'good' or 'bad'
    print("brain>", line, f"   [error {loss:.3f}, age {age}]")
    log("brain", line)
save()
print("\nSaved. Goodnight.")