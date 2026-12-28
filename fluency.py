# Daydream speech fluency: how surprised attend.py's brain is by 300 of its own daydreams,
# compared with lines you graded good and bad. Target: median daydream surprise <= 2.3 (the median for good lines).
# Run from the repo root: python3 fluency.py   (prints JSON; lower surprise = more fluent)
import numpy as np, importlib, json
A = importlib.import_module("attend")
def surprise(words):
    ids = np.array([A.word_id[A.MINE_TAG]] + [A.word_id.get(w, A.unk) for w in words] + [A.word_id[A.NL]])
    X = np.full((len(ids) - 1, A.CONTEXT), A.word_id[A.PAD]); L = np.zeros(len(ids) - 1, dtype=int)
    for row, k in enumerate(range(1, len(ids))):
        seen = A.window(ids, k); X[row, :len(seen)] = seen; L[row] = len(seen)
    probs = A.guess(X, L)[0]
    return float(-np.log(probs[np.arange(len(ids) - 1), ids[1:]] + 1e-12).mean())
# daydream sample: same sparks as mind.py (library + book lines)
lines = [l for l in A.LINES if l[0] == A.MINE_TAG or True]
rng = np.random.default_rng(1)
sparks = [list(w) for _, w in A.LINES]
sparks = [s for s in sparks if len(s) >= 3]
day = []
for _ in range(300):
    s = sparks[rng.integers(len(sparks))][:rng.integers(1, 4)]
    s = [w for w in s if w in A.word_id]
    if not s: continue
    out = A.say(" ".join(s)).split()
    day.append(out)
dv = [surprise(w) for w in day if len(w) >= 4]
# reference: lines you graded good (held-out-free, just the mix) and bad
good = [A.tokenize(s) for s in list(A.graded_good())]
gv = [surprise(w) for w in good[:300] if len(w) >= 4]
bv = [surprise(A.tokenize(s)) for s in list(A.graded_bad())[:300] if len(A.tokenize(s)) >= 4] if hasattr(A, "graded_bad") else []
q = lambda v: [round(float(np.percentile(v, p)), 2) for p in (10, 25, 50, 75, 90)] if v else None
print(json.dumps({"daydream_n": len(dv), "daydream_pct10_25_50_75_90": q(dv),
    "good_n": len(gv), "good_pct": q(gv), "bad_n": len(bv), "bad_pct": q(bv),
    "daydream_under_2.2": round(float(np.mean(np.array(dv) < 2.2)), 3) if dv else None,
    "good_under_2.2": round(float(np.mean(np.array(gv) < 2.2)), 3) if gv else None}))
