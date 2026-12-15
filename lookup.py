# lookup.py - look words up in reference/ (a dictionary, an encyclopedia, and an electrical dictionary).
# These books are for LOOKING THINGS UP, not for studying, so they live in reference/, not books/.
# (mind.py and attend.py study everything in books/ - 27 MB of dictionary would drown out Alice and Grimm.)
#
# Usage:   python lookup.py motor            -> what the dictionary and encyclopedia say about 'motor'
#          python lookup.py waiting          -> look up every word in waiting.txt (words it wants to learn)
import os
import re
import sys
import numpy as np

DICTIONARY_FILE   = os.path.join("reference", "dictionary.txt")
ENCYCLOPEDIA_FILE = os.path.join("reference", "encyclopedia.txt")
ELECTRICAL_FILE   = os.path.join("reference", "electrical.txt")   # Sloane's Standard Electrical Dictionary (1892)
WAITING_FILE      = "waiting.txt"

def load(path):
    return open(path, encoding="utf-8", errors="ignore").read() if os.path.exists(path) else ""

# ---------- DICTIONARY: one line per word,  "word: meaning" ----------
def read_dictionary():
    meanings = {}
    for line in load(DICTIONARY_FILE).splitlines():
        if ": " in line and not line.startswith("#"):
            word, meaning = line.split(": ", 1)
            meanings[word] = meaning
    return meanings

# ---------- ENCYCLOPEDIA: articles separated by blank lines, each starts "NAME, ..." ----------
def read_encyclopedia():
    articles = {}
    for para in re.split(r"\n\s*\n", load(ENCYCLOPEDIA_FILE)):
        para = " ".join(para.split())
        head = re.match(r"([A-Z][A-Z' .\-]+),", para)          # "MOTOR CAR, a vehicle..." -> "motor car"
        if head:
            articles.setdefault(head.group(1).strip().lower(), []).append(para)
    return articles

# ---------- ELECTRICAL DICTIONARY: a term alone on its line ("Ampere."), then what it means ----------
# Sloane wrote for electricians, so for words like 'conductor' or 'armature' he says what the books mean -
# Webster's says what everyone else means ("one who conducts").
HEADWORD = re.compile(r"[A-Z][A-Za-z'\-]*(?:,? [A-Za-z'\-]+){0,5}\.")      # "Ampere."  "Accumulator, Electrostatic."
PAGE_TOP = re.compile(r"\d+\s+STANDARD ELECTRICAL DICTIONARY")             # printed at the top of every page

def read_electrical():
    text = load(ELECTRICAL_FILE)
    start = text.find("*** START OF")
    text = text[text.find("\n", start) + 1:] if start != -1 else text
    meanings, term, body, blank = {}, None, [], True
    def keep():                                   # file the term we were reading; the first meaning of a name wins
        if term and body:
            meaning = re.sub(r"^\([a-z]\.\)\s*", "", " ".join(" ".join(body).split()))   # "(a.) A mass of iron" -> "A mass..."
            meanings.setdefault(term, meaning)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            blank = True                          # Sloane's text has blank lines INSIDE meanings too, so a blank
            continue                              # line doesn't end a meaning - the next term does
        if PAGE_TOP.match(line) or line.startswith(("Fig.", "[Illustration", "Synonym", "See ")):
            blank = False
            continue
        if blank and HEADWORD.fullmatch(line):    # a term starts right after a blank line
            keep()
            term, body = line[:-1].lower(), []
        elif term and len(body) < 12:             # the first dozen lines are plenty - only the first sentence is used
            body.append(line)
        blank = False
    keep()
    return meanings

DICTIONARY   = read_dictionary()
ENCYCLOPEDIA = read_encyclopedia()
ELECTRICAL   = read_electrical()

def lookup(word):
    """What the dictionary says about word, and every encyclopedia article named after it.
    Returns (meaning or '', [articles])."""
    word = word.lower().strip()
    meaning = DICTIONARY.get(word, "")
    articles = [a for name, found in ENCYCLOPEDIA.items()
                if name == word or name.startswith(word + " ") for a in found]
    return meaning, articles

# ---------- PICKING THE RIGHT MEANING (Step 12b) ----------
# Webster's puts the OLDEST meaning first, so "repair" starts with "to return [Obs.]" and "lights" means lungs.
# So: split an entry into its separate meanings, throw out the dead ones, and keep the one that
# sounds most like the lines the brain actually read the word in.
BOOKS_DIR = "books"
DEAD      = ("[Obs.]", "[Obs]", "[R.]", "[Archaic]")     # obsolete, rare, archaic
# a new meaning starts at "2. " ... or, in entries without numbers, at a sentence that opens like a definition
NUMBERED  = re.compile(r"(?:^|\s)\d{1,2}\.\s")
UNNUMBERED = re.compile(r"(?<=\.)\s+(?=(?:To|A|An|The|Any|One|That|Having|Pertaining|Of) [a-z])")
# Webster's marks trade meanings like "(Mining)" or "(Bot.)". Only these trades fit what it reads:
FIELDS_OK = ("Elec", "Math", "Mech", "Physics", "Geom", "Arith", "Teleg", "Mach", "Steam", "Engin", "Chem")
MARGIN    = 1.5     # a later meaning of the same word must fit the books this much better to beat the first live one
STOP = set("""a an the and or of to in on at by for with from as is are was were be been being it its this that
these those which who whom what when where how not no so such than then there their they them he she his her
him we you your our i me my one any all some each other into upon out up down over under also only very more most
can could may might shall should will would do does did has have had being same said thus""".split())

def content_words(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP]

def first_sentence(text):
    """Webster's follows a meaning with quotations ('... Shak.'). Keep the meaning, drop the quotes."""
    return re.split(r"(?<=[a-z]{3}\.)\s+(?=[A-Z\"(])", text, maxsplit=1)[0]

def senses(entry, *names):
    """'1. To return. [Obs.] ... 2. To go; ...' -> the separate meanings, each cut to its first sentence,
    with notes dropped. Returns (live meanings, [first meaning] in case all are dead). A 'meaning' that uses the word itself before its 'as,' example
    ('Love not the world...', 'Storage battery') is a quotation or a sub-entry, so it's skipped."""
    entry = re.sub(r"Etym: \[[^\]]*\]\s*", "", re.split(r"\s*Note:", entry)[0])
    parts = NUMBERED.split(entry) if NUMBERED.search(entry) else UNNUMBERED.split(entry)
    parts = [first_sentence(p.strip()) for p in parts if p and len(p.split()) >= 2]
    names = {n.lower() for n in names}
    real = [p for p in parts if not names & set(re.findall(r"[a-z]+", re.split(r"; as[,:]", p.lower())[0]))]
    alive = [p for p in real if not any(tag in p for tag in DEAD)]
    field = lambda p: re.match(r"\(([A-Z][A-Za-z\u00c0-\u017f .]+)\)", p)       # "(Mining) The plane..." -> Mining
    plain = [p for p in alive if not field(p) or field(p).group(1).startswith(FIELDS_OK)]
    return plain or alive, (real or parts)[:1]

_book_text, _book_counts = None, {}
def neighbors(word, reach=12):
    """How much more often each word shows up within `reach` words of `word` in books/ than it does
    in the books overall. 'the' and 'two' are near everything, so they score about 0; 'binary' near
    'digits' scores high."""
    global _book_text
    if _book_text is None:
        _book_text = " ".join(load(os.path.join(BOOKS_DIR, n)).lower()
                              for n in sorted(os.listdir(BOOKS_DIR)) if n.endswith(".txt")) if os.path.isdir(BOOKS_DIR) else ""
        for w in content_words(_book_text):
            _book_counts[w] = _book_counts.get(w, 0) + 1
    near = {}
    for m in re.finditer(r"\b" + re.escape(word) + r"\b", _book_text):
        around = _book_text[max(0, m.start() - reach * 8): m.end() + reach * 8]
        for w in content_words(around):
            if w != word:
                near[w] = near.get(w, 0) + 1
    n_near, n_all = sum(near.values()) or 1, sum(_book_counts.values()) or 1
    return {w: max(0.0, np.log((c / n_near) / (_book_counts.get(w, 1) / n_all))) * np.log1p(c)
            for w, c in near.items()}

def best_meaning(word, forms=None):
    """The meaning of `word` that fits the books best. `forms` = the word plus its roots
    (lights -> light, axes -> axis); meanings from every form that's in the dictionary compete.
    Returns (form it came from, meaning) or ('', '')."""
    forms = forms or [word]
    near = neighbors(word.lower())
    def fit(sense):
        words = set(content_words(" ".join(sense.split()[:25])))   # only the part that gets filed
        return sum(near.get(w, 0) for w in words) / np.sqrt(len(words)) if words else 0.0
    def backed(sense):                            # one lucky word ('scheme' near 'angle') isn't enough
        return sum(near.get(w, 0) > 0.5 for w in set(content_words(" ".join(sense.split()[:25])))) >= 2
    picks, fallback = [], []                      # one pick per form: (how well it fits, form, meaning)
    for form in dict.fromkeys(f.lower() for f in forms):        # dict.fromkeys: no repeats, order kept
        alive, first = senses(DICTIONARY.get(form, ""), form, word)
        if form in ELECTRICAL:                    # Sloane's meaning goes FIRST: the brain reads electrical books, so
            alive = [first_sentence(ELECTRICAL[form])] + alive   # Webster's has to fit the books clearly better to win
        fallback += [(form, m) for m in first]
        if alive:
            scored = [(fit(m), form, m) for m in alive]
            best = max(scored, key=lambda p: p[0])
            picks.append(best if best[0] > scored[0][0] + MARGIN and backed(best[2]) else scored[0])
    if picks:                                     # lights vs light, ax vs axis: the form that fits the books wins
        _, form, sense = max(picks, key=lambda p: p[0])          # max keeps the first on a tie, so the word itself
        return form, sense
    return fallback[0] if fallback else ("", "")  # only dead meanings: the first is better than nothing

def show(word, longest=400):
    meaning, articles = lookup(word)
    print(f"\n== {word} ==")
    print("  dictionary:   " + (meaning[:longest] + ("..." if len(meaning) > longest else "") if meaning else "(not in it)"))
    form, pick = best_meaning(word, [word] + [word[:-1]] * word.endswith("s"))
    if pick:
        print(f"  best fit:     ({form}) " + pick[:longest])
    if word.lower() in ELECTRICAL:
        print("  electrical:   " + ELECTRICAL[word.lower()][:longest])
    for a in articles[:3]:
        print("  encyclopedia: " + a[:longest] + ("..." if len(a) > longest else ""))

if __name__ == "__main__":
    print(f"{len(DICTIONARY):,} dictionary words, {len(ENCYCLOPEDIA):,} encyclopedia articles, "
          f"{len(ELECTRICAL):,} electrical terms")
    if sys.argv[1:2] == ["waiting"]:
        for w in load(WAITING_FILE).split():
            show(w)
    else:
        for w in sys.argv[1:] or ["motor"]:
            show(w)
