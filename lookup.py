# lookup.py - look words up in reference/ (a dictionary and an encyclopedia).
# These books are for LOOKING THINGS UP, not for studying, so they live in reference/, not books/.
# (mind.py and attend.py study everything in books/ - 27 MB of dictionary would drown out Alice and Grimm.)
#
# Usage:   python lookup.py motor            -> what the dictionary and encyclopedia say about 'motor'
#          python lookup.py waiting          -> look up every word in waiting.txt (words it wants to learn)
import os
import re
import sys

DICTIONARY_FILE   = os.path.join("reference", "dictionary.txt")
ENCYCLOPEDIA_FILE = os.path.join("reference", "encyclopedia.txt")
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

DICTIONARY   = read_dictionary()
ENCYCLOPEDIA = read_encyclopedia()

def lookup(word):
    """What the dictionary says about word, and every encyclopedia article named after it.
    Returns (meaning or '', [articles])."""
    word = word.lower().strip()
    meaning = DICTIONARY.get(word, "")
    articles = [a for name, found in ENCYCLOPEDIA.items()
                if name == word or name.startswith(word + " ") for a in found]
    return meaning, articles

def show(word, longest=400):
    meaning, articles = lookup(word)
    print(f"\n== {word} ==")
    print("  dictionary:   " + (meaning[:longest] + ("..." if len(meaning) > longest else "") if meaning else "(not in it)"))
    for a in articles[:3]:
        print("  encyclopedia: " + a[:longest] + ("..." if len(a) > longest else ""))

if __name__ == "__main__":
    print(f"{len(DICTIONARY):,} dictionary words, {len(ENCYCLOPEDIA):,} encyclopedia articles")
    if sys.argv[1:2] == ["waiting"]:
        for w in load(WAITING_FILE).split():
            show(w)
    else:
        for w in sys.argv[1:] or ["motor"]:
            show(w)
