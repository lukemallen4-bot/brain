# Build tags.txt: one line per conversations.txt row.
# Line format: time<TAB>who<TAB>text<TAB>TAG TAG TAG ...  one tag per word the brain sees (same split as attend.py marked_words)
import re
import spacy
from spacy.tokens import Doc

REPO = "/home/claude/lukemallen4-bot/brain"
TOK = re.compile(r"[A-Za-z0-9']+|[.,!?]")     # same shape as attend.py tokenize(), but keeps capitals for the tagger
nlp = spacy.load("en_core_web_sm")

def row_words(text):
    out = []
    for k, part in enumerate(re.split(r"\[([^\]]*)\]", text)):
        if k % 2 and part.strip() == "<n>":     # [<n>] is a stop marker, not a word
            continue
        out += TOK.findall(part)
    return out

rows = open(f"{REPO}/conversations.txt", encoding="utf-8").read().split("\n")
out = []
for r in rows:
    parts = r.split("\t")
    if len(parts) < 3:
        continue
    time, who, text = parts[0], parts[1], "\t".join(parts[2:])
    words = row_words(text)
    tags = [t.pos_ or "X" for t in nlp(Doc(nlp.vocab, words=words))] if words else []
    out.append(f"{time}\t{who}\t{text}\t{' '.join(tags)}")

open(f"{REPO}/tags.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("tagged", len(out), "rows")
