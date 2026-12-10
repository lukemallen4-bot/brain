"""Download a plain-text book into books/.
Usage:   python fetch_book.py <url> <name>
Example: python fetch_book.py https://www.gutenberg.org/cache/epub/11/pg11.txt alice
"""
import os
import sys
import urllib.request

url = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else url.rstrip("/").split("/")[-1].replace(".txt", "")
os.makedirs("books", exist_ok=True)
path = os.path.join("books", name + ".txt")
req = urllib.request.Request(url, headers={"User-Agent": "brain-reader"})
text = urllib.request.urlopen(req).read().decode("utf-8", errors="ignore")
open(path, "w", encoding="utf-8").write(text)
print(f"Saved {len(text.split()):,} words to {path}")