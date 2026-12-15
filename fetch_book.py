"""Download a book into books/ as plain text. Handles .txt, web pages, and PDFs.
Usage:   python fetch_book.py <url> <name> [folder]     (folder: books by default, reference for look-up books)
Example: python fetch_book.py https://www.gutenberg.org/cache/epub/11/pg11.txt alice
"""
import io
import os
import re
import sys
import gzip
import html
import urllib.request

url = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "book"
folder = sys.argv[3] if len(sys.argv) > 3 else "books"   # reference/ = only for looking up, never studied
req = urllib.request.Request(url, headers={
    "User-Agent": "brain-reader",
    "Accept": "application/xml, text/html, text/plain, */*",
    "Accept-Encoding": "gzip",                 # "I can handle compressed data"
})
data = urllib.request.urlopen(req).read()
if data[:2] == b"\x1f\x8b":                    # every gzip file starts with these two bytes
    data = gzip.decompress(data)

if data[:5] == b"%PDF-":                       # a PDF: pull the text out page by page
    from pypdf import PdfReader                # pip install pypdf
    pages = PdfReader(io.BytesIO(data)).pages
    text = "\n\n".join(p.extract_text() or "" for p in pages)
    kind = f"PDF, {len(pages)} pages"
else:
    text = data.decode("utf-8", errors="ignore")
    if "<html" in text[:2000].lower() or text.lstrip().startswith("<?xml"):   # web page or XML: strip the tags
        text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
        text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n\n", text)
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
        kind = "web page"
    else:
        kind = "text"

os.makedirs(folder, exist_ok=True)
path = os.path.join(folder, name + ".txt")
open(path, "w", encoding="utf-8").write(text)
print(f"Saved {len(text.split()):,} words ({kind}) to {path}")