# get_books2.ps1 - download the Dec 18 reading list (10 more books) into books/ (run once from C:\brain)
# Each line: python fetch_book.py <url> <name>. The name must match BOOK_TAGS in attend.py.

Set-Location $PSScriptRoot
$gutenberg = "https://www.gutenberg.org/cache/epub"

python fetch_book.py "$gutenberg/1342/pg1342.txt" pride_prejudice   # Pride and Prejudice - Austen
python fetch_book.py "$gutenberg/84/pg84.txt"     frankenstein       # Frankenstein - Shelley
python fetch_book.py "$gutenberg/2701/pg2701.txt" moby_dick          # Moby Dick - Melville
python fetch_book.py "$gutenberg/120/pg120.txt"   treasure_island    # Treasure Island - Stevenson
python fetch_book.py "$gutenberg/1661/pg1661.txt" sherlock           # The Adventures of Sherlock Holmes - Doyle
python fetch_book.py "$gutenberg/345/pg345.txt"   dracula            # Dracula - Stoker
python fetch_book.py "$gutenberg/35/pg35.txt"     time_machine       # The Time Machine - Wells
python fetch_book.py "$gutenberg/16/pg16.txt"     peter_pan          # Peter Pan - Barrie
python fetch_book.py "$gutenberg/236/pg236.txt"   jungle_book        # The Jungle Book - Kipling
python fetch_book.py "$gutenberg/55/pg55.txt"     wizard_oz          # The Wonderful Wizard of Oz - Baum

Write-Host "`nDone. Check that each one says thousands of words, not a handful (a handful = a blocked or error page)." -ForegroundColor Green
