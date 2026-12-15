# get_books.ps1 - download the Dec 15 reading list into books/ (run once from C:\brain)
# Each line: python fetch_book.py <url> <name>. The name must match BOOK_TAGS in attend.py.

Set-Location $PSScriptRoot
$gutenberg = "https://www.gutenberg.org/cache/epub"
$osha      = "https://www.osha.gov/laws-regs/regulations/standardnumber/1910"

python fetch_book.py "$gutenberg/12/pg12.txt"       looking_glass    # Through the Looking-Glass - Carroll
python fetch_book.py "$gutenberg/1597/pg1597.txt"   andersen         # Andersen's Fairy Tales
python fetch_book.py "$gutenberg/503/pg503.txt"     blue_fairy       # The Blue Fairy Book - Lang
python fetch_book.py "$gutenberg/540/pg540.txt"     red_fairy        # The Red Fairy Book - Lang
python fetch_book.py "$gutenberg/7439/pg7439.txt"   english_fairy    # English Fairy Tales - Jacobs
python fetch_book.py "$gutenberg/11339/pg11339.txt" aesop            # Aesop's Fables, Vernon Jones translation
python fetch_book.py "$gutenberg/57532/pg57532.txt" babbage_life     # Passages from the Life of a Philosopher - Babbage
python fetch_book.py "$osha/1910.332"               osha_training    # Training
python fetch_book.py "$osha/1910.334"               osha_equipment   # Use of equipment
python fetch_book.py "$osha/1910.335"               osha_ppe         # Safeguards for personnel protection

# look-up books go in reference/, not books/ - they're for looking words up, never studied
python fetch_book.py "$gutenberg/26535/pg26535.txt" electrical reference  # The Standard Electrical Dictionary - Sloane, 1892

Write-Host "`nDone. Check that each one says thousands of words, not a handful (a handful = a blocked or error page)." -ForegroundColor Green
