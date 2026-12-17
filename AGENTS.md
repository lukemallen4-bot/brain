# Agent instructions

## Project overview

This repository is an educational, small-scale Python neural-network walkthrough. The scripts build intuition by showing progressively richer implementations:

- `brain.py`: trains a one-neuron linear model for Celsius-to-Fahrenheit.
- `step2.py`: compares a one-neuron sigmoid model on AND and XOR.
- `step3.py`: adds a hidden layer and manual backpropagation for XOR.
- `step4.py`: builds a NumPy character-level next-character predictor.
- `mind.py`: combines character prediction with persistent memory, replay, dreaming, and interactive chat.
- `lookup.py`: looks words up in `reference/` (Webster's 1913 dictionary + Nuttall Encyclopaedia + Sloane's Standard Electrical Dictionary, `electrical.txt`, whose meaning competes with Webster's in `best_meaning()`). `python lookup.py <word>` or `python lookup.py waiting`.
- `attend.py`: Step 11, an attention brain built in parts (11a: source tags + position vectors; 11d: 4 heads x 2 layers of look-back attention, NPZ keys `Wq1`..`Wo2`). Saves to its own `brain_attn.npz` and never touches `mind.py`'s brain. A pre-11d one-head brain is grown on load (word meanings kept) and backed up once as `brain_attn_1head.npz`.

## Working in the repository

- Keep examples simple and instructional. Prefer direct, readable NumPy/Python code over abstractions that obscure the learning mechanism.
- Preserve the progression between `step2.py`, `step3.py`, and `step4.py`; changes in one step should not silently rewrite the purpose of the earlier examples.
- Add comments only when they clarify a non-obvious neural-network or data-flow detail.
- Use existing file names and naming patterns. Keep constants at module scope and separate forward pass, loss, and weight updates clearly.
- Do not introduce framework dependencies or add a package manifest unless the task explicitly requires it. NumPy is required by `step4.py` and `mind.py`.

## Runtime and validation

- Run standalone examples with `python3 <file>.py` from the repository root.
- `mind.py` is interactive and reads from standard input. It has a 15-second idle period that triggers `daydream()`; enter `quit` or close stdin to stop.
- There is no automated test suite or configured build task.
- For syntax or import-safe validation, use `python3 -m py_compile *.py`.
- Run the smallest relevant example when changing a training or prediction implementation, and report the observed loss, weights, or output.

## Persistent data and side effects

Treat runtime data as stateful:

- `library.txt` is append-only long-term memory.
- `teach.txt` is an inbox; `mind.py` imports non-empty content into `library.txt`, then clears it.
- `thoughts.txt` stores generated thoughts and may be appended to or filtered.
- `brain.npz` stores the NumPy weights and training age.
- `questions.txt` lists words `mind.py` has asked about, so it never asks twice.
- `waiting.txt` holds questions `mind.py` saved while idle; the `questions` command works through them.
- `answers.txt` mirrors `waiting.txt` as `word: ` lines; filled-in lines (2+ words) are filed in `library.txt` at startup or on the `answers` command, then cleared.
- Step 12: `mind.py` looks words up in the dictionary (via `lookup.py`) before asking; found meanings go to `library.txt` and are logged as `book`. Only words the dictionary lacks stay in `waiting.txt`.
- Step 12b: `lookup.best_meaning()` splits an entry into its meanings, skips [Obs.]/[R.]/[Archaic] ones, quotations and off-topic trade meanings, lets the word and its roots compete (lights -> light, axes -> axis), and keeps the meaning that fits the words found near it in `books/`.
- `conversations.txt` logs each exchange and each good/bad grade as `time<TAB>who<TAB>text` (append-only).
- `attend.py` tags `library.txt` lines that `conversations.txt` logs as `book` (dictionary look-ups) as `<dict>`, the rest as `<you>`; of `thoughts.txt` it studies only lines graded `good`, as `<mine>`.
- `reference/` holds look-up books (dictionary, encyclopedia). They are never studied: keep them out of `books/`, which both brains train on.
- `attend.py study N` saves only when wrongness on held-back lines improves, and after `PATIENCE` batches with no gain it goes back to the best save and halves the learning rate (Step 11c), stopping once it would drop below `MIN_LR`. `attend.py study N LR` starts that run at learning rate `LR` instead of the saved one (Step 12: lets the widened 256-neuron thinking layer learn).
- Step 13a/b: `attend.py think N` appends N generated lines to `rate.txt` as `- line`; you change `-` to `g`/`b` (on GitHub, from a phone). `attend.py grades` files those as good/bad in `conversations.txt` and keeps ungraded `-` lines. `end.ps1` runs `think 30`; `start.ps1` runs `grades`. Bad grades were added in 13c.
- Step 13c: `attend.py study` also learns from bad grades: lines graded `bad` (tagged `<mine>`) are never in `SPOTS`/`HELD_SPOTS`; `BAD_ROWS` of each 128-row batch come from them and push with unlikelihood blame, `-log(1 - p)`, weighted by `BAD_WEIGHT`. The study log's `bad` column is its average sureness of those words and should fall.
- Step 13d: `attend.py study` also saves (`saved (less bad)`) when sureness of bad words drops by more than `BAD_GAIN` below its best while unseen wrongness stays within `BAD_SLACK` (0.01) of its best, so going back to the best save no longer throws away what it learned about what not to say.
- Step 13e: only culprit words in bad lines are blamed. In `rate.txt`, `[brackets]` around words on a `b` line mark the bad words, and `[<n>]` marks stopping there as bad (the brackets are kept in `conversations.txt`). A bad line with no brackets blames every word except punctuation and the `BLAME_SKIP` (100) most common words (`COMMON`).
- Step 13f: `BAD_WEIGHT` raised from 0.1 to 0.3 now that only culprits are blamed, and a `saved (less bad)` needs sureness of bad words to drop by `BAD_GAIN` (0.001) instead of 0.002.
- `backups/` keeps one dated copy of `brain_words.npz` per day (last 7); it is not committed.

Do not run `mind.py` for a routine validation unless persistent-state changes are intended. Before testing stateful behavior, preserve or isolate `library.txt`, `teach.txt`, `thoughts.txt`, and `brain.npz`. Never reset or regenerate these files merely to make validation pass.

## Make focused changes

- Make the smallest complete change that addresses the request.
- Keep backward compatibility with existing arrays and NPZ keys (`W1`, `b1`, `W2`, `b2`, `age`) unless the change explicitly redesigns the model format.
- When changing training math, verify dimensions and use existing seeds only if reproducible output is part of the requirement.
- Preserve console output unless a user asks for a format change.
- Check `git diff` before finishing and avoid unrelated cleanup or changes to generated runtime state.
