# How to write `glossary.txt`

A `glossary.txt` file tells the speech recognizer which technical terms, names and abbreviations to expect in a session's recordings. It is optional, but it noticeably improves how these words are spelled in the transcript, and so how well they can be found by search.

The app also builds a term list automatically from the PDF materials in the session folder. `glossary.txt` is for what the PDFs miss or get wrong. **Its entries always take priority over terms found in PDFs.**

How it works under the hood: [`HLD.md`](HLD.md) §11. Format details for developers: [`LLD.md`](LLD.md) §6.2.

---

## Where to put it

One file per session, directly in the session folder:

```
Recordings/                       ← source folder
└── Session_2026-01-15/
    ├── lecture_01.avi
    ├── lecture_02.avi
    ├── materials.pdf
    └── glossary.txt              ← here
```

A `glossary.txt` applies only to its own session. There is no shared glossary for all sessions, so repeat terms that matter in several sessions in each of them.

## File format

- A plain text file, encoded as **UTF-8**, so Polish characters (ą, ć, ę, ł, ń, ó, ś, ź, ż) work. Windows Notepad saves UTF-8 by default; a BOM is accepted.
- **One term per line.** A term may have several words.
- Write each term **exactly as it should appear in the transcript**: capitalization, diacritics, spaces and punctuation (`ISO 27001`, `art. 15`, `Kodeks pracy`).
- Lines starting with `#` are comments. Empty lines are ignored.
- **Inflected forms (optional):** after the main form, you can list other forms of the same term, separated by ` | ` (a space, a vertical bar, a space). The first form is the main one.
- A line can be at most 100 characters long. Longer lines are skipped and reported in the glossary preview.

### Example

```text
# Session: personal data protection, 15.01.2026
# Names and abbreviations
RODO
UODO
Prezes UODO
GIODO

# Legal references
art. 15 RODO
art. 6 ust. 1 lit. f
ISO 27001

# Technical terms (main form | other forms heard in the lecture)
administrator danych | administratora danych | administratorem danych
podmiot przetwarzający | podmiotu przetwarzającego | podmiotem przetwarzającym
pseudonimizacja | pseudonimizacji | pseudonimizację
privacy by design

# People and institutions
Jan Kowalski
Europejska Rada Ochrony Danych
```

## What to include

Put in the terms the speech recognizer is likely to get wrong, and the ones users will search for:

| Include | Examples |
|---|---|
| Abbreviations and acronyms | `RODO`, `KSeF`, `NIS2`, `API` |
| Proper names: people, companies, institutions, products | `Jan Kowalski`, `Urząd Skarbowy`, `Kubernetes` |
| Technical and legal terms | `pseudonimizacja`, `podmiot przetwarzający` |
| References with numbers or symbols | `art. 15`, `§ 3 ust. 2`, `ISO 27001` |
| Foreign words used in Polish speech | `privacy by design`, `compliance` |
| Unusual spellings the lecturer insists on | `e-Doręczenia` |

## What to leave out

- **Common words** (`dane`, `osoba`, `przepis`): the recognizer already knows them, and they only use up the limit.
- **Whole sentences or definitions.** The file is a list of terms, not notes.
- **Terms that do not occur in the recordings.** An irrelevant term can make the recognizer "hear" it where it was not said.
- **Duplicates.** One entry per term; put other forms of the same term on the same line after ` | `.

## How many terms

The recognizer can only take about **40–60 terms per session** into account at once. If there are more, the app uses:
1. the entries of `glossary.txt`, **in file order**, then
2. the terms found in the PDFs, by importance.

Put the most important terms **at the top** of the file. A good glossary usually has 15–40 well-chosen entries.

## Inflected forms: when to add them

The main form alone is enough to guide the recognizer. Other forms help the **automatic correction** of the transcript: the app replaces a word it is unsure about only with a form that you listed or that appears in the PDFs, so it never breaks Polish grammar (for example, it will not write „administrator danych” where the lecturer said „administratora danych”).

Add other forms for the key terms that the lecturer uses in several cases, and that are not in the PDFs in those forms.

## Checking and applying changes

1. Open the „Indeksowanie” (*Indexing*) tab and select the session. The glossary preview shows the final term list (from `glossary.txt` and the PDFs) in priority order, plus any skipped lines.
2. You can edit the list in the preview and save it back to `glossary.txt`.
3. A changed glossary applies to recordings **indexed from now on**. To apply it to recordings that are already indexed, select them and use „Przetwórz ponownie” (*Reprocess*).

## Common mistakes

| Mistake | Effect | Fix |
|---|---|---|
| File saved in a legacy encoding (Windows-1250) | Polish characters are garbled | Save as UTF-8 |
| Separator without spaces (`termin|forma`) | The whole line is read as one term | Use ` \| ` with a space on each side |
| A sentence per line | Wastes the limit, may cause false insertions | One term per line |
| Long list of common words | Important terms do not fit in the limit | Keep only unusual words |
| File placed in the source folder instead of the session folder | Ignored | Move it into the session folder |
