# Project report: how this folder works

One file per chapter. Each file has two kinds of content:

- **Notes** (blockquotes starting `> NOTE`): facts, numbers, decisions and sources, added as the work happens. These are the raw material. They are not report text.
- **Prose** (normal paragraphs): written by Kingsley from the notes, then reviewed. Only prose goes into the final report.

When a section's prose is done, delete its notes.

## Rules

- Every number in the report must trace back to an entry in `experiments/` or to a cited source. Put the source next to the number in the note.
- Anything marked **unverified** stays out of the prose until it has been checked.
- No results are claimed before they exist. Planned work is written as planned.
- Figures go in `figures/`, with a name that says what they are (e.g. `detection-rate-by-variant.png`).

## Chapters

1. `01-introduction.md`
2. `02-literature-review.md`
3. `03-methodology.md`
4. `04-results-and-discussion.md`
5. `05-conclusion.md`

`references.md` holds the full reference list.

## Building a Word copy (at the end)

```bash
pandoc docs/report/0*.md docs/report/references.md -o report.docx
```
