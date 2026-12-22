# Data

- `pdfs/` — put the PDFs you want to index here. They are **not** committed to Git
  (see `.gitignore`), so the repo stays small and you don't redistribute anyone's files.
- `trees/` — tree indexes generated in Phase 1 will be saved here.

## Suggested documents

Public company annual reports work well: they are long (200–400 pages), have clear
chapters and sections, and usually include a built-in table of contents.
Download 3–5 from the "Investors" section of company websites.

Check each one with:

```bash
python scripts/inspect_pdf.py data/pdfs/<file>.pdf
```
