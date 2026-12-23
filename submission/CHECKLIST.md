# IJPE submission checklist

Tick list for the *International Journal of Production Economics* (Elsevier). Updated for the current build.

## Length
- [x] Main text is 9,327 words before references (target: 9,700 or less).
- [x] `main.pdf` is 15 pages (target: 15 or less).
- [x] Long proofs, operating-rule details, surrogate details, extra robustness checks and Appendices A–F are in the separate supplement (`supplement.pdf`, 18 pages).
- [x] Full single-document version kept for readers and preprint (`full_paper.pdf`, 41 pages).
- [x] One short line early in the Introduction points to the supplement.

## Abstract, keywords and highlights
- [x] Abstract is 236 words (IJPE limit: 250 or less).
- [x] Keywords: 6 (IJPE limit: 1–7).
- [x] Highlights: 5 bullets, each 85 characters or less including spaces (lengths: 76, 77, 78, 78, 65).
- [x] Abstract and keywords also in `abstract_keywords.md`.
- [x] Highlights also in `highlights.md`.

## References
- [x] Numbered references in square brackets, in order of first appearance.
- [x] 57 references; every entry is cited in the main text and every citation resolves.
- [x] No undefined references or citations in `main.pdf`, `full_paper.pdf` or `supplement.pdf`.
- [x] Reference list format is consistent.

## Figures and tables
- [x] Main paper has 8 tables (Tables 1–8) and 5 figures (Figures 1–5); each is cited in the text.
- [x] Table and figure numbers in the text match the captions after the cut.
- [x] Moved tables and figures are cited as Supplementary Table S# or Supplementary Figure S#; numbers match `supplement.pdf`.
- [x] Captions state the takeaway.
- [x] Every main-paper number matches the re-run scripts.

## Declarations and statements
- [x] Competing interests statement exists (`declarations.md`).
- [x] Ethics statement exists (`declarations.md`).
- [ ] Funding statement: author must fill in (`declarations.md`).
- [ ] Acknowledgements: author must fill in (`declarations.md`).
- [ ] Author contributions (CRediT): author must confirm (`declarations.md`, `title_page.tex`).
- [ ] Generative AI declaration: add if it applies (before the references).
- [ ] Author name, affiliation, email and ORCID: placeholders remain in `title_page.tex`, `cover_letter.tex`, `README.md` and the manuscript byline.
- [x] No invented author details or data.

## References
- [x] Numbered references in square brackets, in order of first appearance.
- [x] 57 references; every entry is cited in the main text and every citation resolves.
- [x] No undefined references or citations in `main.pdf`, `full_paper.pdf` or `supplement.pdf`.
- [x] Reference list format is consistent.

## Figures and tables
- [x] Main paper has 8 tables (Tables 1–8) and 5 figures (Figures 1–5); each is cited in the text.
- [x] Table and figure numbers in the text match the captions after the cut.
- [x] Moved tables and figures are cited as Supplementary Table S# or Supplementary Figure S#; numbers match `supplement.pdf`.
- [x] Captions state the takeaway.
- [x] Every main-paper number matches the re-run scripts.

## Declarations and statements
- [x] Competing interests statement exists (`declarations.md`).
- [x] Ethics statement exists (`declarations.md`).
- [ ] Funding statement: author must fill in (`declarations.md`).
- [ ] Acknowledgements: author must fill in (`declarations.md`).
- [ ] Author contributions (CRediT): author must confirm (`declarations.md`, `title_page.tex`).
- [ ] Generative AI declaration: add if it applies (before the references).
- [ ] Author name, affiliation, email and ORCID: placeholders remain in `title_page.tex`, `cover_letter.tex`, `README.md` and the manuscript byline.
- [x] No invented author details or data.

## Data and code
- [x] Data and code availability statement exists (`data_code_availability.md`).
- [x] Public data sources and cached files listed.
- [x] Scripts re-run: `src.tables`, `src.figures`, `empirical_esc.py`, `break_even.py`, `break_even_robust.py`, `esc_decision.py`.
- [x] Not re-run: `lookahead_eval.py` and `ml_cv.py` (their outputs appear only in the supplement; saved results still match).
- [ ] Archive DOI/link: author must add at acceptance (do not invent one).

## Cover letter and title page
- [x] Cover letter exists and compiles (`cover_letter.pdf`).
- [x] Title page exists and compiles (`title_page.pdf`).
- [ ] Cover letter sign-off details: author must replace placeholders.
- [x] Cover letter matches the current claims and numbers.

## Supplement and single-document version
- [x] Supplement compiles with no undefined references or citations.
- [x] Supplement sections are numbered S1–S4; tables S1–S12; figures S1–S4; appendices A–F.
- [x] Full paper compiles with all material in one document and no undefined references or citations.
- [x] arXiv/journal source archive built (`paper/main_arxiv.tar.gz`).

## Final author checks before upload
- [ ] Read the final PDF once more for typos.
- [ ] Replace all `TODO` placeholders.
- [ ] Confirm all authors approved the manuscript and it is not under review elsewhere.
- [ ] Upload: `paper/main.pdf`, `paper/supplement.pdf`, `submission/cover_letter.pdf`, `submission/title_page.pdf` (if separate), abstract/keywords, highlights, declarations, data statement.
