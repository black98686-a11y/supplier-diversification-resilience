# Submission package

This folder contains the files for submission to the International Journal of Production Economics (Elsevier). The manuscript is `paper/main.pdf`; the supplement is `paper/supplement.pdf`. The full single-document version is `paper/full_paper.pdf`.

## What is in this package

| File | What it is |
|------|-------------|
| `cover_letter.tex/.pdf` | One-page cover letter to the Editor-in-Chief of IJPE |
| `title_page.tex/.pdf` | Title page with author placeholders, ORCID placeholder, CRediT placeholder |
| `abstract_keywords.md` | Abstract (as in the paper), 6 keywords, 4 JEL codes |
| `highlights.md` | 5 highlights, each at most 80 characters |
| `declarations.md` | Competing interests, funding, ethics, author contributions, acknowledgements |
| `data_code_availability.md` | Data and code availability statement |
| `CHECKLIST.md` | IJPE tick list with done and open items |
| `README.md` | This file |

## Page and word count (current build)

- Main manuscript (`paper/main.pdf`): 15 pages; 10,677 words from PDF text including references; 9,327 words before references.
- Full paper (`paper/full_paper.pdf`): 41 pages; 17,870 words including references.
- Supplementary material (`paper/supplement.pdf`): 18 pages; 7,297 words.
- Abstract: 236 words (IJPE limit: 250).
- Keywords: 6 (IJPE limit: 1–7).
- Highlights: 5 bullets, lengths 76, 77, 78, 78 and 65 characters including spaces (IJPE limit: 3–5 bullets, 85 characters each).

## Cut executed in this pass

The main text was cut from 16,226 words before references (41 pages) to 9,351 words (15 pages), and the later language pass brought it to 9,327 words. No result needed for the main claim was deleted.

- Proofs of Propositions 1–5 and the two corollaries moved to Supplementary Section S1. The main text keeps all statements and short interpretations.
- Operating rules, recovery profiles and the operating-rule table moved to Supplementary Section S2; a summary stays in the main text.
- The gradient-boosted surrogate and its table moved to Supplementary Section S3; a summary stays in the main text.
- Ambiguity, levers, metric, stability, seed and break-even robustness tables and figures moved to Supplementary Section S4. The main text keeps a compact summary and pointers. The break-even robustness table (old Table 3) now sits in S4.
- Sections 1–3, the data section and the results prose were trimmed. All 57 citations remain. All cross-references and table/figure numbers were updated.
- Appendices A–F stay in the supplement, now part of the same `body_supp.tex` source as S1–S4. `full_paper.tex` includes the main body and all supplement material.

## IJPE guide-for-authors check

Checked against the journal's guide at
https://www.sciencedirect.com/journal/international-journal-of-production-economics/publish/guide-for-authors

| Item | IJPE rule | Current status |
|------|-----------|----------------|
| Abstract | Maximum 250 words | 236 words: passes |
| Keywords | 1 to 7, avoid "and"/"of" phrases | 6 keywords: passes |
| Highlights | Separate editable file, 3 to 5 bullets, each at most 85 characters including spaces | 5 bullets, all at most 78 characters: passes |
| Structure | Numbered sections; abstract not numbered; theory section; glossary | Numbered Sections 1–10; glossary in Supplementary Appendix F |
| References | Numbered in square brackets in order of appearance | 57 entries in citation order: passes |
| Length | Normally not more than 15 printed journal pages (about 10,000 words); long appendices separate | Main text 9,327 words before references; `main.pdf` 15 pages: passes |

## Alternatives if IJPE does not fit

These are high-quartile operations/supply-chain journals. APC status is from each journal's own site; check the current page before submission.

1. **International Journal of Production Research** (Taylor & Francis). Hybrid open access: standard subscription publication has no APC; open access is optional and may carry an APC (amount via the Taylor & Francis APC finder).
2. **European Journal of Operational Research** (Elsevier). Hybrid: subscription publication has no fee; optional open access APC is USD 3,780 excluding taxes.
3. **Omega** (Elsevier). Hybrid: subscription publication has no fee; optional open access APC is USD 3,960 excluding taxes.

## What the author must still fill in

These are marked `TODO` in the submission files. Replace them before submission:

1. **Author name, affiliation, address, email** — in `title_page.tex`, `cover_letter.tex` and this README.
2. **ORCID iD** — in `title_page.tex`.
3. **Funding statement** — in `declarations.md`.
4. **Acknowledgements** — in `declarations.md`.
5. **Archive DOI / link** — in `data_code_availability.md`. Do not fabricate a DOI.
6. **Co-author details** — if there are co-authors, add them in `title_page.tex` and `cover_letter.tex`.
7. **Author contributions (CRediT)** — confirm in `declarations.md` and `title_page.tex`.
8. **Declaration of generative AI use** — add it before the references if it applies.
9. **Cover letter sign-off** — replace placeholders.

## Files to upload to Editorial Manager

1. **Main document**: `paper/main.pdf`.
2. **Supplementary material**: `paper/supplement.pdf` (and its LaTeX source).
3. **Cover letter**: `submission/cover_letter.pdf`.
4. **Title page**: `submission/title_page.pdf` if required separately.
5. **Abstract and keywords**: from `submission/abstract_keywords.md`.
6. **Highlights**: from `submission/highlights.md`.
7. **Declarations**: from `submission/declarations.md`.
8. **Data / code availability**: from `submission/data_code_availability.md`.

## Before submitting

- Compile the submission files to PDF: `cd submission && ../bin/tectonic -X compile cover_letter.tex` and `title_page.tex`.
- Verify the manuscript PDF is the current version (15 pages; numbered citations; Tables 1–8; Figures 1–5).
- Replace all `TODO` placeholders and complete `CHECKLIST.md`.
- Confirm all authors have read and approved the final manuscript.
- Confirm the manuscript is not under review anywhere else.

## Contact

Corresponding author: TODO: author name.
TODO: affiliation, email.
