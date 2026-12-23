# Author details to fill in

Fill in `submission/author.tex` first (one macro per field). Then update the markdown files below. Lines are 1-based and refer to the current files.

## LaTeX macros (submission/author.tex)
1. Full name — line 2 — `\AuthorName` — `<FILL IN: full name>`
2. Affiliation with postal address and country — line 3 — `\AuthorAffiliation` — `<FILL IN: institution, address, country>`
3. Email — line 4 — `\AuthorEmail` — `<FILL IN: email address>`
4. ORCID — line 5 — `\AuthorORCID` — `<FILL IN: 0000-0000-0000-0000>`
5. Corresponding author — line 6 — `\CorrespondingAuthor` — `<FILL IN: corresponding author name>`
6. CRediT roles — line 7 — `\CreditRoles` — `<FILL IN: CRediT roles>`
7. Co-authors — line 8 — `\CoAuthors` — `<FILL IN: co-author names and affiliations, or "none">`
8. Funding statement — line 9 — `\FundingStatement` — `<FILL IN: funding source and grant number, or "This research received no specific grant...">`
9. Acknowledgements — line 10 — `\Acknowledgements` — `<FILL IN: acknowledgements, or "none">`
10. Competing interests — line 11 — `\CompetingInterests` — `<FILL IN: competing interests statement>`
11. Data availability — line 12 — `\DataAvailability` — `<FILL IN: data availability statement>`
12. Generative-AI declaration — line 13 — `\GenAIDeclaration` — `<FILL IN: generative AI declaration, or "none">`
13. Archive DOI or link — line 14 — `\ArchiveDOI` — `<FILL IN: archive DOI or link>`

## Markdown files (not driven by author.tex)
- Funding statement — `submission/declarations.md` line 9
- CRediT roles — `submission/declarations.md` line 17
- Acknowledgements — `submission/declarations.md` line 21
- Archive DOI — `submission/data_code_availability.md` line 7
- README placeholders — `submission/README.md` lines 95-96

## Where the macros are used
- `submission/title_page.tex` reads `author.tex` (line 6) and uses the macros on lines 14-18 and 25.
- `submission/cover_letter.tex` reads `author.tex` (line 6) and uses the macros near the sign-off.

After editing `author.tex`, rebuild with:
`cd submission && ../bin/tectonic -X compile title_page.tex && ../bin/tectonic -X compile cover_letter.tex`
