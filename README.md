# Diversification Is Not Always Resilience

Reproducible research pipeline for the paper *"Diversification Is Not Always Resilience:
Correlated Disruption, Effective Source Count, and the Economics of Supplier Portfolios"*.

## Rebuild from a fresh clone

make assemble && make pdf
make assemble && cd paper && ../bin/tectonic -X compile full_paper.tex && ../bin/tectonic -X compile supplement.tex

## What is here

| Path | Contents |
|---|---|
| `paper/` | LaTeX sources |
| `src/` | Source code |
| `scripts/` | Analysis scripts |
| `results/` | CSV/NPY results |
| `figures/` | Figures |

See the full README in git history for details.
