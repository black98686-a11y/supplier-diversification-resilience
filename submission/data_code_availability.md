# Data and code availability

## Statement

All code, data, and figure scripts that reproduce the results in this manuscript are available in the project repository. No results, tables, or figures in this paper were produced by hand; every table and every figure can be regenerated from the scripts in the repository.

At acceptance, the full reproduction package will be archived in a public repository (TODO: Zenodo, Mendeley Data, or other, with a DOI). The archive link will be provided at that point. Until acceptance, the package remains in the project repository under `scripts/`, `results/`, and `paper/`.

## Data sources

The empirical layer uses public data: UN Comtrade bilateral import values (HS 8542 and HS 8507, 2022-2023, eleven reporting economies) and World Bank Logistics Performance Index indicators. No proprietary or confidential data are used. Cached raw responses are in `data/comtrade_cache/` and `data/comtrade_imports.csv`.

## Code

- Instance generation, optimisation and Monte-Carlo evaluation: `src/config.py`, `src/disruption.py`, `src/model.py`, `src/evaluate.py`, `src/experiments.py`.
- Import concentration and effective source count: `src/data_fetch.py`, `scripts/empirical_esc.py`.
- Inventory-diversification break-even check: `scripts/break_even.py`, `scripts/break_even_robust.py`.
- Worked ESC decision-rule example: `scripts/esc_decision.py`.
- Rolling-horizon and clairvoyant operating-rule comparison: `scripts/lookahead_eval.py`.
- Gradient-boosted surrogate labelling and cross-validation: `scripts/label_instances.py`, `scripts/ml_cv.py`.
- Tables and figures: `src/tables.py`, `src/figures.py`.
- Manuscript sources: `paper/main.tex`, `paper/full_paper.tex`, `paper/body_main.tex`, `paper/body_supp.tex`, `paper/proofs.tex`, `paper/refs.tex`, `paper/supplement.tex`, `paper/tables/*.tex`.

## Data files

- Comtrade import extract: `data/comtrade_imports.csv`; World Bank indicators: `data/wb_indicators.csv`; disruption scenario library: `data/scenario_library.csv`.
- Import exposure results: `results/trade_concentration.csv`, `results/trade_esc.csv`.
- Experiment results: `results/e1_archetypes.csv` through `results/e14_large_sample.csv`, `results/e15_lookahead.csv`, `results/e16_breakeven.csv`, `results/e17_breakeven_robust.csv`, `results/e17_esc_example.csv`.
- Labelled surrogate corpus: `results/e_ml_labeled.npy` (480 instances x 17 archetypes).
- Surrogate cross-validation results: `results/e_ml_cv.npy` (6 seeds x 6 folds).
- Literature evidence table: `literature/matrix.csv` and `literature/README.md`.

A full README and REPRODUCING.md in the repository explain how to run each step from the command line.
