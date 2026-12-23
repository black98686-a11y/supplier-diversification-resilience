PY ?= python3
S_OPT ?= 40
TECTONIC ?= ../bin/tectonic

.PHONY: all install data experiments empirical decision breakeven breakeven_robust lookahead tables figures pdf full_paper supplement arxiv submission ml clean assemble

all: data experiments empirical decision breakeven breakeven_robust lookahead tables figures pdf supplement arxiv submission

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) src/data_fetch.py

# Resumable: each experiment appends one row per configuration and skips
# configurations already present.
experiments:
	S_OPT=$(S_OPT) $(PY) -u -m src.experiments e9 e1 e11 e3 e4 e6 e5 e7 e8 e12 e14 e2 e2b e10

empirical:
	$(PY) scripts/empirical_esc.py

decision:
	$(PY) scripts/esc_decision.py

breakeven:
	$(PY) scripts/break_even.py

breakeven_robust:
	$(PY) scripts/break_even_robust.py

lookahead:
	$(PY) scripts/lookahead_eval.py

ml:
	$(PY) scripts/ml_cv.py

tables:
	$(PY) -m src.tables

figures:
	$(PY) -m src.figures

assemble:
	$(PY) scripts/reassemble_parts.py

supplement: assemble
	cd paper && $(TECTONIC) -X compile supplement.tex

pdf: assemble
	@# TECTONIC ?= ../bin/tectonic (drop the binary in bin/ or install XeLaTeX)
	cd paper && $(TECTONIC) -X compile main.tex

full_paper: assemble
	cd paper && $(TECTONIC) -X compile full_paper.tex

submission:
	cd submission && ../bin/tectonic -X compile cover_letter.tex && ../bin/tectonic -X compile title_page.tex

# Archive for arXiv/journal: .tex and tables only (no figures)
arxiv: assemble
	cd paper && tar czf ../paper/main_arxiv.tar.gz main.tex body_main.tex proofs.tex body_supp.tex refs.tex full_paper.tex supplement.tex tables/*.tex

clean:
	rm -f paper/main.pdf paper/main.aux paper/main.toc paper/main.out
	rm -f paper/full_paper.pdf paper/full_paper.aux paper/full_paper.out
	rm -f paper/supplement.pdf paper/supplement.aux paper/supplement.out
	rm -f figures/fig_ml_temp.png
	rm -f paper/main.log paper/main.blg paper/supplement.log
	rm -f paper/*.fls paper/*.fdb_latexmk
