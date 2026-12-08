PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE = 1
export MPLBACKEND = Agg

.PHONY: check replay plots appendix proofs
check:
	$(PYTHON) -m pytest -q -p no:cacheprovider overdrive/tests scripts/streaming/test_frame_program.py

replay:
	$(PYTHON) artifact/replay.py

plots:
	@set -e; for plot in figure_scripts/fig*.py; do $(PYTHON) "$$plot"; done

appendix proofs:
	mkdir -p build/tex
	@set -e; for pass in 1 2 3; do TEXINPUTS=appendix: pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build/tex appendix/$@.tex > build/tex/$@-pass-$$pass.log; done
	cp build/tex/$@.pdf appendix/$@.pdf
