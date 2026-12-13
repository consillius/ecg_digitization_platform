#!/bin/sh
# Build main.pdf from main.tex and references.bib (needs a TeX Live install with IEEEtran).
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
grep -E 'Warning|Overfull|Underfull' main.log || echo "Build clean: 0 warnings"
