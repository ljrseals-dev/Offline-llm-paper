#!/bin/sh
# Build figures and the typeset PDF. Needs TeX Live, pandoc, poppler-utils.
cd "$(dirname "$0")" || exit 1
sh figures/build.sh
sed -E 's/(figures\/fig[^)]*)\.png/\1.pdf/; s/\]\(\.\.\//](/' paper/paper.md |
pandoc -f markdown -o paper/paper.pdf --pdf-engine=pdflatex -H paper/header.tex \
  -V documentclass=article -V fontsize=11pt -V geometry:margin=1in -V colorlinks=true
