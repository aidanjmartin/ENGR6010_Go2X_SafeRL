#!/bin/sh
# Compile paper.pdf with tectonic (https://tectonic-typesetting.github.io). The tables in tables/ and figures in figs/
# were generated from the result files by code/paper_tables.py, code/paper_figures.py and code/real_results.py.
set -e
cd "$(dirname "$0")"
tectonic main.tex
cp main.pdf paper.pdf
