# Masterarbeit

## Build
Requirements:
- biber
- inkscape
- pdflatex

```bash
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=./out --shell-escape main.tex
biber ../out/*.bcf
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=./out --shell-escape main.tex
```