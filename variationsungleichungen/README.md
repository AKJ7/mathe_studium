# Seminar: Variationsungleichungen

Unterlagen zum Seminar


## Build


```shell
cd tex
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../out --shell-escape handout.tex
biber ../out/*.bcf
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../out --shell-escape handout.tex
```
