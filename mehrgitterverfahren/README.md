# Mehrgitter-verfahren

Unterlage zur Veranstaltung zur algebraischen Mehrgitterverfahren.


## Build

Build chapter 4:

```shell
cd tex/kapitel4/
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../../out --shell-escape main.tex
biber ../../out/*.bcf
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../../out --shell-escape main.tex
```

Build Handout
```shell
cd tex/kapitel5/
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../../out --shell-escape handout.tex
```

Build chapter 5
```shell
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../../out --shell-escape kap5.tex
```
