# HAUSARBEIT ZUM MASTERSEMINAR: Deep Learning and Neural Network  
This repo contains the homework assigment of my master seminar, namely, deep learning and neural networks 
.  
The reasons why i decided to make it public are multiple:  
1. As a backup Latex template  
2. In case someone wants to learn something related to deep learning  

## Setup at time of publication  
- Ubuntu 
- Pycharm  
- texLive, texlive-fonts-extra 
- Pycharm Extensions: Vim, Texify
- Inkscape for drawing

## Build
```shell
cd tex
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../out --shell-escape hausarbeit.tex
biber ../out/*.bcf
pdflatex -file-line-error -interaction=nonstopmode -synctex=1 -output-format=pdf -output-directory=../out --shell-escape hausarbeit.tex
```

