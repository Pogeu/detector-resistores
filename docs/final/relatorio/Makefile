# Compila relatorio.pdf com pdflatex + bibtex (latexmk nao esta instalado).
#   make            -> relatorio.pdf
#   make clean      -> remove auxiliares
#   make verificacao-> compila verificacao/replica.pdf (replica da proposta original)
MAIN    = relatorio
TEX     = pdflatex -interaction=nonstopmode -halt-on-error
SRC     = $(MAIN).tex $(wildcard secao*.tex secoes*.tex) relatorio.cls relatorio.bst referencias.bib $(wildcard figuras/*)

all: $(MAIN).pdf

$(MAIN).pdf: $(SRC)
	$(TEX) $(MAIN)
	bibtex $(MAIN)
	$(TEX) $(MAIN)
	$(TEX) $(MAIN)

verificacao: verificacao/replica.pdf

verificacao/replica.pdf: verificacao/replica.tex relatorio.cls $(wildcard figuras/*)
	cd verificacao && TEXINPUTS=../: $(TEX) replica && TEXINPUTS=../: $(TEX) replica

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc
	rm -f verificacao/replica.aux verificacao/replica.log verificacao/replica.out

.PHONY: all clean verificacao
