# Build the IEEE paper. TinyTeX is installed in the user home on this Pi.
TINYTEX_BIN := $(HOME)/.TinyTeX/bin/aarch64-linux
export PATH := $(TINYTEX_BIN):$(HOME)/.local/bin:$(PATH)

.PHONY: all pdf clean watch

all: pdf

pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

watch:
	latexmk -pdf -pvc -interaction=nonstopmode main.tex

clean:
	latexmk -C
	rm -f main.bbl main.synctex.gz
