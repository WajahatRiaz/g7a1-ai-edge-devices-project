# IEEE paper draft

AI624 Project A1 written report, IEEE conference style.

## Build

On this Pi, TeX Live is the user-space TinyTeX install in `~/.TinyTeX`.
System `sudo apt install texlive` was not used.

```bash
cd docs/paper
make
```

The PDF is `docs/paper/main.pdf`. Figures are read from `docs/plots/`.

If `pdflatex` is missing in a new shell:

```bash
export PATH="$HOME/.TinyTeX/bin/aarch64-linux:$PATH"
```

To reinstall the toolchain on another aarch64 Linux machine:

```bash
curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh
export PATH="$HOME/.TinyTeX/bin/aarch64-linux:$PATH"
tlmgr install ieeetran latexmk booktabs multirow siunitx cite hyperref microtype
```

`IEEEtran.cls` and `IEEEtran.bst` are vendored in this folder so the paper
still builds if the local TeX tree is incomplete.

## Files

| File | Role |
|---|---|
| `main.tex` | IEEE conference source |
| `references.bib` | Bibliography |
| `IEEEtran.cls` | IEEE class, v1.8b |
| `IEEEtran.bst` | IEEE BibTeX style |
| `Makefile` | `make`, `make clean`, `make watch` |
