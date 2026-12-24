# Final report (Deliverable 4)

`report.pdf` is the report; `report.tex` is its source. It uses the IEEE conference format (`IEEEtran.cls`, `IEEEtran.bst`), like the baseline paper in `docs/paper/`.

| Path | Content |
|---|---|
| `scripts/build_assets.py` | Reads `docs/data/**` and `docs/plots/pareto_12test.json` and rebuilds everything in `data/`, `tables/` and `figures/` |
| `data/` | The numbers behind the tables and figures, as CSV |
| `tables/`, `figures/` | Generated. Do not edit by hand |
| `slides/final_presentation.pptx` | Final presentation, 22 slides and 8 backup slides. Edited by hand, not generated |
| `references.bib` | Bibliography: the entries of `docs/paper/` plus the ones added for this report |

Rebuild from the repository root:

```bash
python final_report/scripts/build_assets.py     # needs matplotlib
cd final_report && tectonic report.tex          # or: latexmk -pdf report.tex
```

Typed by hand in `report.tex`, so check them if the data changes: numbers inside sentences, Fig. 1 (lineage), and the coverage, machines, missed-turn causes, dropped and optional-task tables.
